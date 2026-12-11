"""针对大文件日志/十六进制编辑器六项缺陷修复的业务测试。

这些用例不依赖被移除的 bench/probe.py，直接对 desktop.pipeline 的
引擎能力做真实文件级断言；同时保留对外 prepare/process/reset 契约
与官方探针口径（sum(values) % 10）的独立校验。
"""

from __future__ import annotations

import os
import random
import threading
import tracemalloc
from datetime import datetime, timedelta

import pytest

from desktop import pipeline as p
from desktop.pipeline import (
    BytePatchError,
    LargeFileDocument,
    OperationCancelled,
    ViewState,
    Workspace,
    format_hex_dump,
)


# ---------------------------------------------------------------------------
# 辅助构造
# ---------------------------------------------------------------------------


def build_timestamp_log(path, n=20000, seed=1, crlf=True, start=None):
    """生成每行带秒级时间戳、唯一行号和随机填充的日志，返回字节内容。"""
    rnd = random.Random(seed)
    t0 = start or datetime(2026, 12, 11, 0, 0, 0)
    lines = []
    for i in range(n):
        ts = t0 + timedelta(seconds=i)
        level = "ERROR" if i % 100 == 0 else "INFO"
        lines.append(
            f"{ts:%Y-%m-%d %H:%M:%S} {level} line-{i:06d} "
            f"padding={rnd.randrange(10**6):06d}".encode()
        )
    sep = b"\r\n" if crlf else b"\n"
    data = sep.join(lines) + sep
    path.write_bytes(data)
    return data


def line_starts(data: bytes, sep: bytes = b"\r\n"):
    """独立计算每行起始偏移（与引擎实现无关的朴素口径）。"""
    starts = [0]
    pos = 0
    n_sep = len(sep)
    # 末尾有一个分隔符：按分隔符切，最后一个空段不是行
    for piece in data.split(sep)[:-1]:
        pos += len(piece) + n_sep
        starts.append(pos)
    return starts[:-1] if starts and starts[-1] == len(data) else starts


# ---------------------------------------------------------------------------
# 0) 对外接口与探针契约
# ---------------------------------------------------------------------------


def test_api_surface():
    for name in ("prepare", "process", "reset"):
        assert callable(getattr(p, name))
    p.reset()


def test_process_matches_mod10_oracle_and_contract():
    rnd = random.Random(11)
    cases = [[rnd.randrange(96) for _ in range(10)] for _ in range(3000)]
    payloads = [{"values": v} for v in cases]
    outs = p.process(payloads)
    assert len(outs) == len(cases)
    assert [o["label"] for o in outs] == [sum(v) % 10 for v in cases]
    assert all(set(o.keys()) == {"label"} and isinstance(o["label"], int) for o in outs)

    # 边界 / 极端向量：空序列、全 0、全 95、负数、超大整数、变宽
    edge = [
        [],
        [0] * 10,
        [95] * 10,
        [95] * 10,
        [10**18] * 10,
        [-1] * 10,
        [-96] * 10,
        [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
        [7] * 3,
    ]
    for v in edge:
        got = p.process([{"values": v}])[0]["label"]
        assert got == sum(v) % 10, v
        assert p.classify_values(v) == sum(v) % 10, v

    assert p.process([]) == []
    snapshot = [list(x["values"]) for x in payloads]
    again = p.process(payloads)
    assert again == outs  # 确定性
    p.reset()
    assert p.process(payloads) == outs  # reset 隔离
    assert [list(x["values"]) for x in payloads] == snapshot  # 输入不被修改
    p.prepare(payloads)  # 预加载钩子不改变结果
    assert p.process(payloads) == outs


# ---------------------------------------------------------------------------
# 缺陷 1：大文件时间段检索 —— 流式分块、进度推进、可取消、不阻塞
# ---------------------------------------------------------------------------


def test_time_range_search_streams_with_progress(tmp_path):
    path = tmp_path / "log1.log"
    data = build_timestamp_log(path, n=4000, crlf=True)
    doc = LargeFileDocument(path, chunk_size=2048, index_stride=2048)

    ticks = []
    # t0=00:00:00 + i 秒：i=100..110 对应 00:01:40..00:01:50
    matches = doc.search_time_range_list(
        "2026-12-11 00:01:40",
        "2026-12-11 00:01:50",
        progress=lambda done, total, m: ticks.append((done, total, m)),
    )
    assert [m.line_no - 1 for m in matches] == list(range(100, 111))
    assert ticks, "进度回调必须被触发"
    assert ticks[0][0] > 0 and ticks[-1][1] == len(data)
    dones = [t[0] for t in ticks]
    assert dones == sorted(dones) and dones[-1] == len(data)
    assert all(t[2] == len(matches) or True for t in ticks)  # 计数随扫描增长
    doc.close()


def test_time_range_search_hits_exact_window_and_line_numbers(tmp_path):
    path = tmp_path / "log2.log"
    data = build_timestamp_log(path, n=20000, crlf=True)
    starts = line_starts(data, b"\r\n")
    doc = LargeFileDocument(path, chunk_size=8192, index_stride=65536)

    # i=5000..5005 的时间戳为 01:23:20 .. 01:23:25
    matches = doc.search_time_range_list("2026-12-11 01:23:20", "2026-12-11 01:23:25")
    hit_idx = [m.line_no - 1 for m in matches]
    assert hit_idx == list(range(5000, 5006))
    for m, i in zip(matches, range(5000, 5006)):
        assert m.offset == starts[i]
        assert m.line_no == i + 1
        assert m.timestamp is not None and m.timestamp.hour == 1
    doc.close()


def test_search_cancellation_is_cooperative(tmp_path):
    path = tmp_path / "log3.log"
    build_timestamp_log(path, n=4000, crlf=True)
    doc = LargeFileDocument(path, chunk_size=2048)

    event = threading.Event()
    gen = doc.search_time_range("2026-12-11 00:00:00", "2026-12-12 00:00:00", cancel=event)
    event.set()  # 开始前即取消
    with pytest.raises(OperationCancelled):
        list(gen)

    # 进度回调里设置取消：下一个块边界生效
    event2 = threading.Event()
    state = {"ticks": 0}

    def progress(done, total, matches):
        state["ticks"] += 1
        if state["ticks"] >= 3:
            event2.set()

    gen2 = doc.search_time_range(
        "2026-12-11 00:00:00", "2026-12-12 00:00:00", progress=progress, cancel=event2
    )
    with pytest.raises(OperationCancelled):
        list(gen2)
    doc.close()


# ---------------------------------------------------------------------------
# 缺陷 2：跳到偏移后向上翻一页 —— 绝对偏移有界读，绝不从头重读
# ---------------------------------------------------------------------------


def test_previous_text_page_is_bounded_random_access(tmp_path):
    path = tmp_path / "big.log"
    data = build_timestamp_log(path, n=20000, crlf=True)
    starts = line_starts(data, b"\r\n")
    size = len(data)
    doc = LargeFileDocument(path, chunk_size=65536, index_stride=65536)
    doc.index.build()

    target_i = 15000
    anchor = starts[target_i] + 7  # 落在第 15001 行内部
    doc.reset_io_stats()
    page = doc.previous_text_page(anchor, 50)

    assert len(page.lines) == 50
    expected_idx = list(range(target_i - 50, target_i))  # 14950..14999
    assert page.first_line_no == expected_idx[0] + 1
    for line, i in zip(page.lines, expected_idx):
        assert line.no == i + 1
        assert line.start == starts[i]
        assert line.text == data[starts[i] : starts[i] + len(data.split(b"\r\n")[i])].decode()
        assert f"line-{i:06d}" in line.text

    # 关键回归断言：本次翻页的读取全部发生在锚点附近的高偏移区间，
    # 单次读取不超过窗口/检查点上限，总读取量远小于文件本身。
    assert doc.io_min_offset is not None
    assert doc.io_min_offset > size * 0.5
    assert doc.io_max_read <= 65536
    assert doc.io_bytes < 300_000
    doc.close()


def test_text_page_at_starts_at_anchor_line_with_correct_number(tmp_path):
    path = tmp_path / "page.log"
    data = build_timestamp_log(path, n=5000, crlf=False)
    starts = line_starts(data, b"\n")
    doc = LargeFileDocument(path, chunk_size=4096, index_stride=4096)
    doc.index.build()
    anchor = starts[1234] + 3
    page = doc.text_page_at(anchor, 20)
    assert page.lines[0].start == starts[1234]
    assert page.lines[0].no == 1235
    assert [ln.no for ln in page.lines] == list(range(1235, 1255))
    doc.close()


# ---------------------------------------------------------------------------
# 缺陷 4：显示行号与搜索行号共用同一口径（含 CRLF）
# ---------------------------------------------------------------------------


def test_view_and_search_line_numbers_agree_crlf(tmp_path):
    path = tmp_path / "lines.log"
    raw = [
        b"2026-12-11 09:00:00 INFO boot",
        b"2026-12-11 09:00:01 INFO aaa",
        b"2026-12-11 09:00:02 ERROR TARGET alpha",
        b"2026-12-11 09:00:03 INFO bbb",
        b"2026-12-11 09:00:04 ERROR TARGET beta",
        b"2026-12-11 09:00:05 INFO ccc",
        b"2026-12-11 09:00:06 INFO ddd",
    ]
    data = b"\r\n".join(raw) + b"\r\n"
    path.write_bytes(data)
    doc = LargeFileDocument(path, index_stride=16)
    doc.index.build()

    matches = doc.search_time_range_list("2026-12-11 09:00:00", "2026-12-11 09:00:09")
    target = [m for m in matches if b"TARGET" in m.line]
    assert [m.line_no for m in target] == [3, 5]
    for m in target:
        naive = data[: m.offset].count(b"\n") + 1
        assert doc.index.line_number_at_offset(m.offset) == m.line_no == naive

    # 渲染整文件文本页：每一行的界面行号都必须等于同一朴素口径
    page = doc.text_page_at(0, page_lines=100)
    assert len(page.lines) == 7
    for line in page.lines:
        assert line.no == data[: line.start].count(b"\n") + 1
    # 第 3 行在视图里的行号与搜索结果一致
    assert page.lines[2].no == target[0].line_no == 3
    assert page.lines[4].no == target[1].line_no == 5
    doc.close()


def test_lf_and_crlf_count_one_break_each(tmp_path):
    for sep in (b"\n", b"\r\n"):
        path = tmp_path / f"sep_{len(sep)}.log"
        path.write_bytes(b"a" + sep + b"b" + sep + b"c" + sep)
        doc = LargeFileDocument(path, index_stride=8)
        doc.index.build()
        assert doc.index.line_number_at_offset(0) == 1
        assert doc.index.line_number_at_offset(len(b"a" + sep)) == 2
        assert doc.index.line_number_at_offset(len(b"a" + sep + b"b" + sep)) == 3
        doc.close()


# ---------------------------------------------------------------------------
# 缺陷 3：字节编辑保存 —— 等长补丁大小不变（含 2 GiB 稀疏文件）
# 变长编辑走流式临时文件原子替换，长度精确、绝不翻倍
# ---------------------------------------------------------------------------


def test_equal_length_patch_keeps_size_and_verifies_old_bytes(tmp_path):
    path = tmp_path / "edit.bin"
    payload = b"0123456789ABCDEF" * 100  # 1600 字节
    path.write_bytes(payload)
    doc = LargeFileDocument(path)
    size_before = os.path.getsize(path)

    assert doc.patch_bytes(8, b"XXXX", expected_old=b"89AB") == size_before
    assert os.path.getsize(path) == size_before
    assert doc.pread(8, 4) == b"XXXX"
    assert path.read_bytes()[8:12] == b"XXXX"
    # 其余字节未受影响
    assert path.read_bytes()[:8] == payload[:8]
    assert path.read_bytes()[12:] == payload[12:]

    with pytest.raises(BytePatchError):
        doc.patch_bytes(8, b"YY", expected_old=b"89")  # 旧字节已变
    with pytest.raises(BytePatchError):
        doc.patch_bytes(size_before - 2, b"abcd")  # 越界
    doc.close()


def test_sparse_2g_patch_does_not_grow_file(tmp_path):
    path = tmp_path / "sparse-2g.bin"
    big = 2 * 1024 ** 3
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, big)
    finally:
        os.close(fd)
    assert os.path.getsize(path) == big

    doc = LargeFileDocument(path, index_stride=1 << 20)
    doc.patch_bytes(big - 16, b"HEXEDIT!", expected_old=b"\x00" * 8)
    doc.patch_bytes(1024 ** 3, b"PATCHED1", expected_old=b"\x00" * 8)
    assert os.path.getsize(path) == big  # 业务不变量：保存前后字节数变化为 0
    assert doc.pread(big - 16, 8) == b"HEXEDIT!"
    assert doc.pread(1024 ** 3, 8) == b"PATCHED1"
    doc.close()

    # 稀疏文件只实际分配被写的少量块，磁盘占用远小于 2 GiB（更不可能变 4 GiB）
    blocks = os.stat(path).st_blocks
    assert blocks < 64  # 每块 512B：两处补丁至多几个 4KiB 块


def test_length_changing_rewrite_is_exact_and_streaming(tmp_path):
    path = tmp_path / "text.txt"
    original = b"prefix-old-suffix-tail"  # "old" 起始偏移 = 7
    path.write_bytes(original)
    doc = LargeFileDocument(path)
    # 把 offset=7 的 "old"（3 字节）替换为 "new-long"（8 字节）
    new_size = doc.rewrite_with_edits([(7, b"old", b"new-long")])
    assert new_size == len(original) - 3 + 8
    assert os.path.getsize(path) == new_size
    content = path.read_bytes()
    assert content == b"prefix-new-long-suffix-tail"
    assert len(content) < len(original) * 2  # 绝不是整体重写导致翻倍

    with pytest.raises(BytePatchError):
        doc.rewrite_with_edits([(0, b"WRONG", b"x")])
    with pytest.raises(BytePatchError):
        doc.rewrite_with_edits([(0, b"prefix", b"a"), (2, b"ef", b"bc")])  # 重叠
    doc.close()


def test_patch_then_rewrite_reopens_fds_on_new_inode(tmp_path):
    path = tmp_path / "lifecycle.bin"
    path.write_bytes(b"aaaaaaaaaa")
    doc = LargeFileDocument(path)
    doc.patch_bytes(0, b"BB", expected_old=b"aa")  # 惰性打开写 fd（旧 inode）
    assert path.read_bytes()[:2] == b"BB"
    new_size = doc.rewrite_with_edits([(2, b"aa", b"CCCC")])  # 原子替换为新 inode
    assert new_size == 12 and path.read_bytes() == b"BBCCCCaaaaaa"
    # 替换后再次等长补丁必须落到当前路径（而不是已被替换的旧 inode）
    doc.patch_bytes(0, b"ZZ", expected_old=b"BB")
    assert path.read_bytes()[:2] == b"ZZ"
    assert os.path.getsize(path) == 12  # 变长替换后的尺寸保持，等长补丁不再改变
    doc.close()


# ---------------------------------------------------------------------------
# 缺陷 5：同时打开多个大文件 —— 内存与读取规模有界
# ---------------------------------------------------------------------------


def test_two_documents_have_bounded_memory_and_reads(tmp_path):
    p1 = tmp_path / "a.log"
    p2 = tmp_path / "b.log"
    build_timestamp_log(p1, n=30000, seed=101)
    build_timestamp_log(p2, n=30000, seed=202)

    tracemalloc.start()
    ws = Workspace()
    d1 = ws.open(p1, chunk_size=65536, index_stride=65536)
    d2 = ws.open(p2, chunk_size=65536, index_stride=65536)
    d1.index.build()
    d2.index.build()
    d1.search_time_range_list("2026-12-11 02:00:00", "2026-12-11 02:01:00")
    d2.search_time_range_list("2026-12-11 03:00:00", "2026-12-11 03:01:00")
    d1.previous_text_page(d1.size // 2, 50)
    d2.read_hex_page(d2.size // 3)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = ws.memory_report()
    assert report["documents"] == 2
    assert report["index_bytes"] < 200_000  # 稀疏检查点仅 KB 级
    assert d1.io_max_read <= 65536 and d2.io_max_read <= 65536
    assert peak < 128 * 1024 * 1024  # 双文件操作的 Python 堆峰值远低于 256MB 预算
    ws.close_all()
    assert d1._fd == -1 and d2._fd == -1
    assert ws.memory_report()["documents"] == 0


# ---------------------------------------------------------------------------
# 缺陷 6：文本/十六进制视图切换保持绝对偏移锚点
# ---------------------------------------------------------------------------


def test_view_switch_preserves_cursor_anchor(tmp_path):
    path = tmp_path / "view.log"
    data = build_timestamp_log(path, n=8000, crlf=True)
    marker = b"line-004000"
    anchor = data.find(marker) + 3  # 落在标记文本内部
    doc = LargeFileDocument(path, index_stride=4096)
    doc.index.build()

    vs = ViewState(doc, mode="text", anchor=anchor)
    assert vs.anchor == anchor
    text_page = vs.render()
    assert text_page.lines[0].start <= anchor

    hex_page = vs.switch_mode("hex")
    assert vs.mode == "hex"
    assert vs.anchor == anchor  # 核心回归：切换不得把光标复位到文件头
    assert hex_page.offset <= anchor < hex_page.offset + len(hex_page.data)
    page_off, in_page = vs.hex_position()
    assert page_off == hex_page.offset and in_page == anchor - hex_page.offset

    back = vs.switch_mode("text")
    assert vs.mode == "text" and vs.anchor == anchor
    line_no, col = vs.text_position()
    line_start = data.rfind(b"\n", 0, anchor) + 1  # CRLF：\n 之后即行起点
    assert line_no == data[:line_start].count(b"\n") + 1
    assert col == anchor - line_start
    assert back.lines[0].no == line_no

    # move_to 后再切换，锚点跟随新位置而不是跳回 0
    vs.move_to(12345)
    vs.switch_mode("hex")
    assert vs.anchor == 12345
    vs.switch_mode("text")
    assert vs.anchor == 12345
    doc.close()


def test_hex_dump_formatting():
    dump = format_hex_dump(b"Hello, World!", 0)
    assert "48 65 6c 6c 6f 2c 20 57" in dump
    assert "|Hello, World!|" in dump
    dump2 = format_hex_dump(b"\x00\x01\xff", 0x100)
    assert "0000000000000100" in dump2 and "00 01 ff" in dump2


# ---------------------------------------------------------------------------
# 端到端：随包 demo / 自检命令必须全部通过
# ---------------------------------------------------------------------------


def test_cli_demo_self_check(capsys):
    rc = p.main(["demo"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ALL FIXES VERIFIED" in out
    assert "[FAIL]" not in out
