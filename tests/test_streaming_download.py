"""并表下载流水线：并发预读、有界缓冲、顺序、快照与中断。

这些测试直接驱动 ``iter_merge_segments``，用可观测的 Parquet 读取器和
慢速消费者验证行为，不依赖真实网络。
"""
from __future__ import annotations

import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.constants import READ_BATCH_SIZE
from app.download import MergeDownloadError, MergeSource, iter_merge_segments


def _write(path, prefix: str, n: int) -> str:
    pq.write_table(
        pa.table(
            {
                "tid": [f"{prefix}-{i:06d}" for i in range(n)],
                "h_m": [float(i) for i in range(n)],
            }
        ),
        path,
    )
    return str(path)


def _source(path, prefix) -> MergeSource:
    return MergeSource(
        path=path,
        tree_id_column="tid",
        metric_sources={"tree_height": ("h_m", "m")},
        batch_no=prefix,
        version_no=1,
    )


def _collect(sources, on_segment=None):
    rows = []
    for segment in iter_merge_segments(sources):
        rows.extend(segment)
        if on_segment is not None:
            on_segment(rows)
    return rows


def test_two_batches_read_concurrently(tmp_path, probe):
    big = 60_000  # 多段，确保第一个批次不会瞬间读完
    a = _write(tmp_path / "a.parquet", "A", big)
    b = _write(tmp_path / "b.parquet", "B", big)
    c = _write(tmp_path / "c.parquet", "C", big)

    rows = _collect([_source(a, "A"), _source(b, "B"), _source(c, "C")])

    assert len(rows) == 3 * big
    # 同时扫描的批次数最多两批
    assert probe.peak == 2
    # 第一批还在读的时候，第二批已经开始，而不是串行等待
    assert probe.started[:2] == ["A", "B"]


def test_order_is_batch_then_original_row_order(tmp_path, probe):
    a = _write(tmp_path / "a.parquet", "A", 25_000)
    b = _write(tmp_path / "b.parquet", "B", 25_000)

    rows = _collect([_source(a, "A"), _source(b, "B")])
    ids = [row["tree_id"] for row in rows]

    assert ids == [f"A-{i:06d}" for i in range(25_000)] + [
        f"B-{i:06d}" for i in range(25_000)
    ]
    assert all(row["batch_no"] == row["tree_id"][0] for row in rows)


def test_next_batch_progresses_while_current_is_delivered_slowly(tmp_path, probe):
    """当前批次还在被慢消费者逐段取走时，下一批应已开始读取。"""
    a = _write(tmp_path / "a.parquet", "A", READ_BATCH_SIZE * 4)
    b = _write(tmp_path / "b.parquet", "B", READ_BATCH_SIZE * 4)
    started_while_consuming = {}

    def slow_consumer(rows_so_far):
        # 刚拿到 A 的第一段，就检查 B 是否已启动
        if "B" not in started_while_consuming:
            started_while_consuming["B"] = "B" in probe.started
        time.sleep(0.01)

    _collect([_source(a, "A"), _source(b, "B")], slow_consumer)

    assert started_while_consuming["B"] is True


def test_pending_buffer_does_not_grow_with_rows_or_batch_count(tmp_path, probe):
    """慢消费者时，每个在途批次最多读出一段待发，后续批次不会提前扫完。"""
    a = _write(tmp_path / "a.parquet", "A", READ_BATCH_SIZE * 6)
    b = _write(tmp_path / "b.parquet", "B", READ_BATCH_SIZE * 6)
    c = _write(tmp_path / "c.parquet", "C", READ_BATCH_SIZE * 6)
    d = _write(tmp_path / "d.parquet", "D", READ_BATCH_SIZE * 6)
    sources = [_source(a, "A"), _source(b, "B"), _source(c, "C"), _source(d, "D")]

    # 只取 A 的第一段就停下（模拟浏览器接收很慢 / 断开）
    stream = iter_merge_segments(sources)
    first = next(stream)
    assert first[0]["tree_id"] == "A-000000"
    # 留出时间让读取线程继续跑，验证它们会被有界队列挡住
    time.sleep(0.2)
    try:
        # 每个在途批次最多“已发出 1 段 + 队列 1 段 + 手上正换算 1 段”
        # 即 3 段；与文件行数、所选批次数无关。
        assert probe.rows_scan.get("A", 0) <= 3 * READ_BATCH_SIZE
        assert probe.rows_scan.get("B", 0) <= 3 * READ_BATCH_SIZE
        assert sum(probe.rows_scan.values()) <= 6 * READ_BATCH_SIZE
        # 尚未轮到发送的批次不会被提前读取
        assert "C" not in probe.started
        assert "D" not in probe.started
    finally:
        stream.close()
    # 关闭后所有读者都退出
    deadline = time.time() + 10
    while probe.current and time.time() < deadline:
        time.sleep(0.01)
    assert probe.current == 0
    time.sleep(0.1)
    assert probe.current == 0


def test_close_stops_readers(tmp_path, probe):
    a = _write(tmp_path / "a.parquet", "A", READ_BATCH_SIZE * 10)
    b = _write(tmp_path / "b.parquet", "B", READ_BATCH_SIZE * 10)
    stream = iter_merge_segments([_source(a, "A"), _source(b, "B")])
    next(stream)
    stream.close()

    deadline = time.time() + 10
    while probe.current and time.time() < deadline:
        time.sleep(0.01)
    assert probe.current == 0
    rows_after_close = dict(probe.rows_scan)
    time.sleep(0.2)
    assert probe.rows_scan == rows_after_close  # 没有继续读取


def test_reader_failure_aborts_download(tmp_path, probe):
    a = _write(tmp_path / "a.parquet", "A", READ_BATCH_SIZE * 6)
    # B 故意损坏：不是 Parquet
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet file")
    c = _write(tmp_path / "c.parquet", "C", READ_BATCH_SIZE * 6)

    sources = [_source(a, "A"), _source(str(broken), "B"), _source(c, "C")]
    consumed = 0
    with pytest.raises(MergeDownloadError) as excinfo:
        for segment in iter_merge_segments(sources):
            consumed += len(segment)
    assert excinfo.value.batch_no == "B"
    # A 的行可能已部分发出，但 C 不会被读取
    assert "C" not in probe.started
    assert consumed < 6 * READ_BATCH_SIZE
    deadline = time.time() + 10
    while probe.current and time.time() < deadline:
        time.sleep(0.01)
    assert probe.current == 0


def test_failure_in_first_batch_raises_before_any_output(tmp_path, probe):
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet file")
    a = _write(tmp_path / "a.parquet", "A", READ_BATCH_SIZE * 10)
    with pytest.raises(MergeDownloadError) as excinfo:
        list(iter_merge_segments([_source(str(broken), "B"), _source(a, "A")]))
    assert excinfo.value.batch_no == "B"
    # 后续批次可能已被预读窗口启动，但失败后立刻停止，不会继续读完
    time.sleep(0.2)
    assert probe.current == 0
    scanned = dict(probe.rows_scan)
    assert scanned.get("A", 0) < READ_BATCH_SIZE * 10
    time.sleep(0.2)
    assert probe.rows_scan == scanned
