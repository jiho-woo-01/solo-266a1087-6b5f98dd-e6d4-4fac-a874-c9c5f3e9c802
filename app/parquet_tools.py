"""Parquet 读取与单位换算。

全部基于 pyarrow 按行组、按批扫描，不使用 pandas；内存占用只与批大小有关，
不随文件总行数增长。
"""
from __future__ import annotations

import csv
import io
from typing import Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from .constants import OUTPUT_COLUMNS, PREVIEW_ROWS, READ_BATCH_SIZE


def parquet_columns(path: str) -> list[str]:
    return pq.ParquetFile(path).schema_arrow.names


def is_numeric_column(path: str, column: str) -> bool:
    schema = pq.ParquetFile(path).schema_arrow
    return pa.types.is_integer(schema.field(column).type) or pa.types.is_floating(
        schema.field(column).type
    )


def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    # NaN 等一律视为缺项
    if f != f:
        return None
    return f


def convert_height(value, unit: str) -> float | None:
    """高度统一成米；厘米除以 100，缺项返回 None（输出留空）。"""
    f = _to_float(value)
    if f is None:
        return None
    return f / 100.0 if unit == "cm" else f


def format_height(value: float | None) -> str:
    if value is None:
        return ""
    return format(value, ".6f").rstrip("0").rstrip(".")


def _output_row(
    index: int,
    columns: dict[str, list],
    tree_id_column: str,
    metric_sources: dict[str, tuple[str, str]],
    batch_no: str,
    version_no: int,
) -> dict[str, str]:
    id_values = columns[tree_id_column]
    row = {
        "batch_no": batch_no,
        "version_no": str(version_no),
        "tree_id": "" if id_values[index] is None else str(id_values[index]),
    }
    for metric_key, out_col in (
        ("tree_height", "tree_height_m"),
        ("under_branch_height", "under_branch_height_m"),
    ):
        if metric_key in metric_sources:
            source_col, unit = metric_sources[metric_key]
            row[out_col] = format_height(
                convert_height(columns[source_col][index], unit)
            )
        else:
            row[out_col] = ""
    return row


def iter_output_row_segments(
    path: str,
    tree_id_column: str,
    metric_sources: dict[str, tuple[str, str]],
    batch_no: str,
    version_no: int,
) -> Iterator[list[dict[str, str]]]:
    """按 Parquet 读取批次产出输出行段（每段最多 READ_BATCH_SIZE 行）。

    逐个行组（row group）扫描，每次只持有一个读取批次的行数据：
    内存与文件总行数无关。若直接用 ``iter_batches`` 扫整份文件，
    pyarrow 会预读后续行组，内存会随文件增大而增长。
    以“段”为单位产出，下载流水线可以在读完一段后立刻编码发送，
    不必等整批读完。
    """
    wanted = [tree_id_column]
    for source_col, _unit in metric_sources.values():
        if source_col not in wanted:
            wanted.append(source_col)

    pf = pq.ParquetFile(path)
    try:
        for row_group in range(pf.num_row_groups):
            for batch in pf.iter_batches(
                batch_size=READ_BATCH_SIZE, columns=wanted, row_groups=[row_group]
            ):
                columns = {
                    name: batch.column(name).to_pylist()
                    for name in batch.schema.names
                }
                yield [
                    _output_row(
                        i,
                        columns,
                        tree_id_column,
                        metric_sources,
                        batch_no,
                        version_no,
                    )
                    for i in range(batch.num_rows)
                ]
    finally:
        pf.close()


def iter_output_rows(
    path: str,
    tree_id_column: str,
    metric_sources: dict[str, tuple[str, str]],
    batch_no: str,
    version_no: int,
) -> Iterator[dict[str, str]]:
    """按批扫描 Parquet，产出统一口径的输出行（生成器，不整表载入）。

    metric_sources: {metric_key: (源列名, 单位)}，没有配置的指标输出空串。
    保留 Parquet 中全部样木行，不做任何过滤。
    """
    segments = iter_output_row_segments(
        path, tree_id_column, metric_sources, batch_no, version_no
    )
    try:
        for rows in segments:
            yield from rows
    finally:
        segments.close()  # 上游被关闭时立即释放 Parquet 文件句柄


def preview_rows(
    path: str,
    tree_id_column: str,
    metric_sources: dict[str, tuple[str, str]],
    batch_no: str,
    version_no: int,
    limit: int = PREVIEW_ROWS,
) -> list[dict[str, str]]:
    """只取前 limit 行：iter_batches 读到足够行即停止，不读完整批。"""
    rows: list[dict[str, str]] = []
    source = iter_output_rows(
        path, tree_id_column, metric_sources, batch_no, version_no
    )
    try:
        for row in source:
            rows.append(row)
            if len(rows) >= limit:
                break
    finally:
        source.close()  # 预览只读了一小段，立刻释放 Parquet 文件句柄
    return rows


def _as_one_segment(rows: Iterable[dict[str, str]]) -> Iterator[Iterable[dict[str, str]]]:
    try:
        yield rows
    finally:
        close = getattr(rows, "close", None)
        if close is not None:
            close()


def _csv_writer_chunks(
    segments: Iterable[Iterable[dict[str, str]]],
    *,
    include_bom: bool,
    flush_each_segment: bool,
) -> Iterator[bytes]:
    if include_bom:
        yield "\ufeff".encode("utf-8")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OUTPUT_COLUMNS)
    writer.writeheader()
    yield buffer.getvalue().encode("utf-8")
    buffer.seek(0)
    buffer.truncate(0)
    try:
        for segment in segments:
            for row in segment:
                writer.writerow(row)
                if buffer.tell() >= 64 * 1024:
                    yield buffer.getvalue().encode("utf-8")
                    buffer.seek(0)
                    buffer.truncate(0)
            if flush_each_segment and buffer.tell():
                # 读到一段即可发出，不必等整批（或整个下载）读完
                yield buffer.getvalue().encode("utf-8")
                buffer.seek(0)
                buffer.truncate(0)
        if buffer.tell():
            yield buffer.getvalue().encode("utf-8")
    finally:
        # 客户端断开时 Response 会关闭本生成器；显式关闭上游，
        # 让下载流水线立刻停止读取并释放资源。
        close = getattr(segments, "close", None)
        if close is not None:
            close()


def csv_chunks(rows: Iterable[dict[str, str]], include_bom: bool = True) -> Iterator[bytes]:
    """把输出行流式编码为 CSV 块。带 UTF-8 BOM，Excel 直接打开不乱码。"""
    yield from _csv_writer_chunks(
        _as_one_segment(rows), include_bom=include_bom, flush_each_segment=False
    )


def csv_segment_chunks(
    segments: Iterable[Iterable[dict[str, str]]], include_bom: bool = True
) -> Iterator[bytes]:
    """把输出行段流式编码为 CSV 块，每段写完立即冲出一块。"""
    yield from _csv_writer_chunks(
        segments, include_bom=include_bom, flush_each_segment=True
    )
