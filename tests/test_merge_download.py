"""下载入口：开始时的正式版快照、表头/口径/行序、断开即停。"""
from __future__ import annotations

import csv
import io
import time

from conftest import publish_form, stage_token_from_redirect, upload

from app.constants import OUTPUT_COLUMNS, READ_BATCH_SIZE


def _publish(client, path, batch_no, *, tree_id="tid", metrics=None, time_point="2024-09"):
    token = stage_token_from_redirect(upload(client, path))
    resp = client.post(
        "/batches/new",
        data=publish_form(
            token,
            tree_id_column=tree_id,
            metrics=metrics or {"tree_height": ("h_m", "m")},
            batch_no=batch_no,
            time_point=time_point,
        ),
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return resp


def _read_all_stream(resp):
    chunks = []
    for chunk in resp.response:
        chunks.append(chunk)
    return b"".join(chunks)


def test_download_uses_start_time_snapshot(client, parquet_factory):
    a = parquet_factory("a.parquet", {"tid": ["A-1", "A-2"], "h_m": [1.0, 2.0]})
    b = parquet_factory("b.parquet", {"tid": ["B-1"], "h_m": [3.0]})
    _publish(client, a, "PLOT-A")
    _publish(client, b, "PLOT-B")

    # 下载开始（尚未读完）后换交 A：本次下载仍应用开始时的 v1 与列对照
    resp = client.get("/merge/stream?batch_ids=1&batch_ids=2", buffered=False)
    assert resp.status_code == 200
    iterator = iter(resp.response)
    first_chunk = next(iterator) + next(iterator)  # BOM + 表头
    assert b"batch_no" in first_chunk

    a2 = parquet_factory("a2.parquet", {"tree": ["A-NEW"], "cm": [999]})
    token = stage_token_from_redirect(upload(client, a2, target="replace:1"))
    replaced = client.post(
        "/batches/1/replace",
        data=publish_form(
            token,
            tree_id_column="tree",
            metrics={"tree_height": ("cm", "cm")},
        ),
        follow_redirects=True,
    )
    assert "换交成功" in replaced.text

    rest = b"".join(resp.response)
    rows = list(
        csv.DictReader(io.StringIO((first_chunk + rest).decode("utf-8-sig")))
    )
    assert list(rows[0].keys()) == OUTPUT_COLUMNS
    assert [(r["batch_no"], r["tree_id"]) for r in rows] == [
        ("PLOT-A", "A-1"),
        ("PLOT-A", "A-2"),
        ("PLOT-B", "B-1"),
    ]
    assert {r["version_no"] for r in rows if r["batch_no"] == "PLOT-A"} == {"1"}

    # 之后的下载使用新的正式版 v2
    fresh = _read_all_stream(client.get("/merge/stream?batch_ids=1"))
    fresh_rows = list(csv.DictReader(io.StringIO(fresh.decode("utf-8-sig"))))
    assert [r["tree_id"] for r in fresh_rows] == ["A-NEW"]
    assert fresh_rows[0]["version_no"] == "2"
    assert fresh_rows[0]["tree_height_m"] == "9.99"


def test_download_preserves_full_rows_and_row_order(client, parquet_factory):
    a = parquet_factory(
        "a.parquet",
        {"tid": [f"A{i}" for i in range(50)], "h_m": [i / 2 for i in range(50)]},
    )
    b = parquet_factory(
        "b.parquet",
        {"tid": [f"B{i}" for i in range(30)], "h_m": [None if i % 3 else i for i in range(30)]},
    )
    _publish(client, a, "PA")
    _publish(client, b, "PB")

    data = _read_all_stream(client.get("/merge/stream?batch_ids=2&batch_ids=1"))
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

    assert len(rows) == 80  # 全部样木行，不做过滤
    assert [r["tree_id"] for r in rows] == [f"A{i}" for i in range(50)] + [
        f"B{i}" for i in range(30)
    ]
    # 缺项留空
    assert next(r for r in rows if r["tree_id"] == "B1")["tree_height_m"] == ""


def test_client_disconnect_stops_reading(client, parquet_factory, probe):
    total = READ_BATCH_SIZE * 10
    a = parquet_factory("a.parquet", {"tid": [f"A{i}" for i in range(total)], "h_m": [1.0] * total})
    b = parquet_factory("b.parquet", {"tid": [f"B{i}" for i in range(total)], "h_m": [2.0] * total})
    _publish(client, a, "PA")
    _publish(client, b, "PB")

    resp = client.get("/merge/stream?batch_ids=1&batch_ids=2", buffered=False)
    iterator = iter(resp.response)
    next(iterator)  # BOM
    next(iterator)  # 表头
    # 取到第一个数据段即可，然后模拟浏览器断开
    next(iterator)
    iterator.close()

    time.sleep(0.3)
    scanned = dict(probe.rows_scan)
    assert scanned.get("PA", 0) < total
    time.sleep(0.3)
    assert probe.rows_scan == scanned  # 断开后不再继续读取
    deadline = time.time() + 10
    while probe.current and time.time() < deadline:
        time.sleep(0.01)
    assert probe.current == 0


def test_first_rows_sent_before_first_batch_fully_read(
    client, parquet_factory, probe
):
    total = READ_BATCH_SIZE * 10
    a = parquet_factory("a.parquet", {"tid": [f"A{i}" for i in range(total)], "h_m": [1.0] * total})
    _publish(client, a, "PA")

    resp = client.get("/merge/stream?batch_ids=1", buffered=False)
    iterator = iter(resp.response)
    next(iterator)  # BOM
    next(iterator)  # 表头
    data = next(iterator)  # 第一段
    assert data.startswith(b"PA,1,A0,1,\r\n")
    assert probe.rows_scan.get("PA", 0) < total  # 未等整批读完就已发出
    iterator.close()
