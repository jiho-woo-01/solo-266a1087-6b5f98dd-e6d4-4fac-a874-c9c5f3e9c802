"""共享测试夹具：临时应用、Parquet 工厂、下载读取探针。"""
import io
import os
import sys
import threading

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402

from app.parquet_tools import iter_output_row_segments  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    data_dir = tmp_path / "data"
    application = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": str(data_dir / "test.db"),
            "STAGING_DIR": str(data_dir / "staging"),
            "PUBLISHED_DIR": str(data_dir / "published"),
        }
    )
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


def write_parquet(path, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table(data), path)


def upload(client, path, target="new"):
    with open(path, "rb") as fh:
        return client.post(
            "/uploads",
            data={"target": target, "file": (io.BytesIO(fh.read()), os.path.basename(path))},
            content_type="multipart/form-data",
            follow_redirects=False,
        )


def stage_token_from_redirect(resp):
    return resp.headers["Location"].split("token=")[-1]


def publish_form(token, *, tree_id_column, metrics, batch_no="", time_point="", note=""):
    """metrics: {metric_key: (column, unit)}"""
    form = {
        "token": token,
        "tree_id_column": tree_id_column,
        "batch_no": batch_no,
        "time_point": time_point,
        "note": note,
    }
    for key in ("tree_height", "under_branch_height"):
        if key in metrics:
            col, unit = metrics[key]
            form[f"metric_{key}_col"] = col
            form[f"metric_{key}_unit"] = unit
        else:
            form[f"metric_{key}_col"] = ""
            form[f"metric_{key}_unit"] = "m"
    return form


@pytest.fixture()
def parquet_factory(tmp_path):
    def _factory(name, data):
        path = tmp_path / name
        write_parquet(str(path), data)
        return str(path)

    return _factory


class ReaderProbe:
    """记录“同时有多少个文件在被扫描”，以及每个文件已读到第几行。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.current = 0
        self.peak = 0
        self.started: list[str] = []
        self.rows_scan: dict[str, int] = {}

    def enter(self, name: str) -> None:
        with self.lock:
            self.current += 1
            self.peak = max(self.peak, self.current)
            self.started.append(name)

    def leave(self, name: str) -> None:
        with self.lock:
            self.current -= 1

    def scanned(self, name: str, rows: int) -> None:
        with self.lock:
            self.rows_scan[name] = rows


@pytest.fixture()
def probe(monkeypatch):
    """包装真实读取器，观测下载流水线的并发与读取进度。"""
    import app.download as download

    probe = ReaderProbe()
    real = iter_output_row_segments

    def instrumented(path, tree_id_column, metric_sources, batch_no, version_no):
        probe.enter(batch_no)
        try:
            seen = 0
            for segment in real(
                path, tree_id_column, metric_sources, batch_no, version_no
            ):
                seen += len(segment)
                probe.scanned(batch_no, seen)
                yield segment
        finally:
            probe.leave(batch_no)

    monkeypatch.setattr(download, "iter_output_row_segments", instrumented)
    return probe
