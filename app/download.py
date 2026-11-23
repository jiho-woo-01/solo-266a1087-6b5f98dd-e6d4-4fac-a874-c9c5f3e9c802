"""并表下载的流水线：有限并发预读 + 有序发送 + 失败/断开即停。

设计要点：

* **最多同时读两批**：用一个固定大小的“在途窗口”，队首批次读完（且下一批
  已补入）才会启动新批次，因此任意时刻最多 ``MAX_CONCURRENT_BATCH_READS``
  个文件在被扫描/换算。
* **缓冲量有界**：每个在途批次只有一个深度为 ``SEGMENT_QUEUE_DEPTH`` 的段队列，
  每个段最多 ``READ_BATCH_SIZE`` 行。待发数据上限 = 并发批次数 × 队列深度 ×
  段大小，与文件行数、所选批次数都无关。浏览器接收慢时，发送端停在 ``yield``
  上，读者阻塞在队列 ``put`` 上，不会继续往下读。
* **按批号、批内原行序发送**：只有队首批次会被发送；队首批次读出一段就发一段，
  无需等整批读完；后续批次可以和队首批次并行读取和换算。
* **出错即停**：任一批读取/换算抛错、或客户端断开（流生成器被关闭），
  都通过共享的取消事件通知所有线程停止；线程与段队列在 ``finally`` 中释放。
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Iterator

from .constants import MAX_CONCURRENT_BATCH_READS, SEGMENT_QUEUE_DEPTH
from .parquet_tools import iter_output_row_segments

_END = object()


@dataclass(frozen=True)
class MergeSource:
    """参与并表的一个批次正式版。"""

    path: str
    tree_id_column: str
    metric_sources: dict[str, tuple[str, str]]
    batch_no: str
    version_no: int


class MergeDownloadError(Exception):
    """下载过程中某个批次读取/换算失败。"""

    def __init__(self, batch_no: str, cause: BaseException):
        super().__init__(f"批次「{batch_no}」读取失败：{cause}")
        self.batch_no = batch_no
        self.cause = cause


class _Cancelled(Exception):
    """内部信号：下载已取消，读取线程静默退出。"""


class _SourceStream:
    """单个批次的读取线程：按段推入有界队列，直到读完、出错或被取消。"""

    def __init__(
        self,
        source: MergeSource,
        cancel: threading.Event,
        failure: list[tuple[str, BaseException]],
    ):
        self.source = source
        self._cancel = cancel
        self._failure = failure
        self._queue: queue.Queue = queue.Queue(maxsize=SEGMENT_QUEUE_DEPTH)
        self._thread = threading.Thread(
            target=self._run,
            name=f"merge-read-{source.batch_no}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            segments = iter_output_row_segments(
                self.source.path,
                self.source.tree_id_column,
                self.source.metric_sources,
                self.source.batch_no,
                self.source.version_no,
            )
            try:
                for segment in segments:
                    self._put(segment)
            finally:
                segments.close()  # 关闭 Parquet 文件句柄，释放资源
        except _Cancelled:
            return
        except BaseException as exc:  # 记录后由发送端统一中断整个下载
            self._failure.append((self.source.batch_no, exc))
            self._cancel.set()
            return
        try:
            self._put(_END)
        except _Cancelled:
            pass

    def _put(self, item) -> None:
        while not self._cancel.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return
            except queue.Full:
                continue
        raise _Cancelled

    def get(self) -> list[dict[str, str]] | None:
        """取下一段；本批读完返回 None。被取消时抛 _Cancelled。"""
        while not self._cancel.is_set():
            try:
                item = self._queue.get(timeout=0.05)
                return None if item is _END else item
            except queue.Empty:
                if not self._thread.is_alive() and self._queue.empty():
                    raise _Cancelled  # 线程异常退出且没留下结束标记
        raise _Cancelled


def iter_merge_segments(sources: list[MergeSource]) -> Iterator[list[dict[str, str]]]:
    """按 ``sources`` 顺序（调用方已按批次号排序）产出输出行段。

    同时最多读取 ``MAX_CONCURRENT_BATCH_READS`` 个批次；发送端永远先取队首
    批次，因此全局行序是“先批次号、再批内原行序”。
    """
    if not sources:
        return

    cancel = threading.Event()
    failure: list[tuple[str, BaseException]] = []
    active: list[_SourceStream] = []
    pending = iter(sources)

    def start_next() -> bool:
        source = next(pending, None)
        if source is None:
            return False
        stream = _SourceStream(source, cancel, failure)
        stream.start()
        active.append(stream)
        return True

    def stopped() -> bool:
        """下载已被取消时返回 True；若有失败则抛出对应的下载错误。"""
        if not cancel.is_set():
            return False
        if failure:
            batch_no, exc = failure[0]
            raise MergeDownloadError(batch_no, exc)
        return True

    try:
        while len(active) < MAX_CONCURRENT_BATCH_READS and start_next():
            pass

        while active:
            stream = active[0]
            try:
                segment = stream.get()
            except _Cancelled:
                # 有失败则抛出下载错误；否则说明下载已被取消/线程已结束，停止。
                stopped()
                return
            if segment is not None:
                yield segment
                if stopped():
                    return
                continue

            # 队首批次读完：等其线程收尾，再补入下一批，保持窗口大小
            stream.join()
            active.pop(0)
            if stopped():
                return
            start_next()
    finally:
        cancel.set()
        for stream in active:
            stream.join(timeout=5)
