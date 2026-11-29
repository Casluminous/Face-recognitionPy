# tests/test_inference_worker.py
import time

import numpy as np

from face_recognition.processing.frames import FrameResult
from face_recognition.ui.workers import InferenceContext, InferenceWorker


class SlowProcessor:
    def __init__(self, delay=0.12):
        self.delay = delay
        self.seen = []

    def process(self, frame, cur, bright_mode, gender_on, static=False, recognition_on=True):
        self.seen.append(int(frame[0, 0, 0]))
        time.sleep(self.delay)
        return FrameResult(frame, frame.copy(), "", "", False, [])


class BoomProcessor:
    def __init__(self):
        self.calls = 0

    def process(self, *a, **k):
        self.calls += 1
        raise RuntimeError("boom")


def _ctx(n):
    return InferenceContext(n, False, False, False, generation=7)


def _pump_until(qapp, condition, timeout=2.0):
    """Deliver queued cross-thread signals; tests run no main event loop."""
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


def test_latest_frame_wins_and_dropped_counts(qapp):
    proc = SlowProcessor()
    w = InferenceWorker(proc)
    results = []
    w.result_ready.connect(lambda res, fps, gen: results.append((fps, gen)))
    w.start()
    w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05)  # worker đang xử lý frame 1
    for marker, n in [(2, 2), (3, 3), (4, 4), (5, 5)]:
        f = np.zeros((10, 10, 3), np.uint8)
        f[0, 0, 0] = marker
        w.submit(f, _ctx(n))
    w.stop()
    _pump_until(qapp, lambda: results)
    assert proc.seen[0] == 0  # frame 1 (marker 0)
    assert proc.seen[-1] == 5  # chỉ frame mới nhất còn lại
    assert w.dropped == 3  # 4 lần submit, 1 lần vào slot cuối
    assert any(gen == 7 and fps > 0 for fps, gen in results)


def test_stop_returns_quickly_while_processing(qapp):
    w = InferenceWorker(SlowProcessor(0.3))
    w.start()
    w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05)
    t0 = time.perf_counter()
    w.stop()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.5
    assert w.isFinished()


def test_processor_error_emits_error_and_keeps_running(qapp):
    boom = BoomProcessor()
    w = InferenceWorker(boom)
    errors = []
    w.error.connect(errors.append)
    w.start()
    w.submit(np.zeros((10, 10, 3), np.uint8), _ctx(1))
    time.sleep(0.05)
    w.stop()
    _pump_until(qapp, lambda: errors)
    assert errors and "boom" in errors[0]
    assert boom.calls >= 1
