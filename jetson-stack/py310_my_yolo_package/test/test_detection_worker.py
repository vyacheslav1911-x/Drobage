import importlib.util
from pathlib import Path
import sys
import time
import unittest

spec = importlib.util.spec_from_file_location('detection_worker', Path(__file__).parents[1] / 'my_yolo_package' / 'detection_worker.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class FakeDetector:
    def __init__(self, failures, result):
        self.failures, self.result, self.calls = failures, result, 0

    def detect(self, frame):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError('offline')
        return self.result


class WorkerTest(unittest.TestCase):
    def wait_result(self, worker):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = worker.poll()
            if result is not None:
                return result
            time.sleep(.005)
        self.fail('worker did not complete')

    def test_retries_then_succeeds_and_keeps_generation(self):
        detector = FakeDetector(2, ['box'])
        worker = m.DetectionWorker(detector, 3, 0)
        try:
            self.assertTrue(worker.start(7, object()))
            self.assertFalse(worker.start(8, object()))
            result = self.wait_result(worker)
            self.assertEqual((result.generation, result.result, result.attempts), (7, ['box'], 3))
        finally:
            worker.close()

    def test_empty_detection_is_not_retried(self):
        detector = FakeDetector(0, [])
        worker = m.DetectionWorker(detector, 3, 0)
        try:
            worker.start(1, object())
            self.assertEqual(self.wait_result(worker).result, [])
            self.assertEqual(detector.calls, 1)
        finally:
            worker.close()

    def test_fallback_only_after_gemini_retries_fail(self):
        primary, fallback = FakeDetector(9, []), FakeDetector(0, ['yolo box'])
        worker = m.DetectionWorker(primary, 2, 0, fallback=fallback)
        try:
            worker.start(3, object())
            result = self.wait_result(worker)
            self.assertEqual((result.source, result.result, result.attempts), ('yolo', ['yolo box'], 2))
            self.assertEqual((primary.calls, fallback.calls), (2, 1))
        finally:
            worker.close()

    def test_valid_empty_result_does_not_trigger_fallback(self):
        primary, fallback = FakeDetector(0, []), FakeDetector(0, ['box'])
        worker = m.DetectionWorker(primary, 2, 0, fallback=fallback)
        try:
            worker.start(1, object())
            self.assertEqual(self.wait_result(worker).source, 'gemini')
            self.assertEqual(fallback.calls, 0)
        finally:
            worker.close()

    def test_errors_are_reported_after_bounded_attempts(self):
        worker = m.DetectionWorker(FakeDetector(9, []), 2, 0)
        try:
            worker.start(1, object())
            result = self.wait_result(worker)
            self.assertEqual((result.error, result.attempts), ('offline', 2))
        finally:
            worker.close()
