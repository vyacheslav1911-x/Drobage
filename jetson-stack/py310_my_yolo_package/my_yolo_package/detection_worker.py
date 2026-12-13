"""Run one detector request outside ROS callbacks, with bounded retries.

The caller polls the worker and owns timeouts and stale-result rejection. A
request cannot be forcibly terminated as a Python thread; the detector itself
must enforce a network timeout. No new request is started while one is running.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class WorkerResult:
    generation: int
    result: object = None
    error: str = ""
    attempts: int = 0
    elapsed_seconds: float = 0.0
    source: str = ""


class DetectionWorker:
    def __init__(self, detector, max_attempts=3, retry_delay=0.5, fallback=None):
        if max_attempts < 1 or retry_delay < 0:
            raise ValueError("Invalid retry configuration")
        self.detector = detector
        # Supplying a fallback is an explicit opt-in by the eventual ROS node.
        self.fallback = fallback
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trash-detector")
        self.future = None

    def start(self, generation, frame):
        if self.future is not None:
            return False
        # The caller must pass a retained snapshot, not a mutable live frame.
        self.future = self.executor.submit(self._run, generation, frame)
        return True

    def _run(self, generation, frame):
        start = time.monotonic()
        for attempt in range(1, self.max_attempts + 1):
            try:
                result = self.detector.detect(frame)
                # A valid empty result means no trash; it is not an API failure.
                return WorkerResult(generation, result=result, attempts=attempt,
                                    elapsed_seconds=time.monotonic() - start, source="gemini")
            except Exception as exc:
                if attempt == self.max_attempts:
                    if self.fallback is not None:
                        try:
                            result = self.fallback.detect(frame)
                            return WorkerResult(generation, result=result, attempts=attempt,
                                                elapsed_seconds=time.monotonic() - start, source="yolo")
                        except Exception as fallback_exc:
                            return WorkerResult(generation, error=f"Gemini: {exc}; YOLO: {fallback_exc}",
                                                attempts=attempt, elapsed_seconds=time.monotonic() - start)
                    return WorkerResult(generation, error=str(exc), attempts=attempt,
                                        elapsed_seconds=time.monotonic() - start)
                time.sleep(self.retry_delay)

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        future, self.future = self.future, None
        return future.result()

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
