import threading
import time
from collections import deque

class FrameBuffer:
    """Bounded latest-frame queue or lossless FIFO with cancellation."""
    def __init__(self, capacity=3, lossless=False):
        self.capacity, self.lossless = capacity, lossless
        self.items = deque()
        self.condition = threading.Condition()
        self.closed = False
        self.received = self.processed = self.dropped = self.skipped = 0
        self.dequeued=0

    def put(self, frame):
        with self.condition:
            self.received += 1
            while len(self.items) >= self.capacity and self.lossless and not self.closed:
                self.condition.wait(.2)
            if self.closed:
                return False
            if len(self.items) >= self.capacity:
                self.items.popleft()
                self.dropped += 1
            frame.queued_ns = time.perf_counter_ns()
            self.items.append(frame)
            self.condition.notify_all()
            return True

    def get(self, timeout=.2):
        with self.condition:
            self.condition.wait_for(lambda: self.items or self.closed, timeout)
            if not self.items:
                return None
            if not self.lossless:
                while len(self.items) > 1:
                    self.items.popleft()
                    self.dropped += 1
            frame = self.items.popleft()
            self.dequeued += 1
            self.condition.notify_all()
            return frame

    def sampled_out(self):
        with self.condition:
            self.received+=1; self.skipped+=1

    def mark_processed(self):
        with self.condition: self.processed+=1

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def stats(self):
        with self.condition:
            return dict(received_frames=self.received, processed_frames=self.processed,
                        dequeued_frames=self.dequeued,
                        dropped_frames=self.dropped, skipped_frames=self.skipped,
                        queue_backlog=len(self.items), frame_drop_rate=self.dropped / max(1,self.received))

class AdaptiveScheduler:
    def __init__(self, target_fps):
        self.target = target_fps
        self.ema = None
        self.last_adjust = 0

    def observe(self, elapsed, backlog, cpu):
        self.ema = elapsed if self.ema is None else .15 * elapsed + .85 * self.ema
        now = time.monotonic()
        if now - self.last_adjust >= 2:
            sustainable = 1 / max(.001, self.ema)
            desired = min(self.target, sustainable * (.85 if backlog > 1 or cpu > 90 else .98))
            self.last_adjust = now
            return max(1, desired)
        return None
