from collections import defaultdict, deque
import threading
import time
import psutil
import numpy as np

COMPUTE_STAGES = (
    'preprocessing_ms',
    'inference_ms',
    'postprocessing_ms',
    'tracking_ms',
    'association_ms',
    'temporal_ms',
)


class PerformanceMonitor:
    def __init__(self, warmup_frames=3, fps_window_seconds=2.0):
        self.lock = threading.RLock()
        self.warmup_frames = max(0, int(warmup_frames))
        self.fps_window_seconds = float(fps_window_seconds)
        self.samples = defaultdict(lambda: deque(maxlen=2000))
        self.warmup_samples = defaultdict(lambda: deque(maxlen=64))
        self.interval_samples = defaultdict(list)
        self.resources = {}
        self.history = deque(maxlen=300)
        self.fps_events = defaultdict(lambda: deque(maxlen=600))
        self.fps_counts = defaultdict(int)
        self.session_started = None
        self.paused_at = None
        self.paused_total = 0.0
        self.source_fps = None
        self.frame_observations = 0
        self._nvml_state = None  # None=untried, True=ready, False=unavailable
        self._nvml_handle = None

    def begin_session(self, source_fps=None):
        with self.lock:
            self.samples.clear()
            self.warmup_samples.clear()
            self.interval_samples.clear()
            self.history.clear()
            self.fps_events.clear()
            self.fps_counts.clear()
            self.session_started = time.perf_counter()
            self.paused_at = None
            self.paused_total = 0.0
            self.source_fps = source_fps if (source_fps and source_fps > 0) else None
            self.frame_observations = 0

    def reset_samples(self):
        with self.lock:
            self.samples.clear()
            self.warmup_samples.clear()
            self.interval_samples.clear()
            self.history.clear()
            self.fps_events.clear()
            self.fps_counts.clear()
            self.session_started = time.perf_counter()
            self.paused_total = 0.0
            self.paused_at = None
            self.frame_observations = 0

    def set_source_fps(self, fps):
        if fps and 0 < fps < 1000:
            with self.lock:
                self.source_fps = float(fps)

    def mark_pause(self):
        with self.lock:
            if self.paused_at is None:
                self.paused_at = time.perf_counter()

    def mark_resume(self):
        with self.lock:
            if self.paused_at is not None:
                self.paused_total += max(0.0, time.perf_counter() - self.paused_at)
                self.paused_at = None
                # Reset sliding-window timestamps so pause duration never distorts FPS.
                self.fps_events.clear()

    def add(self, **metrics):
        with self.lock:
            for k, v in metrics.items():
                if v is not None:
                    val = float(v)
                    self.samples[k].append(val)
                    self.interval_samples[k].append(val)

    def add_frame(self, **metrics):
        """Record per-frame pipeline timings while isolating initial warm-up frames."""
        with self.lock:
            self.frame_observations += 1
            is_warmup = self.frame_observations <= self.warmup_frames
            target = self.warmup_samples if is_warmup else self.samples
            for k, v in metrics.items():
                if v is not None:
                    val = float(v)
                    target[k].append(val)
                    if not is_warmup:
                        self.interval_samples[k].append(val)

    def tick(self, name):
        """Record a frame completion and compute true sliding-window FPS (N / elapsed)."""
        with self.lock:
            now = time.perf_counter()
            if self.session_started is None:
                self.session_started = now
            events = self.fps_events[name]
            events.append(now)
            self.fps_counts[name] += 1
            cutoff = now - self.fps_window_seconds
            while len(events) > 2 and events[0] < cutoff:
                events.popleft()
            if len(events) >= 2:
                span = events[-1] - events[0]
                if span > 1e-6:
                    fps = (len(events) - 1) / span
                    self.samples[name].append(fps)
                    self.interval_samples[name].append(fps)

    def _read_gpu(self):
        if self._nvml_state is False:
            return None, None, None
        try:
            import pynvml
            if self._nvml_state is None:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self._nvml_state = True
            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu
            vram = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).used / 1048576
            temp = pynvml.nvmlDeviceGetTemperature(self._nvml_handle, 0)
            return util, vram, temp
        except Exception:
            self._nvml_state = False
            self._nvml_handle = None
            return None, None, None

    def sample_resources(self):
        # Called by aggregation worker (1 Hz), never inside the per-frame inference hot path.
        gpu_percent, vram_mb, gpu_temperature = self._read_gpu()
        resource = dict(
            cpu_percent=psutil.cpu_percent(),
            ram_mb=psutil.Process().memory_info().rss / 1048576,
            disk_percent=psutil.disk_usage('.').percent,
            gpu_percent=gpu_percent,
            vram_mb=vram_mb,
            gpu_temperature=gpu_temperature,
        )
        with self.lock:
            self.resources = resource
            point = dict(timestamp=time.time(), **resource)
            # Aggregate per-second interval averages (and P95 for key latencies) instead of single noisy v[-1].
            keys = set(self.interval_samples) | set(self.samples)
            for k in keys:
                bucket = self.interval_samples.get(k)
                if bucket:
                    arr = np.asarray(bucket, dtype=np.float64)
                    point[k] = float(arr.mean())
                    if k.endswith('_ms'):
                        point[k + '_p95'] = float(np.percentile(arr, 95))
                elif self.samples.get(k):
                    point[k] = float(self.samples[k][-1])
            self.interval_samples.clear()
            self.history.append(point)

    def _active_duration(self):
        if self.session_started is None:
            return 0.0
        now = self.paused_at if self.paused_at is not None else time.perf_counter()
        return max(0.0, now - self.session_started - self.paused_total)

    def snapshot(self):
        with self.lock:
            all_keys = set(self.samples) | set(self.warmup_samples)
            samples = {}
            for k in all_keys:
                buf = self.samples.get(k)
                if buf:
                    samples[k] = np.asarray(buf, dtype=np.float64)
                elif self.warmup_samples.get(k):
                    samples[k] = np.asarray(self.warmup_samples[k], dtype=np.float64)
            resources = self.resources.copy()
            history = list(self.history)
            fps_counts = dict(self.fps_counts)
            active_duration = self._active_duration()
            source_fps = self.source_fps
            warmup_excluded = min(self.frame_observations, self.warmup_frames) if self.frame_observations > self.warmup_frames else 0

        # Percentile aggregation runs outside the lock needed by inference add()/tick().
        result = {}
        for k, a in samples.items():
            p50, p95, p99 = np.percentile(a, [50, 95, 99])
            result[k] = dict(
                min=float(a.min()),
                max=float(a.max()),
                average=float(a.mean()),
                std=float(a.std()),
                p50=float(p50),
                p95=float(p95),
                p99=float(p99),
                jitter=float(p95 - p50),
                latest=float(a[-1]),
                count=int(len(a)),
            )

        session_fps = {
            name: round(count / active_duration, 3)
            for name, count in fps_counts.items()
            if active_duration > 1e-3 and count > 0
        }
        window_fps = {
            name: result[name]['latest']
            for name in ('input_fps', 'processing_fps', 'display_fps', 'preview_encoding_fps')
            if name in result
        }
        compute_avg = result.get('pipeline_compute_ms', {}).get('average')
        compute_capacity_fps = (1000.0 / compute_avg) if (compute_avg and compute_avg > 0) else None
        proc_fps = window_fps.get('processing_fps') or session_fps.get('processing_fps')
        realtime_factor = (proc_fps / source_fps) if (proc_fps and source_fps and source_fps > 0) else None

        breakdown = []
        stage_total = sum(result[s]['average'] for s in COMPUTE_STAGES if s in result)
        for stage in COMPUTE_STAGES:
            if stage in result:
                avg_ms = result[stage]['average']
                breakdown.append(dict(
                    stage=stage,
                    average_ms=avg_ms,
                    p95_ms=result[stage]['p95'],
                    share_percent=(100.0 * avg_ms / stage_total) if stage_total > 0 else 0.0,
                ))
        bottleneck_stage = max(breakdown, key=lambda x: x['average_ms']) if breakdown else None
        summary = dict(
            active_duration_s=round(active_duration, 2),
            warmup_excluded=warmup_excluded,
            source_fps=source_fps,
            window_fps=window_fps,
            session_fps=session_fps,
            compute_capacity_fps=compute_capacity_fps,
            realtime_factor=realtime_factor,
            bottleneck=bottleneck_stage,
            breakdown=breakdown,
        )
        return dict(
            statistics=result,
            resources=resources,
            history=history,
            summary=summary,
            camera_to_application_ms=None,
            esp32_ack_ms=result.get('esp32_ack_ms'),
        )
