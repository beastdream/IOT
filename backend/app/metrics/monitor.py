from collections import defaultdict,deque
import threading
import time
import psutil
import numpy as np

class PerformanceMonitor:
    def __init__(self):
        self.lock=threading.RLock()
        self.samples=defaultdict(lambda:deque(maxlen=2000))
        self.resources={}
        self.history=deque(maxlen=300)
        self.last_resource=0
        self.fps={}

    def begin_session(self):
        with self.lock:
            self.samples.clear(); self.fps.clear(); self.history.clear()

    def add(self,**metrics):
        with self.lock:
            for k,v in metrics.items():
                if v is not None: self.samples[k].append(float(v))

    def tick(self,name):
        with self.lock:
            now=time.perf_counter()
            last=self.fps.get(name)
            if last and now>last:
                self.add(**{name:1/(now-last)})
            self.fps[name]=now

    def sample_resources(self):
        # Called by aggregation worker, never inference.
        resource=dict(cpu_percent=psutil.cpu_percent(),ram_mb=psutil.Process().memory_info().rss/1048576,
                      disk_percent=psutil.disk_usage('.').percent,gpu_percent=None,vram_mb=None,gpu_temperature=None)
        try:
            import pynvml
            pynvml.nvmlInit()
            device=pynvml.nvmlDeviceGetHandleByIndex(0)
            resource.update(gpu_percent=pynvml.nvmlDeviceGetUtilizationRates(device).gpu,
                vram_mb=pynvml.nvmlDeviceGetMemoryInfo(device).used/1048576,
                gpu_temperature=pynvml.nvmlDeviceGetTemperature(device,0))
        except Exception:
            pass
        with self.lock:
            self.resources=resource
            self.history.append(dict(timestamp=time.time(),**resource,**{k:v[-1] for k,v in self.samples.items() if v}))

    def snapshot(self):
        with self.lock:
            samples={k:np.array(v) for k,v in self.samples.items() if v}
            resources=self.resources.copy(); history=list(self.history)
        # Percentile aggregation must not hold the lock needed by inference add()/tick().
        result={}
        for k,a in samples.items():
            p50,p95,p99=np.percentile(a,[50,95,99])
            result[k]=dict(min=float(a.min()),max=float(a.max()),average=float(a.mean()),std=float(a.std()),
                p50=float(p50),p95=float(p95),p99=float(p99),latest=float(a[-1]),count=len(a))
        return dict(statistics=result,resources=resources,history=history,
                    camera_to_application_ms=None,esp32_ack_ms=result.get('esp32_ack_ms'))
