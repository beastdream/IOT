import hashlib
import threading
import time
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
import psutil
from ..core.config import MODEL_DIR
from ..inference.engine import create_backend
from .benchmark_pipeline import measure_pipeline

class BenchmarkEngine:
    def __init__(self,runtime,store,settings_getter):
        self.runtime,self.store,self.settings_getter=runtime,store,settings_getter
        self.state='IDLE'; self.error=None; self.thread=None
        self.cancel=threading.Event()

    def start(self,source,models,provider,warmup=3,frames=100,variants=None):
        with self.runtime.operation_lock:
            if self.runtime.state in {'RUNNING','PAUSED'} or self.runtime.busy_benchmark:
                raise ValueError('Stop monitoring before benchmark')
            self.runtime.stop()
            for model in models:
                if Path(model).name!=model or not (MODEL_DIR/model).is_file(): raise ValueError('Unknown model')
            self.runtime.busy_benchmark=True
            self.state='RUNNING'; self.error=None; self.cancel.clear()
            variants=variants or [dict(scheduler='fifo',tracking=True,temporal=True,adaptive=False)]
            self.thread=threading.Thread(target=self.run,args=(source,models,provider,warmup,frames,variants),name='benchmark',daemon=True)
            self.thread.start()
        return {'state':self.state}

    def run(self,source,models,provider,warmup,frames,variants):
        try:
            with Path(source).open('rb') as file: video_hash=hashlib.file_digest(file,'sha256').hexdigest()
            for model in models:
                if self.cancel.is_set(): break
                settings=self.settings_getter().model_copy(update={'model':model,'provider':provider})
                began=time.perf_counter_ns()
                engine=create_backend(settings)
                init_ms=(time.perf_counter_ns()-began)/1e6
                try:
                    with (MODEL_DIR/model).open('rb') as file: model_hash=hashlib.file_digest(file,'sha256').hexdigest()
                    for variant in variants:
                        if self.cancel.is_set(): break
                        measured=measure_pipeline(engine,source,settings,variant,warmup,frames,self.cancel)
                        result=dict(id=str(uuid4()),mode='BENCHMARK',model=model,model_sha256=model_hash,
                            video_sha256=video_hash,model_size_bytes=(MODEL_DIR/model).stat().st_size,initialization_ms=init_ms,
                            backend=engine.info,config=settings.model_dump(),variant=variant,warmup=warmup,**measured,
                            duplicate_alert_rate=None,
                            accuracy={'precision':None,'recall':None,'f1':None,'map50':None,'map50_95':None,'idf1':None,'hota':None},
                            note='FIFO uses lossless full analysis; latest uses paced playback. Accuracy requires labeled evaluation. No external delivery.',
                            hardware={'cpu':__import__('platform').processor(),'platform':__import__('platform').platform()})
                        self.store.benchmark(result)
                finally:
                    engine.close()
            self.state='CANCELLED' if self.cancel.is_set() else 'COMPLETED'
        except Exception as exc:
            self.state='ERROR'; self.error=type(exc).__name__+': benchmark failed'
            self.store.log('ERROR',self.error)
        finally: self.runtime.busy_benchmark=False

    def close(self):
        self.cancel.set()
        if self.thread: self.thread.join(30)
        if self.thread and self.thread.is_alive(): raise RuntimeError('Benchmark still shutting down')
