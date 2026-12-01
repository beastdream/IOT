"""Run real ONNX models and a synthetic-video smoke path. No accuracy claims.

Run from repository root: python scripts/verify_models.py
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import tempfile
import time
from datetime import datetime,timezone
import numpy as np
from backend.app.core.config import Settings,ROOT
from backend.app.inference.engine import OnnxBackend
from backend.app.database.store import Store
from backend.app.workers.runtime import Runtime
from backend.app.metrics.monitor import PerformanceMonitor
from backend.tests.test_runtime import make_video

def main():
    report={'at':datetime.now(timezone.utc).isoformat(),'input':'Synthetic black frames / generated MJPG. Not detection accuracy validation.','runs':[]}
    for provider in ['CPUExecutionProvider','CUDAExecutionProvider']:
        for model in ['best_o2m.onnx','best_o2o.onnx']:
            backend=OnnxBackend(Settings(model=model,provider=provider))
            try:
                image=np.zeros((480,640,3),dtype=np.uint8)
                for _ in range(3): backend.predict(image)
                samples=[]
                for _ in range(30):
                    began=time.perf_counter_ns(); detections,metrics=backend.predict(image)
                    samples.append({**metrics,'total_ms':(time.perf_counter_ns()-began)/1e6})
                stats={}
                for k in samples[0]:
                    values=[s[k] for s in samples if s[k] is not None]
                    stats[k]={'average':float(np.mean(values)),'p95':float(np.percentile(values,95)),
                              'p99':float(np.percentile(values,99))} if values else None
                run={'model':model,'backend':backend.info,'frames':len(samples),'warmup':3,'statistics':stats}
                report['runs'].append(run)
                print(model,provider,'total P95 ms',round(stats['total_ms']['p95'],2),flush=True)
            finally: backend.close()
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp); path=directory/'smoke.avi'; make_video(path,12)
        store=Store(directory/'smoke.sqlite3'); metrics=PerformanceMonitor(); settings=Settings()
        runtime=Runtime(store,metrics,lambda:settings)
        try:
            runtime.start(dict(id='smoke-camera',name='Real ONNX synthetic input',location='TEST',kind='file',source=str(path)),'analysis')
            deadline=time.monotonic()+30
            while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.05)
            runtime.events.join()
            status=runtime.status()
            assert status['state']=='COMPLETED',status
            assert status['queue']['processed_frames']==12,status
            report['video_smoke']={'state':status['state'],'queue':status['queue'],'backend':status['backend']}
        finally: runtime.close(); store.close()
    destination=ROOT/'benchmarks'/'model-verification.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Report:',destination)

if __name__=='__main__': main()
