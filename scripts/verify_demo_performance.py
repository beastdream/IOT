"""Measure the real demo video without touching its live database, outbox or services."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import sqlite3
import tempfile
import time
from unittest.mock import patch
from backend.app.core.config import DATA,ROOT,Settings
from backend.app.database.store import Store
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.workers.runtime import Runtime

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera-name',default='30sec')
    parser.add_argument('--frames',type=int,default=120)
    args=parser.parse_args()
    connection=sqlite3.connect('file:'+str(DATA/'shsms.sqlite3')+'?mode=ro',uri=True)
    try: cameras=[json.loads(row[0]) for row in connection.execute('SELECT payload FROM cameras')]
    finally: connection.close()
    camera=next(c for c in cameras if c['name']==args.camera_name and c['kind']=='file')
    results=[]
    for provider,model in [('CPUExecutionProvider','best_o2m.onnx'),('auto','best_o2m.onnx'),('auto','best_o2o.onnx')]:
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);store=Store(root/'isolated.sqlite3');metrics=PerformanceMonitor()
            settings=Settings(provider=provider,model=model)
            runtime=Runtime(store,metrics,lambda:settings)
            try:
                with patch('backend.app.workers.runtime.DATA',root):
                    runtime.start(camera,'playback');runtime.capture.max_frames=args.frames
                    began=time.perf_counter();deadline=began+120
                    while runtime.state=='RUNNING' and time.perf_counter()<deadline: time.sleep(.05)
                    elapsed=time.perf_counter()-began
                    runtime.events.join()
                    status=runtime.status()
                    assert status['state']=='COMPLETED',status
                    assert status['queue']['processed_frames']==args.frames,status['queue']
                    assert status['queue']['dropped_frames']==0 and status['queue']['skipped_frames']==0,status['queue']
                    stats=metrics.snapshot()['statistics']
                    result=dict(model=model,requested_provider=provider,backend=status['backend'],
                        source_info=status['source_info'],frames=status['queue'],wall_seconds=elapsed,
                        throughput_fps=args.frames/elapsed,display=status['display'],
                        statistics={key:stats.get(key) for key in ['inference_ms','tracking_ms','temporal_ms','processing_fps','preview_encoding_ms','preview_encoding_fps']})
                    results.append(result)
                    if provider=='auto' and runtime.jpeg:
                        (ROOT/'benchmarks'/'head-overlay-preview.jpg').write_bytes(runtime.jpeg)
                    print(model,provider,'processed',args.frames,'fps',round(result['throughput_fps'],2),'dropped=0 skipped=0',flush=True)
            finally: runtime.close();store.close()
    path=ROOT/'benchmarks'/'demo-performance.json'
    path.write_text(json.dumps({'camera_name':args.camera_name,'input':'User-provided real video, no accuracy ground truth','runs':results},indent=2),encoding='utf-8')
    print('Report:',path)

if __name__=='__main__': main()
