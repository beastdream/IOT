"""Own a local server for end-to-end verification, then verify graceful shutdown."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import threading
import time
import json
import httpx
import uvicorn
from scripts.verify_http import main as verify_http

def main():
    server=uvicorn.Server(uvicorn.Config('backend.app.main:app',host='127.0.0.1',port=8001,log_level='warning',access_log=False))
    worker=threading.Thread(target=server.run,name='verification-server',daemon=True)
    worker.start()
    try:
        deadline=time.monotonic()+15
        while not server.started:
            if not worker.is_alive(): raise RuntimeError('Server failed to start; check port 8001')
            if time.monotonic()>deadline: raise RuntimeError('Server startup timeout')
            time.sleep(.05)
        verify_http()
    finally:
        start=time.monotonic(); server.should_exit=True
        worker.join(35)
        if worker.is_alive(): raise RuntimeError('Graceful server shutdown timed out')
        elapsed=time.monotonic()-start
        print(f'Graceful server and worker shutdown: {elapsed:.2f}s')
    path=Path(__file__).resolve().parents[1]/'benchmarks'/'http-verification.json'
    report=json.loads(path.read_text('utf-8'));report['graceful_shutdown_seconds']=elapsed
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__': main()
