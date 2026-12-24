"""Verify the running local server, built React assets and real ONNX control/benchmark path.

No external service requests are made. Uses a short, labeled synthetic clip.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import tempfile
import time
import httpx
from dotenv import dotenv_values
from backend.app.core.config import ROOT,DATA
from backend.tests.test_runtime import make_video

def main():
    env=dotenv_values(ROOT/'.env') if (ROOT/'.env').exists() else {}
    username=env.get('SHSMS_ADMIN_USERNAME') or 'Admin'
    password=env.get('SHSMS_ADMIN_PASSWORD') or 'Admin@123456'
    report={}
    with httpx.Client(base_url='http://127.0.0.1:8001',timeout=30,trust_env=False) as client:
        assert client.get('/api/health').status_code==200
        root=client.get('/'); assert root.status_code==200 and 'SHSMS' in root.text
        report['dashboard_http']=root.status_code
        assert client.get('/api/settings').status_code==401
        response=client.post('/api/auth/session',json={'username':username,'password':password})
        assert response.status_code==200
        assert client.get('/api/settings').status_code==200
        assert len(client.get('/api/models').json())>=2
        camera=None
        try:
            with tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'SYNTHETIC-HTTP-TEST.avi'; make_video(path,12)
                with path.open('rb') as video:
                    response=client.post('/api/videos/upload',files={'file':(path.name,video,'video/x-msvideo')})
                response.raise_for_status(); camera=response.json()
            response=client.post('/api/monitor/start',json={'camera_id':camera['id'],'mode':'analysis'})
            response.raise_for_status()
            assert response.json()['mode']=='SIMULATION'
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                status=client.get('/api/monitor/status').json()
                if status['state']!='RUNNING': break
                time.sleep(.1)
            assert status['state']=='COMPLETED',status
            assert status['queue']['processed_frames']==12,status
            with client.stream('GET','/api/video/mjpeg',timeout=5) as response:
                assert response.status_code==200
                first=next(response.iter_bytes())
                assert b'Content-Type: image/jpeg' in first
            report['real_onnx_video']=dict(state=status['state'],queue=status['queue'])
            from websockets.sync.client import connect
            cookie='; '.join(k+'='+v for k,v in client.cookies.items())
            with connect('ws://127.0.0.1:8001/ws/status',origin='http://127.0.0.1:8001',additional_headers={'Cookie':cookie}) as socket:
                assert json.loads(socket.recv())['mode']=='SIMULATION'
            report['websocket']='passed'
            client.post('/api/monitor/stop').raise_for_status()
            before={r['id'] for r in client.get('/api/benchmark/results').json()['items']}
            response=client.post('/api/benchmark/start',json={'camera_id':camera['id'],'models':['best_o2m.onnx','best_o2o.onnx'],
                'provider':'CUDAExecutionProvider','frames':12,'warmup':2})
            response.raise_for_status()
            deadline=time.monotonic()+60
            while time.monotonic()<deadline:
                benchmark=client.get('/api/benchmark/results').json()
                if benchmark['state']!='RUNNING': break
                time.sleep(.2)
            assert benchmark['state']=='COMPLETED',benchmark
            results=[r for r in benchmark['items'] if r['id'] not in before]
            assert len(results)==2
            assert all(r['measured_frames']==12 and r['queue']['dropped_frames']==0 for r in results)
            report['api_benchmark']=[{'model':r['model'],'frames':r['measured_frames'],'statistics':r['statistics'],
                                      'backend':r['backend'],'event_count':r['event_count']} for r in results]
        finally:
            client.post('/api/monitor/stop')
            if camera:
                client.delete('/api/cameras/'+camera['id'])
                uploaded=Path(camera['source']).resolve()
                if uploaded.is_relative_to((DATA/'uploads').resolve()): uploaded.unlink(missing_ok=True)
    destination=ROOT/'benchmarks'/'http-verification.json'
    destination.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('HTTP, built dashboard, authenticated WebSocket, MJPEG, real ONNX video and O2M/O2O benchmark passed.')
    print('Report:',destination)

if __name__=='__main__': main()
