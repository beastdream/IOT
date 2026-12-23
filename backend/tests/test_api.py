import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.config import Settings

class API(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{'SHSMS_API_TOKEN':'test-api-token'})
        self.env.start()
        self.data=patch('backend.app.main.DATA',Path(self.temp.name)); self.data.start()
        self.settings=patch('backend.app.main.load_settings',return_value=Settings()); self.settings.start()
        self.client=TestClient(app); self.client.__enter__()
        self.headers={'Authorization':'Bearer test-api-token'}
    def tearDown(self):
        self.client.__exit__(None,None,None); self.settings.stop(); self.data.stop(); self.env.stop(); self.temp.cleanup()
    def test_health_and_auth(self):
        self.assertEqual(self.client.get('/api/health').status_code,200)
        self.assertEqual(self.client.get('/api/settings').status_code,401)
        self.assertEqual(self.client.get('/api/settings',headers=self.headers).status_code,200)
    def test_session_probe_is_public_and_does_not_expose_token(self):
        response=self.client.get('/api/auth/session')
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json(),{'authenticated':False,'configured':True})
        self.assertNotIn('test-api-token',response.text)
        self.client.post('/api/auth/session',headers=self.headers)
        self.assertTrue(self.client.get('/api/auth/session').json()['authenticated'])
    def test_wrong_login_does_not_create_session(self):
        self.assertEqual(self.client.post('/api/auth/session',headers={'Authorization':'Bearer wrong'}).status_code,401)
        self.assertFalse(self.client.get('/api/auth/session').json()['authenticated'])
    def test_cookie_auth_ws_and_csrf(self):
        self.assertEqual(self.client.post('/api/auth/session',headers=self.headers).status_code,204)
        self.assertEqual(self.client.get('/api/system/status').status_code,200)
        self.assertEqual(self.client.post('/api/monitor/stop',headers={'Origin':'https://evil.test'}).status_code,403)
        with self.client.websocket_connect('/ws/status',headers={'Origin':'http://127.0.0.1:8000'}) as ws:
            self.assertEqual(ws.receive_json()['state'],'STOPPED')
        # Deployed behind a public host name: its own page may connect, any other site may not.
        with self.client.websocket_connect('/ws/status',headers={'Origin':'https://testserver'}) as ws:
            self.assertEqual(ws.receive_json()['state'],'STOPPED')
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect('/ws/status',headers={'Origin':'https://evil.test'}) as ws: ws.receive_json()
    def test_camera_validation_and_redaction(self):
        self.assertEqual(self.client.post('/api/cameras',headers=self.headers,json={'name':'bad','kind':'webcam','source':-1}).status_code,422)
        result=self.client.post('/api/cameras',headers=self.headers,json={'name':'Gate','kind':'stream','source':'rtsp://user:password@127.0.0.1:554/live?key=secret'})
        self.assertEqual(result.status_code,200)
        self.assertNotIn('password',result.text); self.assertNotIn('secret',result.text)
        self.assertEqual(len(self.client.get('/api/cameras',headers=self.headers).json()),1)
    def test_no_fake_metrics_or_online(self):
        result=self.client.get('/api/metrics',headers=self.headers).json()
        self.assertIsNone(result['camera_to_application_ms'])
        services=self.client.get('/api/system/status',headers=self.headers).json()['services']
        self.assertTrue(all(v['status'] in {'NOT_CONFIGURED','DISABLED'} for v in services.values()))
    def test_upload_rejects_unsafe_and_invalid_video(self):
        self.assertEqual(self.client.post('/api/videos/upload',headers=self.headers,files={'file':('test.exe',b'bad')}).status_code,422)
        self.assertEqual(self.client.post('/api/videos/upload',headers=self.headers,files={'file':('test.mp4',b'bad')}).status_code,422)
    def test_upload_resolution_limit(self):
        import cv2,numpy as np
        video=Path(self.temp.name)/'wide.avi'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(320,240))
        for _ in range(3): writer.write(np.zeros((240,320,3),np.uint8))
        writer.release()
        upload=lambda:self.client.post('/api/videos/upload',headers=self.headers,files={'file':('wide.avi',video.read_bytes())})
        with patch.dict(os.environ,{'SHSMS_MAX_SOURCE_SIDE':'200'}):
            refused=upload()
        self.assertEqual(refused.status_code,422)
        self.assertIn('320×240 vượt giới hạn 200 px',refused.json()['detail'])
        self.assertEqual(list((Path(self.temp.name)/'uploads').iterdir()),[])
        self.assertEqual(upload().status_code,200)
    def test_environment_defaults_apply_until_settings_are_saved(self):
        from backend.app.core import config
        with patch.object(config,'DATA',Path(self.temp.name)),patch.dict(os.environ,{'SHSMS_DEFAULT_SETTINGS':'{"provider":"auto","telegram_enabled":true}'}):
            loaded=config.load_settings(); self.assertEqual((loaded.provider,loaded.telegram_enabled),('auto',True))
            config.save_settings(Settings()); self.assertFalse(config.load_settings().telegram_enabled)
    def test_settings_validation(self):
        self.assertEqual(self.client.put('/api/settings',headers=self.headers,json={'target_fps':0}).status_code,422)
        self.assertEqual(self.client.put('/api/settings',headers=self.headers,json={'class_mapping':{0:'person'}}).status_code,422)
        self.assertEqual(self.client.put('/api/settings',headers=self.headers,json={'model':'../bad.onnx'}).status_code,422)
    def test_upload_limit_checked_before_multipart_decode(self):
        response=self.client.post('/api/videos/upload',headers={**self.headers,'Content-Length':str(2*1024*1024*1024)},content=b'')
        self.assertEqual(response.status_code,413)
    def test_empty_history_and_missing_event(self):
        self.assertEqual(self.client.get('/api/violations',headers=self.headers).json()['total'],0)
        self.assertEqual(self.client.get('/api/violations/missing',headers=self.headers).status_code,404)

    def test_cuda_required_monitoring_rejects_cpu_only_runtime(self):
        camera = self.client.post('/api/cameras', headers=self.headers, json={
            'name': 'GPU test', 'kind': 'webcam', 'source': 0,
        }).json()
        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']), \
                patch('onnxruntime.InferenceSession') as create_session:
            response = self.client.post('/api/monitor/start', headers=self.headers, json={'camera_id': camera['id']})
        self.assertEqual(response.status_code, 503)
        self.assertIn('CUDA is unavailable', response.json()['detail'])
        create_session.assert_not_called()
        self.assertEqual(self.client.get('/api/monitor/status', headers=self.headers).json()['state'], 'STOPPED')

    def test_pagination_endpoints_and_metrics_reset(self):
        for i in range(4):
            self.client.post('/api/cameras', headers=self.headers, json={'name': f'Gate {i}', 'location': 'North', 'kind': 'webcam', 'source': i})
        full = self.client.get('/api/cameras', headers=self.headers).json()
        self.assertIsInstance(full, list)
        self.assertEqual(len(full), 4)
        paged = self.client.get('/api/cameras?page=2&limit=2', headers=self.headers).json()
        self.assertEqual((paged['total'], paged['page'], paged['total_pages'], len(paged['items']), paged['has_prev'], paged['has_next']), (4, 2, 2, 2, True, False))
        logs_res = self.client.get('/api/logs?page=1&limit=10', headers=self.headers).json()
        self.assertIn('items', logs_res)
        self.assertIn('total_pages', logs_res)
        bench_res = self.client.get('/api/benchmark/results?page=1&limit=5', headers=self.headers).json()
        self.assertEqual((bench_res['page'], bench_res['limit'], bench_res['total']), (1, 5, 0))
        viol_res = self.client.get('/api/violations?page=1&limit=10', headers=self.headers).json()
        self.assertEqual((viol_res['limit'], viol_res['total_pages']), (10, 1))
        metrics = self.client.get('/api/metrics', headers=self.headers).json()
        self.assertIn('summary', metrics)
        self.assertIn('breakdown', metrics['summary'])
        reset = self.client.post('/api/metrics/reset', headers=self.headers)
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.json()['statistics'], {})
        cam_id = full[0]['id']
        tid_reset = self.client.post(f'/api/cameras/{cam_id}/reset-track-id', headers=self.headers)
        self.assertEqual(tid_reset.status_code, 200)
        self.assertEqual(tid_reset.json()['next_track_id'], 1)
        self.assertEqual(self.client.post('/api/cameras/missing/reset-track-id', headers=self.headers).status_code, 404)

if __name__=='__main__': unittest.main()
