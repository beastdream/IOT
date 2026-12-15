import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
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

if __name__=='__main__': unittest.main()
