import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.config import Settings, load_settings

ADMIN_CREDENTIALS = {'username': 'Admin', 'password': 'Admin@123456'}


class API(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop('SHSMS_ADMIN_USERNAME', None)
        os.environ.pop('SHSMS_ADMIN_PASSWORD', None)
        self.data = patch('backend.app.main.DATA', Path(self.temp.name))
        self.data.start()
        self.settings = patch('backend.app.main.load_settings', return_value=Settings())
        self.settings.start()
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.settings.stop()
        self.data.stop()
        self.env.stop()
        self.temp.cleanup()

    def sign_in(self):
        res = self.client.post('/api/auth/session', json=ADMIN_CREDENTIALS)
        self.assertEqual(res.status_code, 200)
        return res

    def test_health_and_admin_auth_lifecycle(self):
        self.assertEqual(self.client.get('/api/health').status_code, 200)
        self.assertEqual(self.client.get('/api/settings').status_code, 401)
        res = self.sign_in()
        body = res.json()
        self.assertTrue(body['authenticated'])
        self.assertEqual(body['username'], 'Admin')
        self.assertTrue(body.get('token'))
        self.assertEqual(self.client.get('/api/settings').status_code, 200)
        # Logout invalidates session cookie and blocks subsequent requests
        self.assertEqual(self.client.delete('/api/auth/session').status_code, 204)
        self.assertFalse(self.client.get('/api/auth/session').json()['authenticated'])
        self.assertEqual(self.client.get('/api/settings').status_code, 401)

    def test_session_probe_is_public_and_does_not_expose_credentials(self):
        response = self.client.get('/api/auth/session')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'authenticated': False, 'configured': True, 'username': None})
        self.assertNotIn('Admin@123456', response.text)
        self.sign_in()
        probe = self.client.get('/api/auth/session')
        self.assertEqual(probe.json(), {'authenticated': True, 'configured': True, 'username': 'Admin'})
        self.assertNotIn('Admin@123456', probe.text)

    def test_wrong_login_does_not_create_session(self):
        self.assertEqual(
            self.client.post('/api/auth/session', json={'username': 'Admin', 'password': 'wrong'}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post('/api/auth/session', json={'username': 'WrongUser', 'password': 'Admin@123456'}).status_code,
            401,
        )
        self.assertFalse(self.client.get('/api/auth/session').json()['authenticated'])

    def test_cookie_auth_ws_and_csrf(self):
        self.sign_in()
        self.assertEqual(self.client.get('/api/system/status').status_code, 200)
        self.assertEqual(self.client.post('/api/monitor/stop', headers={'Origin': 'https://evil.test'}).status_code, 403)
        with self.client.websocket_connect('/ws/status', headers={'Origin': 'http://127.0.0.1:8000'}) as ws:
            self.assertEqual(ws.receive_json()['state'], 'STOPPED')
        # Same-host and forwarded-host origins are accepted for dashboards behind public proxies.
        with self.client.websocket_connect('/ws/status', headers={'Origin': 'https://testserver'}) as ws:
            self.assertEqual(ws.receive_json()['state'], 'STOPPED')
        with self.client.websocket_connect(
            '/ws/status',
            headers={
                'Host': 'beastdream--shsms.modal.run',
                'Origin': 'https://beastdream--shsms.modal.run',
            },
        ) as ws:
            self.assertEqual(ws.receive_json()['state'], 'STOPPED')
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect('/ws/status',headers={'Origin':'https://evil.test'}) as ws: ws.receive_json()

    def test_cross_origin_render_bearer_auth_without_cookies(self):
        with patch.dict(os.environ, {'SHSMS_ALLOWED_ORIGINS': 'https://*.onrender.com'}):
            origin = 'https://shsms-frontend.onrender.com'
            res = self.client.post('/api/auth/session', json=ADMIN_CREDENTIALS, headers={'Origin': origin})
            self.assertEqual(res.status_code, 200)
            token = res.json()['token']
            # Simulate Brave blocking 3rd-party cookies completely by clearing cookies.
            self.client.cookies.clear()
            bearer = {'Authorization': 'Bearer ' + token, 'Origin': origin}
            self.assertEqual(self.client.get('/api/auth/session', headers=bearer).json()['authenticated'], True)
            self.assertEqual(self.client.get('/api/settings', headers=bearer).status_code, 200)
            self.assertEqual(self.client.post('/api/monitor/stop', headers=bearer).status_code, 200)
            # Query token works ONLY on media/export & WS, never on general API endpoints.
            self.assertEqual(self.client.get(f'/api/settings?token={token}').status_code, 401)
            self.assertEqual(self.client.get(f'/api/metrics/export?token={token}').status_code, 200)
            with self.client.websocket_connect(f'/ws/status?token={token}', headers={'Origin': origin}) as ws:
                self.assertEqual(ws.receive_json()['state'], 'STOPPED')
            # Foreign origin still blocked even with valid Bearer token.
            self.assertEqual(
                self.client.post('/api/monitor/stop', headers={'Authorization': 'Bearer ' + token, 'Origin': 'https://evil.test'}).status_code,
                403,
            )
            # Logout via Bearer revokes the token completely.
            self.assertEqual(self.client.delete('/api/auth/session', headers=bearer).status_code, 204)
            self.assertEqual(self.client.get('/api/settings', headers=bearer).status_code, 401)

    def test_mqtt_removed_from_api_and_legacy_settings_ignored(self):
        self.sign_in()
        status = self.client.get('/api/system/status').json()
        self.assertNotIn('devices', status)
        self.assertEqual(set(status['services'].keys()), {'supabase', 'telegram'})
        self.assertEqual(self.client.post('/api/services/mqtt/test').status_code, 422)
        legacy_path = Path(self.temp.name) / 'settings.json'
        legacy_data = Settings().model_dump()
        legacy_data['mqtt_enabled'] = False
        legacy_path.write_text(json.dumps(legacy_data), encoding='utf-8')
        with patch('backend.app.core.config.DATA', Path(self.temp.name)):
            loaded = load_settings()
        self.assertIsInstance(loaded, Settings)
        self.assertFalse(hasattr(loaded, 'mqtt_enabled'))

    def test_camera_validation_and_redaction(self):
        self.sign_in()
        self.assertEqual(self.client.post('/api/cameras', json={'name': 'bad', 'kind': 'webcam', 'source': -1}).status_code, 422)
        result = self.client.post('/api/cameras', json={'name': 'Gate', 'kind': 'stream', 'source': 'rtsp://user:password@127.0.0.1:554/live?key=secret'})
        self.assertEqual(result.status_code, 200)
        self.assertNotIn('password', result.text)
        self.assertNotIn('secret', result.text)
        self.assertEqual(len(self.client.get('/api/cameras').json()), 1)

    def test_no_fake_metrics_or_online(self):
        self.sign_in()
        result = self.client.get('/api/metrics').json()
        self.assertIsNone(result['camera_to_application_ms'])
        services = self.client.get('/api/system/status').json()['services']
        self.assertTrue(all(v['status'] in {'NOT_CONFIGURED', 'DISABLED'} for v in services.values()))

    def test_upload_rejects_unsafe_and_invalid_video(self):
        self.sign_in()
        self.assertEqual(self.client.post('/api/videos/upload', files={'file': ('test.exe', b'bad')}).status_code, 422)
        self.assertEqual(self.client.post('/api/videos/upload', files={'file': ('test.mp4', b'bad')}).status_code, 422)

    def test_upload_resolution_limit(self):
        import cv2,numpy as np
        video=Path(self.temp.name)/'wide.avi'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(320,240))
        for _ in range(3): writer.write(np.zeros((240,320,3),np.uint8))
        writer.release()
        self.sign_in()
        upload=lambda:self.client.post('/api/videos/upload',files={'file':('wide.avi',video.read_bytes())})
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
        self.sign_in()
        self.assertEqual(self.client.put('/api/settings', json={'target_fps': 0}).status_code, 422)
        self.assertEqual(self.client.put('/api/settings', json={'class_mapping': {0: 'person'}}).status_code, 422)
        self.assertEqual(self.client.put('/api/settings', json={'model': '../bad.onnx'}).status_code, 422)

    def test_upload_limit_checked_before_multipart_decode(self):
        self.sign_in()
        response = self.client.post('/api/videos/upload', headers={'Content-Length': str(2 * 1024 * 1024 * 1024)}, content=b'')
        self.assertEqual(response.status_code, 413)

    def test_empty_history_and_missing_event(self):
        self.sign_in()
        self.assertEqual(self.client.get('/api/violations').json()['total'], 0)
        self.assertEqual(self.client.get('/api/violations/missing').status_code, 404)

    def test_cuda_required_monitoring_rejects_cpu_only_runtime(self):
        self.sign_in()
        camera = self.client.post('/api/cameras', json={
            'name': 'GPU test', 'kind': 'webcam', 'source': 0,
        }).json()
        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']), \
                patch('onnxruntime.InferenceSession') as create_session:
            response = self.client.post('/api/monitor/start', json={'camera_id': camera['id']})
        self.assertEqual(response.status_code, 503)
        self.assertIn('CUDA is unavailable', response.json()['detail'])
        create_session.assert_not_called()
        self.assertEqual(self.client.get('/api/monitor/status').json()['state'], 'STOPPED')

    def test_pagination_endpoints_and_metrics_reset(self):
        self.sign_in()
        for i in range(4):
            self.client.post('/api/cameras', json={'name': f'Gate {i}', 'location': 'North', 'kind': 'webcam', 'source': i})
        full = self.client.get('/api/cameras').json()
        self.assertIsInstance(full, list)
        self.assertEqual(len(full), 4)
        paged = self.client.get('/api/cameras?page=2&limit=2').json()
        self.assertEqual((paged['total'], paged['page'], paged['total_pages'], len(paged['items']), paged['has_prev'], paged['has_next']), (4, 2, 2, 2, True, False))
        logs_res = self.client.get('/api/logs?page=1&limit=10').json()
        self.assertIn('items', logs_res)
        self.assertIn('total_pages', logs_res)
        bench_res = self.client.get('/api/benchmark/results?page=1&limit=5').json()
        self.assertEqual((bench_res['page'], bench_res['limit'], bench_res['total']), (1, 5, 0))
        viol_res = self.client.get('/api/violations?page=1&limit=10').json()
        self.assertEqual((viol_res['limit'], viol_res['total_pages']), (10, 1))
        metrics = self.client.get('/api/metrics').json()
        self.assertIn('summary', metrics)
        self.assertIn('breakdown', metrics['summary'])
        reset = self.client.post('/api/metrics/reset')
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.json()['statistics'], {})
        cam_id = full[0]['id']
        tid_reset = self.client.post(f'/api/cameras/{cam_id}/reset-track-id')
        self.assertEqual(tid_reset.status_code, 200)
        self.assertEqual(tid_reset.json()['next_track_id'], 1)
        self.assertEqual(self.client.post('/api/cameras/missing/reset-track-id').status_code, 404)


if __name__ == '__main__':
    unittest.main()
