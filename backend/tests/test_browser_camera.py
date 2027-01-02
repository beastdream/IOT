import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.app.capture.browser import BrowserCapture,BrowserFeed
from backend.app.core.config import Settings
from backend.app.main import app,frame_interval_ms
from backend.app.metrics.monitor import PerformanceMonitor
from backend.tests.test_runtime import SyntheticBackend

ADMIN={'username':'Admin','password':'Admin@123456'}

def jpeg(width=160,height=120):
    return cv2.imencode('.jpg',np.full((height,width,3),90,np.uint8))[1].tobytes()

class Feed(unittest.TestCase):
    def test_capture_waits_for_first_frame_and_keeps_only_the_newest(self):
        feed=BrowserFeed(); feed.put(np.zeros((5,5,3),np.uint8))  # sent before this session: discarded
        capture=BrowserCapture(feed=feed,timeout=2)
        threading.Timer(.1,lambda:feed.put(np.zeros((720,405,3),np.uint8))).start()
        self.assertTrue(capture.isOpened())
        self.assertEqual((capture.get(cv2.CAP_PROP_FRAME_WIDTH),capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),(405,720))
        self.assertEqual(capture.read()[1].shape,(720,405,3))
        feed.put(np.ones((2,2,3),np.uint8)); feed.put(np.full((3,3,3),7,np.uint8))
        self.assertEqual(int(capture.read()[1][0,0,0]),7)

    def test_stop_is_not_held_up_by_a_silent_device(self):
        stop=threading.Event(); capture=BrowserCapture(stop=stop,feed=BrowserFeed(),timeout=30)
        threading.Timer(.2,stop.set).start(); began=time.monotonic()
        self.assertEqual(capture.read(),(False,None))
        self.assertLess(time.monotonic()-began,1.5)

class FrameInterval(unittest.TestCase):
    def test_devices_send_about_as_fast_as_the_server_processes(self):
        metrics=PerformanceMonitor(warmup_frames=3)
        self.assertEqual(frame_interval_ms(metrics),500)
        metrics.add_frame(pipeline_compute_ms=3000)  # still warm-up on a slow server
        self.assertEqual(frame_interval_ms(metrics),3300)
        for ms in (20,20,20,30,40): metrics.add_frame(pipeline_compute_ms=ms)
        self.assertEqual(frame_interval_ms(metrics),67)
        for _ in range(5): metrics.add_frame(pipeline_compute_ms=80)
        self.assertEqual(frame_interval_ms(metrics),88)
        for _ in range(5): metrics.add_frame(pipeline_compute_ms=60000)
        self.assertEqual(frame_interval_ms(metrics),5000)

class BrowserCameraAPI(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); root=Path(temp.name)
        self.settings=Settings(provider='CPUExecutionProvider',min_observations=3,confirmation_seconds=.2,temporal_window=5)
        env=patch.dict(os.environ,{}); env.start(); self.addCleanup(env.stop)
        os.environ.pop('SHSMS_ADMIN_USERNAME',None); os.environ.pop('SHSMS_ADMIN_PASSWORD',None)
        for patcher in (patch('backend.app.main.DATA',root),patch('backend.app.workers.runtime.DATA',root),
                        patch('backend.app.main.load_settings',return_value=self.settings),
                        patch('backend.app.workers.runtime.create_backend',SyntheticBackend)):
            patcher.start(); self.addCleanup(patcher.stop)
        self.client=TestClient(app); self.client.__enter__(); self.addCleanup(self.client.__exit__,None,None,None)
        token=self.client.post('/api/auth/session',json=ADMIN).json()['token']
        self.client.cookies.clear()  # like the dashboard on another site (Render -> Modal): the token travels in a header
        self.headers={'Authorization':'Bearer '+token}

    def post(self,body,session='',headers=None):
        return self.client.post('/api/browser-camera/frame',params={'session':session},
                                headers={**(self.headers if headers is None else headers),'Content-Type':'image/jpeg'},content=body)

    def test_frames_from_a_device_become_live_violations(self):
        self.assertEqual(self.post(jpeg(),headers={}).status_code,401)
        bad=self.client.post('/api/cameras',headers=self.headers,json={'name':'X','kind':'browser','source':'rtsp://cam'})
        self.assertEqual(bad.status_code,422)
        camera=self.client.post('/api/cameras',headers=self.headers,json={'name':'Điện thoại','kind':'browser','source':'browser'}).json()
        self.assertEqual(self.post(b'not a jpeg').status_code,422)
        self.assertEqual(self.post(jpeg()).json(),{'monitoring':False,'interval_ms':500})
        started=self.client.post('/api/monitor/start',headers=self.headers,json={'camera_id':camera['id'],'mode':'realtime'})
        self.assertEqual(started.status_code,200,started.text)
        session=started.json()['session_id']
        runtime=app.state.runtime
        # Internet timing for this source only; a looser user setting (5 s window) is kept.
        self.assertEqual((runtime.event_mode,runtime.settings.temporal_window,runtime.settings.max_observation_gap,runtime.settings.lost_seconds),('LIVE',5,2.5,5))
        self.assertEqual(self.settings.max_observation_gap,.75)
        self.assertFalse(self.post(jpeg(),'an-older-session').json()['monitoring'])
        deadline=time.monotonic()+15
        while time.monotonic()<deadline and not self.client.get('/api/violations?mode=LIVE',headers=self.headers).json()['total']:
            answer=self.post(jpeg(),session).json(); self.assertTrue(answer['monitoring']); time.sleep(.05)
        self.assertGreaterEqual(self.client.get('/api/violations?mode=LIVE',headers=self.headers).json()['total'],1)
        self.assertGreaterEqual(answer['interval_ms'],67)
        began=time.monotonic(); self.client.post('/api/monitor/stop',headers=self.headers)
        self.assertLess(time.monotonic()-began,5)
        self.assertFalse(self.post(jpeg(),session).json()['monitoring'])

    def test_uploaded_videos_keep_the_configured_timing(self):
        video=Path(tempfile.mkdtemp())/'clip.mp4'; self.addCleanup(lambda:video.unlink(missing_ok=True))
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(160,120))
        for _ in range(30): writer.write(np.full((120,160,3),90,np.uint8))
        writer.release()
        camera=self.client.post('/api/cameras',headers=self.headers,json={'name':'Clip','kind':'file','source':str(video)}).json()
        started=self.client.post('/api/monitor/start',headers=self.headers,json={'camera_id':camera['id'],'mode':'analysis'})
        self.assertEqual(started.status_code,200,started.text)
        self.assertEqual(app.state.runtime.settings.max_observation_gap,.75)
        self.client.post('/api/monitor/stop',headers=self.headers)

if __name__=='__main__': unittest.main()
