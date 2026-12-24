import threading
import time
import unittest
import numpy as np
from unittest.mock import patch
from backend.app.scheduler.buffer import FrameBuffer,AdaptiveScheduler
from backend.app.schemas.types import Frame
from backend.app.capture.manager import CaptureManager
from backend.app.metrics.monitor import PerformanceMonitor

def frame(i): return Frame(np.zeros((8,8,3),np.uint8),i,i/30,time.perf_counter_ns())

class FakeCapture:
    def __init__(self,count=5,opened=True,fps=30): self.count=count; self.opened=opened; self.index=0; self.released=False; self.fps=fps
    def isOpened(self): return self.opened
    def read(self):
        if self.index>=self.count: return False,None
        self.index+=1
        return True,np.full((8,8,3),self.index,np.uint8)
    def get(self,prop):
        import cv2
        return {cv2.CAP_PROP_FPS:self.fps,cv2.CAP_PROP_POS_MSEC:(self.index-1)*1000/self.fps,cv2.CAP_PROP_FRAME_WIDTH:8,cv2.CAP_PROP_FRAME_HEIGHT:8}.get(prop,0)
    def release(self): self.released=True

class Scheduling(unittest.TestCase):
    def test_latest_overload_bounded(self):
        q=FrameBuffer(3)
        for i in range(100): q.put(frame(i))
        self.assertLessEqual(q.stats()['queue_backlog'],3)
        self.assertEqual(q.get().sequence,99); self.assertEqual(q.stats()['dropped_frames'],99)
    def test_lossless_backpressure(self):
        q=FrameBuffer(2,True)
        thread=threading.Thread(target=lambda:[q.put(frame(i)) for i in range(15)])
        thread.start(); time.sleep(.02); self.assertTrue(thread.is_alive())
        received=[]
        for _ in range(15): received.append(q.get(timeout=1).sequence)
        thread.join(1); self.assertFalse(thread.is_alive()); self.assertEqual(received,list(range(15)))
        self.assertEqual(q.dropped,0)
    def test_close_unblocks_producer(self):
        q=FrameBuffer(1,True); q.put(frame(0))
        thread=threading.Thread(target=lambda:q.put(frame(1))); thread.start(); q.close(); thread.join(1)
        self.assertFalse(thread.is_alive())
    def test_low_fps_consumer_no_drops(self):
        q=FrameBuffer(2)
        for i in range(10): q.put(frame(i)); self.assertEqual(q.get().sequence,i)
        self.assertEqual(q.dropped,0)
    def test_full_analysis_capture_no_drop(self):
        q=FrameBuffer(2,True); stop=threading.Event(); pause=threading.Event(); pause.set()
        fake=FakeCapture(10)
        worker=CaptureManager('fake.mp4',True,'analysis',1,q,PerformanceMonitor(),stop,pause)
        with patch('backend.app.capture.manager.open_capture',return_value=fake):
            t=threading.Thread(target=worker.run); t.start()
            sequence=[]
            while True:
                item=q.get(1)
                if item: sequence.append(item.sequence); time.sleep(.005)
                elif q.closed: break
            t.join(1)
        self.assertEqual(sequence,list(range(10))); self.assertTrue(fake.released); self.assertEqual(q.dropped,0)
    def test_playback_not_faster_than_source(self):
        q=FrameBuffer(20); stop=threading.Event(); pause=threading.Event(); pause.set()
        fake=FakeCapture(4,fps=20)
        worker=CaptureManager('fake.mp4',True,'playback',1,q,PerformanceMonitor(),stop,pause)
        with patch('backend.app.capture.manager.open_capture',return_value=fake):
            begin=time.monotonic(); worker.run(); elapsed=time.monotonic()-begin
        self.assertGreaterEqual(elapsed,.14); self.assertTrue(worker.eof)
    def test_disconnect_and_reconnect(self):
        q=FrameBuffer(2); stop=threading.Event(); pause=threading.Event(); pause.set()
        captures=[FakeCapture(0),FakeCapture(2)]
        worker=CaptureManager(0,False,'realtime',1,q,PerformanceMonitor(),stop,pause)
        def opened(*args):
            if captures: return captures.pop(0)
            stop.set(); return FakeCapture(0,False)
        with patch('backend.app.capture.manager.open_capture',side_effect=opened): worker.run()
        self.assertGreaterEqual(worker.reconnections,2); self.assertEqual(q.received,2)
    def test_adaptive_damped_and_bounded(self):
        scheduler=AdaptiveScheduler(30)
        self.assertLess(scheduler.observe(.1,3,95),10)
        self.assertIsNone(scheduler.observe(.1,3,95))

    def test_policy_sampling_separate_from_overload(self):
        q=FrameBuffer(20); stop=threading.Event(); pause=threading.Event(); pause.set()
        fake=FakeCapture(10,fps=30)
        worker=CaptureManager('fake.mp4',True,'realtime',1,q,PerformanceMonitor(),stop,pause,target_fps=10)
        with patch('backend.app.capture.manager.open_capture',return_value=fake): worker.run()
        self.assertEqual(q.received,10); self.assertEqual(q.skipped,6); self.assertEqual(q.dropped,0)

    def test_fractional_sampling_preserves_twenty_of_thirty_frames(self):
        q=FrameBuffer(40);stop=threading.Event();pause=threading.Event();pause.set()
        fake=FakeCapture(30,fps=30)
        worker=CaptureManager('fake.mp4',True,'realtime',1,q,PerformanceMonitor(),stop,pause,target_fps=20)
        with patch('backend.app.capture.manager.open_capture',return_value=fake): worker.run()
        self.assertEqual(q.received,30);self.assertEqual(q.skipped,10)
        self.assertEqual(len(q.items),20);self.assertEqual(q.dropped,0)

class FrameSize(unittest.TestCase):
    def frames(self,env):
        class Large(FakeCapture):
            def read(self):
                ok,_=super().read()
                return (True,np.zeros((1080,1920,3),np.uint8)) if ok else (False,None)
        q=FrameBuffer(5,True); stop=threading.Event(); pause=threading.Event(); pause.set()
        with patch.dict('os.environ',env),patch('backend.app.capture.manager.open_capture',return_value=Large(3)):
            import os
            if not env: os.environ.pop('SHSMS_MAX_FRAME_SIDE',None)
            CaptureManager('fake.mp4',True,'analysis',1,q,PerformanceMonitor(),stop,pause).run()
        return [item.image.shape for item in list(q.items)]
    def test_large_frames_are_downscaled_when_limited(self):
        self.assertEqual(self.frames({'SHSMS_MAX_FRAME_SIDE':'640'}),[(360,640,3)]*3)
    def test_full_resolution_by_default(self):
        self.assertEqual(self.frames({}),[(1080,1920,3)]*3)

if __name__=='__main__': unittest.main()
