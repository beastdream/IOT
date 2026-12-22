import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from backend.app.core.config import Settings
from backend.app.database.store import Store
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.workers.runtime import Runtime
from backend.app.schemas.types import Detection
from backend.app.services.delivery import DeliveryWorkers

class SyntheticBackend:
    names=Settings().class_mapping
    info={'backend':'synthetic TEST ONLY','active_providers':['test']}
    instances=0
    closed=0
    def __init__(self,*args,**kwargs): SyntheticBackend.instances+=1
    def predict(self,image):
        # Scenario has one person and explicit no-helmet head evidence.
        return [Detection(np.array([20,10,100,110]),.95,6),Detection(np.array([40,15,70,40]),.95,4)],{'inference_ms':1.0}
    def close(self): SyntheticBackend.closed+=1

def make_video(path,frames=60,fps=30):
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),fps,(160,120))
    if not writer.isOpened(): raise RuntimeError('MJPG encoder unavailable')
    for i in range(frames): writer.write(np.full((120,160,3),50+i%150,np.uint8))
    writer.release()

class Integration(unittest.TestCase):
    def test_model_selection_closes_previous_engine_before_loading_next(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'scenario.avi';make_video(path,6)
            store=Store(root/'db.sqlite3');settings=Settings(model='best_o2m.onnx')
            runtime=Runtime(store,PerformanceMonitor(),lambda:settings)
            loaded=[];closed=[]
            class SelectedBackend(SyntheticBackend):
                def __init__(self,config):
                    if loaded: self.assert_previous_closed()
                    self.name=config.model;loaded.append(self.name)
                def assert_previous_closed(self):
                    if closed!=loaded: raise AssertionError('Previous model is still loaded')
                def close(self): closed.append(self.name)
            with patch('backend.app.workers.runtime.create_backend',SelectedBackend),patch('backend.app.workers.runtime.DATA',root):
                try:
                    camera=dict(id='camera',name='Test',kind='file',source=str(path))
                    runtime.start(camera,'analysis')
                    runtime.stop()
                    settings.model='best_o2o.onnx'
                    status=runtime.start(camera,'analysis')
                    self.assertEqual(status['backend']['model'],'best_o2o.onnx')
                    runtime.stop()
                    self.assertEqual(loaded,['best_o2m.onnx','best_o2o.onnx']);self.assertEqual(closed,loaded)
                finally: runtime.close();store.close()

    def test_playback_preserves_all_frames_despite_lower_target_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'scenario.avi';make_video(path,18,30)
            store=Store(root/'db.sqlite3');metrics=PerformanceMonitor()
            settings=Settings(target_fps=5)
            runtime=Runtime(store,metrics,lambda:settings)
            with patch('backend.app.workers.runtime.create_backend',SyntheticBackend),patch('backend.app.workers.runtime.DATA',root):
                try:
                    runtime.start(dict(id='camera',name='Test',kind='file',source=str(path)),'playback')
                    deadline=time.monotonic()+10
                    while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.02)
                    runtime.events.join()
                    self.assertEqual(runtime.state,'COMPLETED',runtime.error)
                    self.assertTrue(runtime.buffer.lossless)
                    self.assertEqual(runtime.buffer.processed,18)
                    self.assertEqual(runtime.buffer.dropped,0);self.assertEqual(runtime.buffer.skipped,0)
                    self.assertGreater(metrics.snapshot()['statistics']['processing_fps']['average'],10)
                finally: runtime.close();store.close()

    def test_video_to_evidence_event_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'scenario.avi'; make_video(path)
            store=Store(root/'db.sqlite3'); metrics=PerformanceMonitor()
            settings=Settings(min_observations=3,confirmation_seconds=.2,max_observation_gap=2,supabase_enabled=True,telegram_enabled=True,mqtt_enabled=True)
            runtime=Runtime(store,metrics,lambda:settings)
            camera=dict(id='camera-1',name='Synthetic test',location='TEST',kind='file',source=str(path))
            with patch('backend.app.workers.runtime.create_backend',SyntheticBackend),patch('backend.app.workers.runtime.DATA',root):
                try:
                    first=runtime.start(camera,'analysis')['session_id']
                    deadline=time.monotonic()+15
                    while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.02)
                    runtime.events.join()
                    self.assertEqual(runtime.state,'COMPLETED',runtime.error)
                    result=store.list_events(mode='SIMULATION')
                    self.assertEqual(result['total'],1)
                    event=result['items'][0]
                    self.assertEqual(event['violation_type'],'NONE'); self.assertEqual(event['deliveries'],[])
                    self.assertTrue((root/event['evidence']['annotated']).is_file())
                    self.assertEqual(runtime.buffer.dropped,0); self.assertEqual(runtime.buffer.processed,60)
                    self.assertEqual(event['reason'],'session_ended')
                    runtime.stop()
                    second=runtime.start(camera,'analysis')['session_id']; self.assertNotEqual(first,second)
                    runtime.stop()
                finally: runtime.close(); store.close()
            self.assertFalse(any(t.is_alive() for t in runtime.threads+runtime.worker_threads))

    def test_offline_destinations_do_not_block_other_workers(self):
        from backend.tests.test_store import event
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); store=Store(root/'db.sqlite3'); settings=Settings(supabase_enabled=True,telegram_enabled=True,mqtt_enabled=True)
            workers=DeliveryWorkers(store,root,PerformanceMonitor(),lambda:settings)
            class Offline:
                def configured(self): return True
                def send(self,event): raise TimeoutError('offline')
                def close(self): pass
            workers.services={name:Offline() for name in workers.services}
            store.persist(event(),['supabase','telegram','mqtt'])
            try:
                workers.start(); deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    states=store.get_event('event-1')['deliveries']
                    if all(d['state']=='RETRYING' for d in states): break
                    time.sleep(.02)
                self.assertTrue(all(d['state']=='RETRYING' for d in states))
            finally: workers.close(); store.close()

    def test_persistent_track_ids_across_sessions_and_roi_skips_outside_people(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'scenario.avi'; make_video(path,12,30)
            store=Store(root/'db.sqlite3'); metrics=PerformanceMonitor()
            # ROI covers only left half x in [0, 0.5]; outside person at x=[110..150] must NOT consume a Track ID!
            settings=Settings(roi=(0.0,0.0,0.5,1.0),persist_track_ids=True,min_observations=3,confirmation_seconds=.1)
            class TwoZoneBackend(SyntheticBackend):
                def predict(self,image):
                    return [
                        Detection(np.array([110,10,150,110],float),.95,6),  # outside ROI
                        Detection(np.array([10,10,60,110],float),.95,6),    # inside ROI
                        Detection(np.array([20,15,50,40],float),.95,4),     # none head inside ROI
                    ],{'inference_ms':1.0}
            runtime=Runtime(store,metrics,lambda:settings)
            camera=dict(id='camera-roi',name='ROI cam',location='TEST',kind='file',source=str(path))
            with patch('backend.app.workers.runtime.create_backend',TwoZoneBackend),patch('backend.app.workers.runtime.DATA',root):
                try:
                    runtime.start(camera,'analysis')
                    deadline=time.monotonic()+10
                    while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.02)
                    runtime.events.join()
                    ev1=store.list_events(mode='SIMULATION')['items'][0]
                    # Only 1 person inside ROI -> must receive Track ID #1 (outside person never got #1).
                    self.assertEqual(ev1['track_id'],1)
                    self.assertEqual(store.get_next_track_id('camera-roi'),2)
                    # Second session on the same camera must continue from #2, NEVER resetting back to #1!
                    runtime.start(camera,'analysis')
                    deadline=time.monotonic()+10
                    while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.02)
                    runtime.events.join()
                    events=store.list_events(mode='SIMULATION')['items']
                    track_ids=sorted(e['track_id'] for e in events)
                    self.assertEqual(track_ids,[1,2])
                finally: runtime.close(); store.close()

    def test_reentry_merge_prevents_duplicate_telegram_notification(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'occlusion.avi'
            # Create a 60-frame video with distinct person clothing painted in the person box so Re-ID restores track #1.
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(240,180))
            for i in range(60):
                frame=np.full((180,240,3),60,np.uint8)
                if i<18 or i>=34:
                    frame[20:60,70:140]=(40,40,210)
                    frame[60:115,70:140]=(220,70,20)
                    frame[115:160,70:140]=(30,180,60)
                writer.write(frame)
            writer.release()
            store=Store(root/'db.sqlite3'); metrics=PerformanceMonitor()
            settings=Settings(
                min_observations=3,
                confirmation_seconds=.15,
                max_observation_gap=.3,
                lost_seconds=.35,
                reentry_merge_seconds=10.0,
                reid_enabled=True,
                reid_memory_seconds=10.0,
                reid_threshold=.70,
                telegram_enabled=True,
                external_simulation=True,
            )
            class OccludedBackend(SyntheticBackend):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs); self.idx=0
                def predict(self,image):
                    i=self.idx; self.idx+=1
                    if 18<=i<34:
                        return [],{'inference_ms':1.0}
                    return [Detection(np.array([70,20,140,160],float),.95,6),Detection(np.array([90,25,120,55],float),.95,4)],{'inference_ms':1.0}
            runtime=Runtime(store,metrics,lambda:settings)
            camera=dict(id='camera-reentry',name='Reentry cam',location='TEST',kind='file',source=str(path))
            with patch('backend.app.workers.runtime.create_backend',OccludedBackend),patch('backend.app.workers.runtime.DATA',root):
                try:
                    runtime.start(camera,'analysis')
                    deadline=time.monotonic()+15
                    while runtime.state=='RUNNING' and time.monotonic()<deadline: time.sleep(.02)
                    runtime.events.join()
                    self.assertEqual(runtime.state,'COMPLETED',runtime.error)
                    events=store.list_events(mode='SIMULATION')
                    # Merged into 1 single violation event -> only 1 Telegram outbox entry (no spam!).
                    self.assertEqual(events['total'],1)
                    ev=events['items'][0]
                    self.assertGreaterEqual(ev.get('reentry_count',0),1)
                    tg_deliveries=[d for d in ev['deliveries'] if d['destination']=='telegram']
                    self.assertEqual(len(tg_deliveries),1)
                finally: runtime.close(); store.close()


class OnnxSessionOptions(unittest.TestCase):
    def test_threads_and_memory_arena_follow_environment(self):
        import os
        from backend.app.inference.engine import OnnxBackend
        keys={'SHSMS_INFERENCE_THREADS','SHSMS_CPU_MEM_ARENA'}
        for env,expected in (({},(4,True)),({'SHSMS_INFERENCE_THREADS':'1','SHSMS_CPU_MEM_ARENA':'0'},(1,False))):
            with self.subTest(env=env),patch.dict(os.environ,env):
                for key in keys-env.keys(): os.environ.pop(key,None)
                backend=OnnxBackend(Settings(provider='CPUExecutionProvider'))
                options=backend.session.get_session_options()
                self.assertEqual((options.intra_op_num_threads,options.enable_cpu_mem_arena),expected)
                backend.close()

if __name__=='__main__': unittest.main()
