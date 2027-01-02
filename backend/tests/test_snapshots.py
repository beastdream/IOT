import tempfile
import unittest
import uuid
from pathlib import Path
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import cv2
import numpy as np
from backend.app.core.config import Settings
from backend.app.schemas.types import Person
from backend.app.snapshots.manager import SnapshotManager,save_evidence,annotate,render_preview
from backend.app.schemas.types import Detection
from backend.app.database.store import Store
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.workers.runtime import Runtime

class Evidence(unittest.TestCase):
    def test_head_detection_visible_without_person_or_track(self):
        settings=Settings(show_boxes=False)
        image=np.zeros((120,160,3),np.uint8)
        detection=Detection(np.array([40,30,80,70]),.9,4)
        annotated=annotate(image,[],settings,[detection])
        self.assertTrue(np.any(annotated[30,40:81]))
        hidden=annotate(image,[],settings.model_copy(update={'show_head_boxes':False}),[detection])
        self.assertFalse(np.any(hidden))
    def test_preview_rescales_raw_head_bbox_without_changing_source(self):
        settings=Settings(preview_max_width=640)
        image=np.zeros((720,1280,3),np.uint8)
        detection=Detection(np.array([200,200,400,400]),.9,8)
        preview=render_preview(image,[],settings,[detection])
        self.assertEqual(preview.shape[:2],(360,640));self.assertTrue(np.any(preview[100,100:201]))
        self.assertFalse(np.any(image));np.testing.assert_array_equal(detection.box,[200,200,400,400])
    def test_best_frame_and_bounded_candidate_memory(self):
        manager=SnapshotManager(capacity=1,max_bytes=100000)
        p=Person(1,np.array([0,0,40,80]),.9,status='NONE',helmet_confidence=.9,association_confidence=.9)
        blurry=np.zeros((80,40,3),np.uint8)
        sharp=np.random.default_rng(0).integers(0,256,(80,40,3),dtype=np.uint8)
        manager.consider(p,blurry,0); initial=manager.candidates[1][1]
        manager.consider(p,sharp,.25); self.assertGreater(manager.candidates[1][1],initial)
        p.track_id=2; manager.consider(p,sharp,.2)
        self.assertEqual(len(manager.candidates),1); self.assertIn(2,manager.candidates)
    def test_external_keeps_full_resolution_annotated_image(self):
        image = np.random.default_rng(2).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        person = Person(1, np.array([30, 40, 300, 660]), .95, status='NONE', helmet_confidence=.9,
                        helmet_box=np.array([80, 65, 205, 170]))
        manager = SnapshotManager()
        manager.consider(person, image, 0)
        with tempfile.TemporaryDirectory() as directory, patch.object(cv2, 'GaussianBlur') as blur:
            root = Path(directory)
            files, _ = save_evidence(root, {'id': str(uuid.uuid4())}, manager.pop(1), Settings())
            blur.assert_not_called()
            self.assertEqual((root / files['annotated']).read_bytes(), (root / files['external']).read_bytes())
            self.assertEqual(cv2.imread(str(root / files['external'])).shape, image.shape)

    def test_evidence_versions_and_external_privacy(self):
        manager=SnapshotManager()
        image=np.random.default_rng(0).integers(0,256,(100,100,3),dtype=np.uint8)
        person=Person(1,np.array([5,5,80,95]),.9,status='WRONG',helmet_confidence=.9,association_confidence=.9)
        manager.consider(person,image,0)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            files,score=save_evidence(root,{'id':str(uuid.uuid4())},manager.pop(1),Settings(blur_external=True))
            self.assertEqual(set(files),{'original','annotated','person','external'})
            external=cv2.imread(str(root/files['external'])); annotated=cv2.imread(str(root/files['annotated']))
            self.assertFalse(np.array_equal(external[10:35,10:70],annotated[10:35,10:70]))
    def test_retention_preserves_pending_and_deletes_only_expired_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); store=Store(root/'db.sqlite3'); runtime=Runtime(store,PerformanceMonitor(),lambda:Settings())
            ids=[str(uuid.uuid4()),str(uuid.uuid4())]
            try:
                for index,event_id in enumerate(ids):
                    folder=root/'evidence'/event_id;folder.mkdir(parents=True)
                    (folder/'original.jpg').write_bytes(b'test-only')
                    event=dict(id=event_id,camera_id='camera',session_id='session',track_id=1,violation_type='NONE',mode='LIVE',
                        created_at=(datetime.now(timezone.utc)-timedelta(days=40)).isoformat(),reason='resolved',evidence={'original':f'evidence/{event_id}/original.jpg'})
                    store.persist(event,['telegram'] if index else [])
                with patch('backend.app.workers.runtime.DATA',root): runtime.apply_retention()
                self.assertIsNone(store.get_event(ids[0])); self.assertIsNotNone(store.get_event(ids[1]))
                self.assertFalse((root/'evidence'/ids[0]).exists()); self.assertTrue((root/'evidence'/ids[1]/'original.jpg').is_file())
            finally: runtime.close(); store.close()

if __name__=='__main__': unittest.main()
