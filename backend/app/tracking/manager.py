from types import SimpleNamespace
import numpy as np
from ..schemas.types import Person

class TrackingManager:
    def __init__(self, person_id, lost_seconds=2):
        from ultralytics.trackers.byte_tracker import BYTETracker
        self.person_id,self.lost_seconds=person_id,lost_seconds
        self.tracker=BYTETracker(SimpleNamespace(track_high_thresh=.5,track_low_thresh=.1,new_track_thresh=.6,
            track_buffer=40,match_thresh=.8,fuse_score=True))
        self.first_seen={}

    def update(self,detections,timestamp,fps,image_shape):
        from ultralytics.engine.results import Boxes
        rows=np.array([[*d.box,d.confidence,d.class_id] for d in detections if d.class_id==self.person_id],dtype=np.float32).reshape(-1,6)
        self.tracker.max_frames_lost=max(1,round(max(1,fps)*self.lost_seconds))
        tracks=self.tracker.update(Boxes(rows,image_shape))
        people=[]
        for row in tracks:
            tid=int(row[4])
            self.first_seen.setdefault(tid,timestamp)
            people.append(Person(tid,row[:4].copy(),float(row[5]),first_seen=self.first_seen[tid],last_seen=timestamp))
        valid={int(t.track_id) for t in self.tracker.tracked_stracks+self.tracker.lost_stracks}
        self.first_seen={k:v for k,v in self.first_seen.items() if k in valid}
        return people
