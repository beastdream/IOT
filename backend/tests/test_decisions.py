import unittest
import numpy as np
from backend.app.core.config import Settings
from backend.app.schemas.types import Detection,Person
from backend.app.association.matching import associate
from backend.app.temporal.voting import TemporalVoting
from backend.app.violations.fsm import ViolationMachine
from backend.app.inference.engine import parse_output,semantic_names,letterbox
from backend.app.tracking.manager import TrackingManager

class Decisions(unittest.TestCase):
    def setUp(self): self.settings=Settings(confirmation_seconds=.3,min_observations=3)
    def test_numeric_metadata_fails_closed(self):
        with self.assertRaises(ValueError): semantic_names({'names':repr({i:str(i) for i in range(9)})})
    def test_mapping_is_user_confirmed(self):
        self.assertEqual(self.settings.class_mapping[6],'person')
        self.assertEqual(self.settings.scope_verification['correct'],'unverified')
    def test_letterbox_non_square(self):
        image=np.zeros((200,400,3),np.uint8)
        boxed,ratio,pad=letterbox(image,640,640)
        self.assertEqual(boxed.shape,(640,640,3)); self.assertEqual(ratio,1.6); self.assertEqual(pad,(0,160))
    def test_o2m_class_aware_nms(self):
        output=np.zeros((1,13,3),np.float32)
        output[0,:4,:]=np.array([[50,50,50],[50,50,50],[20,20,20],[20,20,20]])
        output[0,4+4,0]=.9; output[0,4+4,1]=.8; output[0,4+8,2]=.85
        result=parse_output(output,9,False,.1,.5)
        self.assertEqual(len(result),2)
        self.assertEqual(set(result[:,5]),{4,8})
    def test_o2o_no_nms(self):
        rows=np.array([[[1,2,20,30,.9,4],[1,2,20,30,.8,4]]])
        self.assertEqual(len(parse_output(rows,9,True,.1,.5)),2)
    def test_bad_shapes_rejected(self):
        with self.assertRaises(ValueError): parse_output(np.zeros((1,9,20)),9,False,.1,.5)
    def test_head_association_unique_and_color(self):
        people=[Person(1,np.array([0,0,100,200]),.9),Person(2,np.array([60,0,160,200]),.9)]
        detections=[Detection(np.array([10,10,45,45]),.9,4),Detection(np.array([110,10,150,45]),.9,8),Detection(np.array([110,10,150,40]),.9,0)]
        associate(people,detections,self.settings.class_mapping,'head',self.settings.class_scopes)
        self.assertEqual([p.status for p in people],['NONE','WRONG']); self.assertEqual(people[1].color,'blue')
        np.testing.assert_array_equal(people[0].helmet_box,np.array([10,10,45,45]))
    def test_single_status_cannot_serve_two_people(self):
        people=[Person(1,np.array([0,0,100,200]),.9),Person(2,np.array([20,0,120,200]),.9)]
        associate(people,[Detection(np.array([30,10,60,40]),.9,4)],self.settings.class_mapping,'head')
        self.assertEqual(sum(p.status=='NONE' for p in people),1)
    def test_no_helmet_is_unknown(self):
        people=[Person(1,np.array([0,0,100,200]),.9)]
        associate(people,[],self.settings.class_mapping,'head')
        self.assertEqual(people[0].status,'UNKNOWN')
    def test_bent_head_not_limited_to_quarter(self):
        people=[Person(1,np.array([0,0,100,200]),.9)]
        associate(people,[Detection(np.array([20,65,70,100]),.9,8)],self.settings.class_mapping,'head',head_fraction=.6)
        self.assertEqual(people[0].status,'WRONG')
    def test_voting_time_window_and_unknown(self):
        voting=TemporalVoting(self.settings)
        self.assertEqual(voting.update(1,0,'NONE',.9),'UNKNOWN')
        voting.update(1,.1,'NONE',.9)
        self.assertEqual(voting.update(1,.2,'NONE',.9),'NONE')
        self.assertEqual(voting.update(1,.3,'UNKNOWN',0),'UNKNOWN')
        self.assertEqual(voting.update(1,2,'NONE',.9),'UNKNOWN')
    def test_low_confidence_thresholds(self):
        voting=TemporalVoting(self.settings)
        for i in range(5): self.assertEqual(voting.update(1,i*.1,'CORRECT',.3),'UNKNOWN')
    def test_fsm_one_event_and_reoffence(self):
        machine=ViolationMachine(self.settings)
        changes=[]
        for t in np.arange(0,1.1,.1): changes+=machine.update(1,float(t),'NONE')
        self.assertEqual(len(changes),1)
        self.assertEqual(changes[0]['violation_type'],'NONE')
        end=machine.update(1,1.2,'CORRECT'); self.assertEqual(end[0]['action'],'ended')
        machine.update(1,1.3,'WRONG'); new=machine.update(1,1.7,'WRONG')
        self.assertEqual(new[0]['violation_type'],'WRONG'); self.assertNotEqual(new[0]['id'],changes[0]['id'])
    def test_gap_cannot_confirm_violation(self):
        machine=ViolationMachine(self.settings)
        machine.update(1,0,'NONE'); self.assertEqual(machine.update(1,5,'NONE'),[])
        self.assertEqual(machine.tracks[1].state,'PENDING_VIOLATION')
    def test_unknown_breaks_pending(self):
        machine=ViolationMachine(self.settings)
        machine.update(1,0,'NONE'); machine.update(1,.1,'UNKNOWN')
        self.assertEqual(machine.update(1,.5,'NONE'),[])
    def test_lost_ends_at_last_seen(self):
        machine=ViolationMachine(self.settings)
        machine.update(1,0,'NONE'); machine.update(1,.4,'NONE')
        end=machine.expire(set(),5)
        self.assertEqual(end[0]['ended'],.4); self.assertFalse(machine.tracks)
    def test_bytetrack_person_only_and_reset(self):
        detections=[Detection(np.array([10,10,100,200]),.9,6),Detection(np.array([10,10,30,30]),.9,4)]
        tracker=TrackingManager(6)
        first=tracker.update(detections,0,20,(480,640)); second=tracker.update(detections,.05,20,(480,640))
        self.assertEqual(len(first),1); self.assertEqual(first[0].track_id,second[0].track_id)
        empty=tracker.update([], .1,20,(480,640)); self.assertEqual(empty,[])
        restored=tracker.update(detections,.15,20,(480,640)); self.assertEqual(first[0].track_id,restored[0].track_id)
        self.assertEqual(TrackingManager(6).update(detections,0,20,(480,640))[0].track_id,1)

if __name__=='__main__': unittest.main()
