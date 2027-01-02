import unittest
import numpy as np
from backend.app.core.config import Settings
from backend.app.schemas.types import Detection,Person
from backend.app.association.matching import associate
from backend.app.temporal.voting import TemporalVoting
from backend.app.violations.fsm import ViolationMachine
from backend.app.inference.engine import parse_output, semantic_names, letterbox, resolve_class_mapping
from backend.app.tracking.manager import TrackingManager

class Decisions(unittest.TestCase):
    def setUp(self): self.settings=Settings(confirmation_seconds=.3,min_observations=3)
    def test_numeric_metadata_fails_closed(self):
        with self.assertRaises(ValueError): semantic_names({'names':repr({i:str(i) for i in range(9)})})
    def test_model_class_order_is_normalized(self):
        native = ['blue', 'correct', 'none', 'orange', 'person', 'red', 'white', 'wrong', 'yellow']
        names, ids = resolve_class_mapping({'names': repr(native)}, self.settings.class_mapping)
        self.assertEqual(names, self.settings.class_mapping)
        self.assertEqual([ids[i] for i in range(9)], [0, 5, 4, 7, 6, 3, 1, 8, 2])

        for metadata in (names, list(range(9))):
            _, ids = resolve_class_mapping({'names': repr(metadata)}, self.settings.class_mapping)
            self.assertEqual(ids, {i: i for i in range(9)})

        native[4] = 'none'
        with self.assertRaises(ValueError):
            resolve_class_mapping({'names': repr(native)}, self.settings.class_mapping)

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

    def test_reid_recovers_same_id_after_long_obstacle_occlusion(self):
        tracker = TrackingManager(6, lost_seconds=1.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.70)
        def make_frame(box_a=None, box_b=None):
            img = np.full((360, 480, 3), 40, dtype=np.uint8)
            if box_a is not None:
                x1, y1, x2, y2 = box_a
                h = y2 - y1
                img[y1:y1 + int(h * 0.25), x1:x2] = (30, 220, 230)   # yellow helmet
                img[y1 + int(h * 0.25):y1 + int(h * 0.65), x1:x2] = (230, 60, 20)  # bright blue shirt
                img[y1 + int(h * 0.65):y2, x1:x2] = (40, 40, 210)    # red pants
            if box_b is not None:
                x1, y1, x2, y2 = box_b
                h = y2 - y1
                img[y1:y1 + int(h * 0.25), x1:x2] = (240, 240, 240)  # white helmet
                img[y1 + int(h * 0.25):y1 + int(h * 0.65), x1:x2] = (30, 210, 40)  # green shirt
                img[y1 + int(h * 0.65):y2, x1:x2] = (180, 180, 30)   # cyan pants
            return img
        box_a = (40, 60, 120, 260)
        box_b = (320, 60, 400, 260)
        id_a = id_b = None
        # Observe both people cleanly for 10 frames (0.0s .. 0.45s).
        for step in range(10):
            t = step * 0.05
            frame = make_frame(box_a, box_b)
            dets = [Detection(np.array(box_a, float), 0.92, 6), Detection(np.array(box_b, float), 0.91, 6)]
            people = tracker.update(dets, t, 20, frame.shape[:2], image=frame)
            by_x = sorted(people, key=lambda p: p.box[0])
            id_a, id_b = by_x[0].track_id, by_x[1].track_id
        self.assertNotEqual(id_a, id_b)
        # Occlude Person A behind obstacle for 3.0s (> lost_seconds=1.0s so BYTETracker drops A completely).
        for step in range(10, 70):
            t = step * 0.05
            frame = make_frame(None, box_b)
            dets = [Detection(np.array(box_b, float), 0.91, 6)]
            people = tracker.update(dets, t, 20, frame.shape[:2], image=frame)
            self.assertEqual(len(people), 1)
            self.assertEqual(people[0].track_id, id_b)
        # Person A re-emerges shifted past obstacle at t=3.50s..3.55s (BYTETracker activates new tracks on 2nd consecutive frame).
        box_a_after = (100, 62, 180, 262)
        for step in range(2):
            frame = make_frame(box_a_after, box_b)
            dets = [Detection(np.array(box_a_after, float), 0.90, 6), Detection(np.array(box_b, float), 0.91, 6)]
            people = tracker.update(dets, 3.5 + step * 0.05, 20, frame.shape[:2], image=frame)
        by_x = sorted(people, key=lambda p: p.box[0])
        self.assertEqual(len(by_x), 2)
        self.assertEqual(by_x[0].track_id, id_a)
        self.assertEqual(by_x[1].track_id, id_b)
        self.assertGreaterEqual(tracker.stats()['reidentified_count'], 1)

    def test_scene_cut_never_reuses_old_ids_and_keeps_incrementing(self):
        tracker = TrackingManager(6, lost_seconds=2.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.72)
        # Scene 1: bright warm outdoor background with 2 people (#1 and #2).
        scene1 = np.full((360, 480, 3), (120, 170, 210), dtype=np.uint8)
        scene1[60:260, 60:140] = (220, 70, 20)   # blue shirt
        scene1[60:260, 260:340] = (90, 95, 100)  # grey shirt
        dets1 = [Detection(np.array([60, 60, 140, 260], float), 0.92, 6), Detection(np.array([260, 60, 340, 260], float), 0.91, 6)]
        p1 = tracker.update(dets1, 0.0, 20, scene1.shape[:2], image=scene1)
        p1 = tracker.update(dets1, 0.05, 20, scene1.shape[:2], image=scene1)
        ids_scene1 = {p.track_id for p in p1}
        self.assertEqual(ids_scene1, {1, 2})
        # Hard scene cut to Scene 2 (dark indoor/different color background) with 2 NEW people at the EXACT SAME coordinates!
        scene2 = np.full((360, 480, 3), (30, 35, 45), dtype=np.uint8)
        scene2[60:260, 60:140] = (170, 210, 40)   # teal sari
        scene2[60:260, 260:340] = (180, 50, 160)  # purple shirt
        p2 = tracker.update(dets1, 0.10, 20, scene2.shape[:2], image=scene2)
        ids_scene2 = {p.track_id for p in p2}
        # IDs must NEVER reset to 1 or reuse 1/2 — they must keep ascending to 3 and 4!
        self.assertEqual(ids_scene2, {3, 4})
        self.assertEqual(tracker.stats()['scene_cuts'], 1)
        self.assertEqual(tracker.stats()['total_unique_ids'], 4)

    def test_different_person_at_same_position_never_hijacks_old_id(self):
        tracker = TrackingManager(6, lost_seconds=2.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.72)
        bg = (110, 145, 165)  # Same brick background (no scene cut!)
        frame_a = np.full((360, 480, 3), bg, dtype=np.uint8)
        frame_a[60:260, 120:200] = (230, 60, 20)   # Person 1: blue shirt
        det = [Detection(np.array([120, 60, 200, 260], float), 0.92, 6)]
        for i in range(4):
            res_a = tracker.update(det, i * 0.05, 20, frame_a.shape[:2], image=frame_a)
        self.assertEqual(res_a[0].track_id, 1)
        # Next frame (same background, same box coordinates!) now contains a completely different person (green/pink clothing).
        frame_b = np.full((360, 480, 3), bg, dtype=np.uint8)
        frame_b[60:120, 120:200] = (40, 200, 40)
        frame_b[120:200, 120:200] = (190, 40, 220)
        frame_b[200:260, 120:200] = (30, 210, 180)
        res_b = tracker.update(det, 0.20, 20, frame_b.shape[:2], image=frame_b)
        self.assertEqual(len(res_b), 1)
        self.assertEqual(res_b[0].track_id, 2)
        self.assertNotIn(1, {p.track_id for p in res_b})

    def test_border_exit_retires_id_and_allocates_next_ascending_id(self):
        tracker = TrackingManager(6, lost_seconds=1.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.72)
        frame = np.full((360, 480, 3), 50, dtype=np.uint8)
        frame[60:260, 4:84] = (220, 60, 20)  # Person 1 right at left border (x1=4 <= 4% of 480)
        det = [Detection(np.array([4, 60, 84, 260], float), 0.92, 6)]
        for i in range(4):
            p = tracker.update(det, i * 0.05, 20, frame.shape[:2], image=frame)
        self.assertEqual(p[0].track_id, 1)
        # Person 1 walks out of left border and disappears past lost_seconds.
        empty_frame = np.full((360, 480, 3), 50, dtype=np.uint8)
        for i in range(4, 30):
            tracker.update([], i * 0.05, 20, empty_frame.shape[:2], image=empty_frame)
        # ID 1 is retired (NOT kept in gallery), so next person entering from left border gets ID 2!
        self.assertIn(1, tracker.retired_ids)
        self.assertEqual(tracker.stats()['gallery_size'], 0)
        for step in range(2):
            p_new = tracker.update(det, 1.6 + step * 0.05, 20, frame.shape[:2], image=frame)
        self.assertEqual(p_new[0].track_id, 2)

    def test_transient_miss_does_not_corrupt_gallery_or_retire_active_track(self):
        tracker = TrackingManager(6, lost_seconds=2.0, reid_enabled=True, reid_memory_seconds=2.0, reid_threshold=0.80)
        frame = np.full((360, 480, 3), 50, dtype=np.uint8)
        frame[60:260, 120:200] = (220, 70, 20)
        det = [Detection(np.array([120, 60, 200, 260], float), 0.92, 6)]
        for i in range(4):
            p = tracker.update(det, i * 0.05, 20, frame.shape[:2], image=frame)
        self.assertEqual(p[0].track_id, 1)
        # Miss 1 frame: track moves to suspended_profiles (NOT gallery, NOT retired).
        tracker.update([], 0.20, 20, frame.shape[:2], image=frame)
        self.assertIn(1, tracker.suspended_profiles)
        self.assertNotIn(1, tracker.gallery)
        self.assertNotIn(1, tracker.retired_ids)
        # Track returns next frame and continues past reid_memory_seconds (2.0s) -> must stay active and NEVER retired!
        for step in range(60):
            p = tracker.update(det, 0.25 + step * 0.05, 20, frame.shape[:2], image=frame)
            self.assertEqual(p[0].track_id, 1)
        self.assertIn(1, tracker.active_profiles)
        self.assertNotIn(1, tracker.gallery)
        self.assertNotIn(1, tracker.suspended_profiles)
        self.assertNotIn(1, tracker.retired_ids)

    def test_overlapping_birth_and_partial_leg_occlusion_do_not_split_id(self):
        tracker = TrackingManager(6, lost_seconds=2.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.80)
        frame = np.full((360, 480, 3), 50, dtype=np.uint8)
        frame[60:260, 120:200] = (220, 70, 20)   # Person 1
        frame[60:260, 160:240] = (40, 200, 50)   # Person 2 overlapping Person 1 (IoU > 0.25)
        dets_overlap = [
            Detection(np.array([120, 60, 200, 260], float), 0.92, 6),
            Detection(np.array([160, 60, 240, 260], float), 0.90, 6),
        ]
        p_init = tracker.update(dets_overlap, 0.0, 20, frame.shape[:2], image=frame)
        # Because both overlapped at birth, neither descriptor should be contaminated.
        for p in p_init:
            self.assertIsNone(tracker.active_profiles[p.track_id]['descriptor'])
        # Now Person 1 stands alone cleanly for 4 frames, then legs get cropped by obstacle (height shrinks 45%).
        frame_clean = np.full((360, 480, 3), 50, dtype=np.uint8)
        frame_clean[60:160, 120:200] = (220, 70, 20)
        frame_clean[160:260, 120:200] = (30, 30, 190)
        det_full = [Detection(np.array([120, 60, 200, 260], float), 0.92, 6)]
        for i in range(1, 5):
            res = tracker.update(det_full, i * 0.05, 20, frame_clean.shape[:2], image=frame_clean)
        sid = res[0].track_id
        # Legs occluded behind brick pile -> box shrinks to y=60..170 (height ratio 110/200 = 0.55 < 0.70).
        frame_crop = frame_clean.copy()
        frame_crop[170:260, 120:200] = (110, 145, 165)
        det_crop = [Detection(np.array([120, 60, 200, 170], float), 0.90, 6)]
        res_crop = tracker.update(det_crop, 0.25, 20, frame_crop.shape[:2], image=frame_crop)
        self.assertEqual(res_crop[0].track_id, sid)

    def test_lightness_channel_distinguishes_white_shirt_from_dark_grey_shirt(self):
        from backend.app.tracking.manager import _extract_descriptor, _descriptor_similarity
        frame = np.full((360, 480, 3), 120, dtype=np.uint8)
        # Both are achromatic (S=0, a=128, b=128) — only Lightness L separates white from dark grey!
        frame[60:260, 40:120] = (235, 235, 235)   # bright white shirt
        frame[60:260, 200:280] = (45, 45, 45)     # dark grey/charcoal shirt
        desc_white = _extract_descriptor(frame, np.array([40, 60, 120, 260], float))
        desc_grey = _extract_descriptor(frame, np.array([200, 60, 280, 260], float))
        self.assertLess(_descriptor_similarity(desc_white, desc_grey), 0.78)

    def test_crossing_anti_swap_restores_exchanged_ids(self):
        tracker = TrackingManager(6, lost_seconds=2.0, reid_enabled=True, reid_memory_seconds=10.0, reid_threshold=0.75)
        def draw(box_blue, box_green):
            img = np.full((360, 480, 3), 80, dtype=np.uint8)
            for box, color in ((box_blue, (230, 60, 20)), (box_green, (30, 210, 40))):
                x1, y1, x2, y2 = box
                img[y1:y2, x1:x2] = color
            return img
        # Establish clean prototypes for Person #1 (blue, left) and Person #2 (green, right).
        b1, b2 = (60, 60, 140, 260), (260, 60, 340, 260)
        for i in range(4):
            f = draw(b1, b2)
            p = tracker.update([Detection(np.array(b1, float), 0.92, 6), Detection(np.array(b2, float), 0.91, 6)], i * 0.05, 20, f.shape[:2], image=f)
        by_x = sorted(p, key=lambda x: x.box[0])
        sid_blue, sid_green = by_x[0].track_id, by_x[1].track_id
        # Record a crossing overlap between sid_blue and sid_green.
        tracker.recent_overlap_pairs[(min(sid_blue, sid_green), max(sid_blue, sid_green))] = 0.25
        # Simulate BYTETracker accidentally swapping raw_id mappings right as they separate cleanly!
        raw_for_blue = next(r for r, s in tracker.raw_to_stable.items() if s == sid_blue)
        raw_for_green = next(r for r, s in tracker.raw_to_stable.items() if s == sid_green)
        tracker.raw_to_stable[raw_for_blue] = sid_green
        tracker.raw_to_stable[raw_for_green] = sid_blue
        f_sep = draw(b1, b2)
        p_fixed = tracker.update([Detection(np.array(b1, float), 0.92, 6), Detection(np.array(b2, float), 0.91, 6)], 0.30, 20, f_sep.shape[:2], image=f_sep)
        by_x_fixed = sorted(p_fixed, key=lambda x: x.box[0])
        self.assertEqual(by_x_fixed[0].track_id, sid_blue)
        self.assertEqual(by_x_fixed[1].track_id, sid_green)
        self.assertGreaterEqual(tracker.stats()['swap_corrections'], 1)

    def test_fsm_prolonged_unknown_closes_active_event_without_inventing_duration(self):
        machine = ViolationMachine(Settings(confirmation_seconds=0.3, max_observation_gap=0.75))
        machine.update(1, 0.0, 'NONE')
        created = machine.update(1, 0.3, 'NONE')
        self.assertEqual(len(created), 1)
        # Brief UNKNOWN (0.2s <= 0.75s): keeps ACTIVE_VIOLATION for UI consistency, duration stays 0.3s.
        brief = machine.update(1, 0.5, 'UNKNOWN')
        self.assertEqual(brief, [])
        self.assertEqual(machine.tracks[1].state, 'ACTIVE_VIOLATION')
        self.assertAlmostEqual(machine.tracks[1].active_duration(0.5), 0.3, places=5)
        # Prolonged UNKNOWN (1.2 - 0.3 = 0.9s > 0.75s): closes at last_evidence_seen=0.3, no invented duration, stale fields cleared.
        closed = machine.update(1, 1.2, 'UNKNOWN')
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]['action'], 'ended')
        self.assertEqual(closed[0]['reason'], 'evidence_gap')
        self.assertAlmostEqual(closed[0]['ended'], 0.3, places=5)
        self.assertAlmostEqual(closed[0]['duration'], 0.3, places=5)
        self.assertEqual(machine.tracks[1].state, 'UNKNOWN')
        self.assertIsNone(machine.tracks[1].violation_type)
        self.assertIsNone(machine.tracks[1].confirmed)

    def test_fsm_retrograde_timestamp_suspend_all_and_progress(self):
        machine = ViolationMachine(Settings(confirmation_seconds=0.2, max_observation_gap=1.0), progress_interval=2.0)
        machine.update(1, 1.0, 'NONE')
        machine.update(1, 1.2, 'NONE')  # confirmed
        # Long active violation emits periodic progress update without reminders enabled.
        prog = machine.update(1, 2.0, 'NONE')
        self.assertEqual(prog, [])
        prog = machine.update(1, 2.8, 'NONE')
        self.assertEqual(prog, [])
        prog = machine.update(1, 3.3, 'NONE')  # 3.3 - 1.2 = 2.1 >= 2.0
        self.assertEqual(len(prog), 1)
        self.assertEqual(prog[0]['action'], 'progress')
        self.assertAlmostEqual(prog[0]['duration'], 2.3, places=5)
        # Retrograde timestamp closes active violation cleanly.
        retro = machine.update(1, 2.5, 'NONE')
        self.assertEqual(retro[0]['action'], 'ended')
        self.assertEqual(retro[0]['reason'], 'timestamp_reset')
        self.assertAlmostEqual(retro[0]['ended'], 3.3, places=5)
        # Frozen camera suspend_all closes active event and clears pending track.
        machine.update(2, 4.0, 'WRONG')
        machine.update(2, 4.3, 'WRONG')  # confirmed
        machine.update(3, 4.3, 'NONE')   # pending
        suspended = machine.suspend_all('camera_frozen')
        self.assertEqual(len(suspended), 1)
        self.assertEqual(suspended[0]['reason'], 'camera_frozen')
        self.assertEqual(machine.tracks[2].state, 'UNKNOWN')
        self.assertEqual(machine.tracks[3].state, 'UNKNOWN')
        self.assertIsNone(machine.tracks[3].started)

    def test_fsm_brief_occlusion_preserves_pending_when_enabled(self):
        machine = ViolationMachine(Settings(confirmation_seconds=0.3, max_observation_gap=0.75, brief_occlusion_frames=2))
        machine.update(1, 0.0, 'NONE')
        machine.update(1, 0.1, 'UNKNOWN')  # 1st brief unknown -> tolerated
        self.assertEqual(machine.tracks[1].state, 'PENDING_VIOLATION')
        created = machine.update(1, 0.35, 'NONE')  # resumes and confirms
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]['action'], 'created')

    def test_fsm_reentry_merge_prevents_duplicate_event_and_keeps_truthful_duration(self):
        machine = ViolationMachine(Settings(confirmation_seconds=1.0, max_observation_gap=0.75, lost_seconds=2.0, reentry_merge_seconds=10.0))
        machine.update(1, 0.0, 'NONE')
        machine.update(1, 0.5, 'NONE')
        created = machine.update(1, 1.0, 'NONE')
        self.assertEqual(len(created), 1)
        event_id = created[0]['id']
        machine.update(1, 1.5, 'NONE')
        machine.update(1, 2.0, 'NONE')  # total active duration = 2.0s before obstacle
        # Track lost behind obstacle (t=2.0..5.0); expire at t=4.5 closes event at 2.0s.
        lost = machine.expire(set(), 4.5)
        self.assertEqual(lost[0]['reason'], 'lost')
        self.assertAlmostEqual(lost[0]['duration'], 2.0, places=5)
        # Same track_id re-emerges still NONE at t=5.0..6.0 (within 10s merge window).
        self.assertEqual(machine.update(1, 5.0, 'NONE'), [])
        self.assertEqual(machine.update(1, 5.5, 'NONE'), [])
        reopened = machine.update(1, 6.0, 'NONE')
        self.assertEqual(len(reopened), 1)
        self.assertEqual(reopened[0]['action'], 'reopened')
        self.assertEqual(reopened[0]['id'], event_id)
        self.assertEqual(reopened[0]['reentry_count'], 1)
        self.assertAlmostEqual(reopened[0]['duration'], 3.0, places=5)  # 2.0s prior + 1.0s new (3s occlusion NOT invented!)
        self.assertEqual(machine.stats()['reentry_merges'], 1)
        # Continues to t=7.0 then puts helmet on -> total real duration = 2.0 + 2.0 = 4.0s.
        machine.update(1, 6.5, 'NONE')
        resolved = machine.update(1, 7.0, 'CORRECT')
        self.assertEqual(resolved[0]['action'], 'ended')
        self.assertEqual(resolved[0]['id'], event_id)
        self.assertEqual(resolved[0]['reason'], 'resolved')
        self.assertAlmostEqual(resolved[0]['duration'], 4.0, places=5)

    def test_fsm_reentry_does_not_merge_after_resolved_type_change_or_window_expiry(self):
        machine = ViolationMachine(Settings(confirmation_seconds=0.2, max_observation_gap=0.75, lost_seconds=1.0, reentry_merge_seconds=5.0))
        # 1) Resolved compliance followed by re-offence -> must create NEW event ID.
        machine.update(1, 0.0, 'NONE')
        ev1 = machine.update(1, 0.25, 'NONE')[0]
        machine.update(1, 0.5, 'CORRECT')  # resolved
        machine.update(1, 0.8, 'NONE')
        ev1_reoffend = machine.update(1, 1.05, 'NONE')[0]
        self.assertEqual(ev1_reoffend['action'], 'created')
        self.assertNotEqual(ev1_reoffend['id'], ev1['id'])
        # 2) Lost as NONE, re-emerges quickly as WRONG -> different violation type, must NOT merge.
        machine.update(2, 0.0, 'NONE')
        ev2 = machine.update(2, 0.25, 'NONE')[0]
        machine.expire({1}, 1.5)  # track 2 lost
        machine.update(2, 2.0, 'WRONG')
        ev2_wrong = machine.update(2, 2.25, 'WRONG')[0]
        self.assertEqual(ev2_wrong['action'], 'created')
        self.assertNotEqual(ev2_wrong['id'], ev2['id'])
        # 3) Lost as NONE, re-emerges AFTER reentry_merge_seconds (5.0s) -> must create NEW event ID.
        machine.update(3, 0.0, 'NONE')
        ev3 = machine.update(3, 0.25, 'NONE')[0]
        machine.expire({1, 2}, 1.5)  # track 3 lost at 0.25
        machine.update(3, 6.0, 'NONE')  # 6.0 - 0.25 = 5.75 > 5.0
        ev3_late = machine.update(3, 6.25, 'NONE')[0]
        self.assertEqual(ev3_late['action'], 'created')
        self.assertNotEqual(ev3_late['id'], ev3['id'])

    def test_person_dedupe_prevents_duplicate_tracks(self):
        tracker = TrackingManager(6, person_dedupe_iou=0.75)
        dets = [
            Detection(np.array([20, 10, 100, 210], float), 0.92, 6),
            Detection(np.array([22, 12, 101, 211], float), 0.80, 6),
        ]
        people = tracker.update(dets, 0.0, 20, (480, 640))
        self.assertEqual(len(people), 1)

    def test_head_top_padding_status_nms_and_none_color_consistency(self):
        # Helmet box extends slightly above person top edge (y1=100), center y=98 would fail without top_padding.
        p = Person(1, np.array([100, 100, 200, 300], float), 0.9)
        helmet_high = Detection(np.array([130, 82, 170, 114], float), 0.9, 5)  # center y=98, ios>0.35 with padding
        associate([p], [helmet_high], self.settings.class_mapping, 'head', top_padding=0.10)
        self.assertEqual(p.status, 'CORRECT')
        # Conflicting status boxes on same head + contradictory color when NONE is confident.
        p2 = Person(2, np.array([0, 0, 100, 200], float), 0.9)
        dets = [
            Detection(np.array([20, 10, 70, 50], float), 0.88, 4),  # none (winner)
            Detection(np.array([21, 11, 69, 49], float), 0.60, 5),  # correct (overlapping lower conf)
            Detection(np.array([20, 10, 70, 50], float), 0.70, 2),  # yellow color
        ]
        associate([p2], dets, self.settings.class_mapping, 'head', status_agnostic_nms=True)
        self.assertEqual(p2.status, 'NONE')
        self.assertIsNone(p2.color)

    def test_brief_occlusion_voting_is_opt_in(self):
        s_opt = Settings(confirmation_seconds=0.3, min_observations=3, brief_occlusion_frames=2)
        voting = TemporalVoting(s_opt)
        for i in range(3):
            voting.update(1, i * 0.1, 'NONE', 0.9)
        # 1st and 2nd brief UNKNOWN frames tolerated when brief_occlusion_frames=2.
        self.assertEqual(voting.update(1, 0.3, 'UNKNOWN', 0.0), 'NONE')
        self.assertEqual(voting.update(1, 0.4, 'UNKNOWN', 0.0), 'NONE')
        # 3rd consecutive UNKNOWN exceeds tolerance -> UNKNOWN.
        self.assertEqual(voting.update(1, 0.5, 'UNKNOWN', 0.0), 'UNKNOWN')

    def test_performance_monitor_sliding_fps_pause_warmup_and_bottleneck(self):
        from backend.app.metrics.monitor import PerformanceMonitor
        from unittest.mock import patch
        clock = [100.0]
        with patch('backend.app.metrics.monitor.time.perf_counter', side_effect=lambda: clock[0]):
            mon = PerformanceMonitor(warmup_frames=3, fps_window_seconds=2.0)
            mon.begin_session(source_fps=20.0)
            # Simulate 20 frames over 1.0s with alternating bursty intervals (0.01s and 0.09s -> true 20 FPS, not 55.5 FPS!).
            for i in range(21):
                mon.tick('processing_fps')
                mon.add_frame(
                    preprocessing_ms=10.0 if i < 3 else 1.0,
                    inference_ms=200.0 if i < 3 else 10.0,
                    postprocessing_ms=1.0,
                    tracking_ms=2.0,
                    association_ms=1.0,
                    temporal_ms=0.5,
                    pipeline_compute_ms=214.5 if i < 3 else 15.5,
                )
                clock[0] += 0.01 if i % 2 == 0 else 0.09
            snap = mon.snapshot()
            # True sliding-window FPS must be ~20 FPS, NOT distorted ~55 FPS from mean(1/dt)!
            self.assertAlmostEqual(snap['summary']['window_fps']['processing_fps'], 20.0, delta=1.5)
            # Warm-up 200ms spike must be excluded from steady-state max/p95.
            self.assertLess(snap['statistics']['inference_ms']['max'], 20.0)
            self.assertEqual(snap['summary']['warmup_excluded'], 3)
            self.assertEqual(snap['summary']['bottleneck']['stage'], 'inference_ms')
            self.assertAlmostEqual(sum(b['share_percent'] for b in snap['summary']['breakdown']), 100.0, places=2)
            # Pause for 10s must not crush session FPS.
            mon.mark_pause()
            clock[0] += 10.0
            mon.mark_resume()
            clock[0] += 0.05
            mon.tick('processing_fps')
            snap_after = mon.snapshot()
            self.assertGreater(snap_after['summary']['session_fps']['processing_fps'], 15.0)

if __name__=='__main__': unittest.main()
