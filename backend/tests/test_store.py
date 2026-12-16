import tempfile
import time
import unittest
from pathlib import Path
from backend.app.database.store import Store,utc

def event(): return dict(id='event-1',camera_id='camera-1',session_id='session-1',track_id=1,violation_type='NONE',mode='LIVE',created_at=utc(),duration=1)

class Persistence(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.path=Path(self.temp.name)/'test.sqlite3'; self.store=Store(self.path)
    def tearDown(self): self.store.close(); self.temp.cleanup()
    def test_transactional_duplicate_prevention(self):
        self.assertTrue(self.store.persist(event(),['supabase','telegram','mqtt']))
        self.assertFalse(self.store.persist(event(),['supabase','telegram']))
        self.assertEqual(self.store.list_events()['total'],1)
        self.assertEqual(len(self.store.get_event('event-1')['deliveries']),3)
    def test_restart_recovers_processing(self):
        self.store.persist(event(),['telegram']); self.store.claim('telegram'); self.store.close()
        self.store=Store(self.path)
        claimed=self.store.claim('telegram'); self.assertIsNotNone(claimed); self.assertEqual(claimed[1],2)
    def test_independent_destinations_and_backoff(self):
        self.store.persist(event(),['supabase','telegram','mqtt'])
        payload,attempt=self.store.claim('telegram')
        self.store.delivered(payload['id'],'telegram',False,attempt,'offline')
        self.assertIsNone(self.store.claim('telegram'))
        self.assertIsNotNone(self.store.claim('supabase'))
        self.assertIsNotNone(self.store.claim('mqtt'))
    def test_dead_letter_manual_retry(self):
        self.store.persist(event(),['telegram'])
        self.store.claim('telegram'); self.store.delivered('event-1','telegram',False,8,'offline')
        self.assertEqual(self.store.get_event('event-1')['deliveries'][0]['state'],'DEAD_LETTER')
        self.assertEqual(self.store.retry('event-1'),1)
        self.assertIsNotNone(self.store.claim('telegram'))
    def test_acknowledge_and_event_update(self):
        self.store.persist(event(),[]); self.store.update_event('event-1',{'duration':3,'reason':'resolved'})
        self.store.acknowledge('event-1',True)
        result=self.store.get_event('event-1')
        self.assertEqual(result['duration'],3); self.assertTrue(result['false_alarm'])
    def test_mode_filter_does_not_mix_simulation(self):
        self.store.persist(event(),[]); other=dict(event(),id='event-2',mode='SIMULATION'); self.store.persist(other,[])
        self.assertEqual(self.store.list_events(mode='LIVE')['total'],1)

    def test_cloud_update_during_delivery_is_not_lost(self):
        self.store.persist(event(),['supabase'])
        payload,attempt=self.store.claim('supabase')
        self.store.update_event('event-1',{'duration':10})
        self.store.delivered('event-1','supabase',True,attempt,revision=payload['revision'])
        self.assertEqual(self.store.get_event('event-1')['deliveries'][0]['state'],'PENDING')
        payload,attempt=self.store.claim('supabase')
        self.assertEqual(payload['duration'],10)
        self.store.delivered('event-1','supabase',True,attempt,revision=payload['revision'])
        self.assertEqual(self.store.get_event('event-1')['deliveries'][0]['state'],'SUCCESS')

    def test_restart_closes_old_track_at_durable_evidence(self):
        self.store.persist(dict(event(),source_timestamp=12,confirmed=12,duration=1),[])
        self.store.close();self.store=Store(self.path)
        recovered=self.store.get_event('event-1')
        self.assertEqual(recovered['reason'],'application_restarted');self.assertEqual(recovered['ended'],12)
        self.assertEqual(recovered['duration'],1)

    def test_pagination_across_events_logs_benchmarks_and_cameras(self):
        for i in range(12):
            self.store.persist(dict(event(),id=f'ev-{i:02d}',created_at=f'2026-12-16T00:00:{i:02d}+00:00'),[])
            self.store.log('INFO' if i%2==0 else 'WARNING',f'log-entry-{i}')
            self.store.benchmark({'id':f'bench-{i:02d}','model':'best_o2m.onnx'})
            self.store.save_camera({'id':f'cam-{i:02d}','name':f'Cam {i:02d}','location':'Gate' if i<5 else 'Yard','kind':'webcam','source':i})
        ev_p1=self.store.list_events(page=1,limit=5)
        self.assertEqual((ev_p1['total'],ev_p1['total_pages'],len(ev_p1['items']),ev_p1['has_prev'],ev_p1['has_next']),(12,3,5,False,True))
        ev_clamped=self.store.list_events(page=99,limit=5)
        self.assertEqual((ev_clamped['page'],len(ev_clamped['items']),ev_clamped['has_next']),(3,2,False))
        logs_warn=self.store.list_logs(level='WARNING',search='entry-1',page=1,limit=5)
        self.assertEqual(logs_warn['total'],2)
        self.assertTrue(all(r['level']=='WARNING' for r in logs_warn['items']))
        b_p2=self.store.list_benchmarks(page=2,limit=5)
        self.assertEqual((b_p2['total'],b_p2['total_pages'],len(b_p2['items']),b_p2['has_prev'],b_p2['has_next']),(12,3,5,True,True))
        c_gate=self.store.list_cameras(page=1,limit=3,search='gate')
        self.assertEqual((c_gate['total'],c_gate['total_pages'],len(c_gate['items'])),(5,2,3))

if __name__=='__main__': unittest.main()
