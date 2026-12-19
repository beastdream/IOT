import tempfile
import threading
import unittest
from pathlib import Path
from backend.tests.test_runtime import SyntheticBackend,make_video
from backend.app.core.config import Settings
from backend.app.workers.benchmark_pipeline import measure_pipeline

class Benchmark(unittest.TestCase):
    def test_fifo_pipeline_full_frame_event_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.avi'; make_video(path,30)
            result=measure_pipeline(SyntheticBackend(),str(path),Settings(min_observations=3,confirmation_seconds=.1),
                dict(scheduler='fifo',tracking=True,temporal=True,adaptive=False),2,30,threading.Event())
        self.assertEqual(result['measured_frames'],30)
        self.assertEqual(result['event_count'],1); self.assertEqual(result['frame_drop_rate'],0)
        self.assertIn('tracking_ms',result['statistics']); self.assertIn('application_e2e_ms',result['statistics'])
    def test_latest_sampling_and_tracking_ablation(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.avi'; make_video(path,12)
            result=measure_pipeline(SyntheticBackend(),str(path),Settings(target_fps=10),
                dict(scheduler='latest',tracking=False,temporal=False,adaptive=True),1,12,threading.Event())
        self.assertGreater(result['queue']['skipped_frames'],0)
        self.assertLess(result['measured_frames'],12); self.assertIsNone(result['event_count'])

if __name__=='__main__': unittest.main()
