import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.services.delivery import SupabaseService, TelegramService, DeliveryError
from backend.app.violations.fsm import ViolationMachine
from backend.app.core.config import Settings


class Services(unittest.TestCase):
    def test_supabase_uses_same_object_for_upload_metadata_and_retention(self):
        from backend.tests.test_store import event
        local = 'evidence/event-1/external.jpg'
        previous = 'evidence/2027-01-01_00-01-02_event-1/external.jpg'
        dated = 'evidence/2027/01/01/event-1/external.jpg'
        timed = 'evidence/2027/01/01/00-01-02/event-1/external.jpg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / local).parent.mkdir(parents=True)
            (root / local).write_bytes(b'jpeg')
            service = SupabaseService(root, PerformanceMonitor())
            record = dict(event(), evidence={'external': local})
            for expected in [local, previous, dated, timed]:
                metadata = record if expected == local else dict(record, supabase_storage_path=expected)
                with self.subTest(path=expected), patch.dict('os.environ', {
                    'SUPABASE_URL': 'https://example.invalid',
                    'SUPABASE_SERVICE_KEY': 'test',
                    'SUPABASE_BUCKET': 'helmet-evidence',
                }), patch('httpx.Client') as client:
                    http = client.return_value.__enter__.return_value
                    service.send(metadata)
                    upload, *_, evidence = http.post.call_args_list
                    self.assertTrue(upload.args[0].endswith('/helmet-evidence/' + expected))
                    self.assertEqual(upload.kwargs['content'], b'jpeg')
                    self.assertEqual(evidence.kwargs['json']['storage_path'], expected)
                    service.purge(metadata)
                    self.assertEqual(http.request.call_args.kwargs['json']['prefixes'], [expected])

    def test_telegram_error_does_not_leak_token(self):
        service = TelegramService(Path('.'), PerformanceMonitor())
        with patch.dict('os.environ', {'TELEGRAM_BOT_TOKEN': 'secret-token'}), patch(
            'httpx.Client.post', side_effect=RuntimeError('https://api.telegram.org/botsecret-token/')
        ):
            with self.assertRaises(DeliveryError) as caught:
                service.request('getMe', {})
        self.assertNotIn('secret-token', str(caught.exception))

    def test_optional_reminders_keep_event_uuid(self):
        machine = ViolationMachine(Settings(confirmation_seconds=.1, cooldown_seconds=1, reminders_enabled=True, max_observation_gap=5))
        machine.update(1, 0, 'NONE')
        created = machine.update(1, .2, 'NONE')[0]
        reminder = machine.update(1, 1.3, 'NONE')[0]
        self.assertEqual(reminder['action'], 'reminder')
        self.assertEqual(created['id'], reminder['id'])

    def test_active_event_ends_at_gap_without_inventing_duration(self):
        machine = ViolationMachine(Settings(confirmation_seconds=.1))
        machine.update(1, 0, 'NONE')
        machine.update(1, .2, 'NONE')
        changes = machine.update(1, 5, 'NONE')
        self.assertEqual(changes[0]['reason'], 'evidence_gap')
        self.assertEqual(changes[0]['ended'], .2)
        self.assertEqual(machine.tracks[1].state, 'PENDING_VIOLATION')


if __name__ == '__main__':
    unittest.main()
