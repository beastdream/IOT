import unittest
from pathlib import Path
from unittest.mock import patch
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.services.delivery import TelegramService, DeliveryError
from backend.app.violations.fsm import ViolationMachine
from backend.app.core.config import Settings


class Services(unittest.TestCase):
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
