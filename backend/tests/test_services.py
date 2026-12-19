import tempfile
import threading
import time
import unittest
from pathlib import Path
from datetime import datetime,timezone,timedelta
from unittest.mock import patch,MagicMock
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.services.delivery import MQTTService,TelegramService,DeliveryError
from backend.app.violations.fsm import ViolationMachine
from backend.app.core.config import Settings

class Services(unittest.TestCase):
    def test_mqtt_ack_must_be_device_execution(self):
        monitor=PerformanceMonitor(); service=MQTTService(Path('.'),monitor)
        ack=threading.Event()
        service.pending['correlation']={'device':'device-1','start':time.perf_counter_ns(),'ack':ack}
        import json
        for device,executed in [('wrong-device',True),('device-1',False)]:
            service.on_message(None,None,MagicMock(topic=f'helmet/devices/{device}/ack',payload=json.dumps({'correlation_id':'correlation','executed':executed}).encode()))
            self.assertFalse(ack.is_set())
        service.on_message(None,None,MagicMock(topic='helmet/devices/device-1/ack',payload=b'{"correlation_id":"correlation","executed":true}'))
        self.assertTrue(ack.is_set()); self.assertIn('esp32_ack_ms',monitor.snapshot()['statistics'])
    def test_stale_mqtt_event_cannot_trigger_device(self):
        service=MQTTService(Path('.'),PerformanceMonitor())
        old={'id':'test','created_at':(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat()}
        with patch.object(service,'publish') as publish:
            service.send(old)
        self.assertEqual(publish.call_count,1)
        self.assertEqual(publish.call_args.args[0],'helmet/violations/events')
    def test_disconnected_camera_never_publishes_safe(self):
        service=MQTTService(Path('.'),PerformanceMonitor())
        with patch.object(service,'publish') as publish:
            service.update_monitor_status({'state':'RUNNING','capture_state':'DISCONNECTED','people':[{'status':'CORRECT'}]}, {})
        self.assertEqual(publish.call_args.args[1]['state'],'UNKNOWN')

    def test_pending_violation_does_not_activate_buzzer(self):
        service=MQTTService(Path('.'),PerformanceMonitor())
        with patch.object(service,'publish') as publish:
            service.update_monitor_status({'state':'RUNNING','capture_state':'CONNECTED','people':[{'status':'NONE','violation_state':'PENDING_VIOLATION'}]}, {})
        self.assertEqual(publish.call_args.args[1]['state'],'UNKNOWN')

    def test_last_will_offline_is_not_online(self):
        service=MQTTService(Path('.'),PerformanceMonitor()); service.connected.set()
        service.devices['test']={'last_seen':time.time(),'state':'OFFLINE'}
        self.assertFalse(service.status()['test']['online'])
    def test_telegram_error_does_not_leak_token(self):
        service=TelegramService(Path('.'),PerformanceMonitor())
        with patch.dict('os.environ',{'TELEGRAM_BOT_TOKEN':'secret-token'}),patch('httpx.Client.post',side_effect=RuntimeError('https://api.telegram.org/botsecret-token/')):
            with self.assertRaises(DeliveryError) as caught: service.request('getMe',{})
        self.assertNotIn('secret-token',str(caught.exception))
    def test_optional_reminders_keep_event_uuid(self):
        machine=ViolationMachine(Settings(confirmation_seconds=.1,cooldown_seconds=1,reminders_enabled=True,max_observation_gap=5))
        machine.update(1,0,'NONE'); created=machine.update(1,.2,'NONE')[0]
        reminder=machine.update(1,1.3,'NONE')[0]
        self.assertEqual(reminder['action'],'reminder'); self.assertEqual(created['id'],reminder['id'])
    def test_active_event_ends_at_gap_without_inventing_duration(self):
        machine=ViolationMachine(Settings(confirmation_seconds=.1))
        machine.update(1,0,'NONE'); machine.update(1,.2,'NONE')
        changes=machine.update(1,5,'NONE')
        self.assertEqual(changes[0]['reason'],'evidence_gap'); self.assertEqual(changes[0]['ended'],.2)
        self.assertEqual(machine.tracks[1].state,'PENDING_VIOLATION')

if __name__=='__main__': unittest.main()
