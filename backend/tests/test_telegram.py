import json
import os
import tempfile
import threading
import time
import unittest
from email.message import Message
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs
import httpx
from backend.app.core.config import Settings
from backend.app.database.store import Store
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.services.delivery import DeliveryError,DeliveryWorkers,TelegramService,telegram_caption
from backend.tests.test_store import event as store_event
from scripts import setup_telegram

TOKEN='123456789:'+'A'*35
CHAT='-100200300'

class FakeTelegram:
    """Local Bot API: checks the token and chat ID, records what was sent."""
    def __init__(self):
        self.calls=[]; self.updates=[]; self.failure=None
        fake=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                token,method=self.path.removeprefix('/bot').rsplit('/',1)
                body=self.rfile.read(int(self.headers.get('Content-Length',0)))
                data,photo=fake.parse(self.headers.get('Content-Type',''),body)
                status,payload=fake.answer(token,method,data)
                if status==200: fake.calls.append((method,data,photo))
                raw=json.dumps(payload).encode()
                self.send_response(status); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.url=f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever,args=(.05,),daemon=True).start()
    @staticmethod
    def parse(content_type,body):
        if not content_type.startswith('multipart/'): return {k:v[0] for k,v in parse_qs(body.decode()).items()},None
        header=Message(); header['Content-Type']=content_type
        parts=BytesParser().parsebytes(b'Content-Type: '+content_type.encode()+b'\r\n\r\n'+body).get_payload()
        fields={p.get_param('name',header='content-disposition'):p.get_payload(decode=True) for p in parts}
        photo=fields.pop('photo',None)
        return {k:v.decode() for k,v in fields.items()},photo
    def answer(self,token,method,data):
        if self.failure: return self.failure
        if token!=TOKEN: return 401,{'ok':False,'error_code':401,'description':'Unauthorized'}
        if method=='getMe': return 200,{'ok':True,'result':{'username':'helmet_bot'}}
        if method=='getUpdates': return 200,{'ok':True,'result':self.updates}
        if data.get('chat_id')!=CHAT: return 400,{'ok':False,'error_code':400,'description':'Bad Request: chat not found'}
        if method=='getChat': return 200,{'ok':True,'result':{'title':'Công trường A'}}
        return 200,{'ok':True,'result':{'message_id':1}}
    def close(self): self.server.shutdown(); self.server.server_close()

def violation(**changes):
    return dict(dict(id='event-1',mode='LIVE',violation_type='NONE',camera_name='Cổng chính',camera_location='Khu A',track_id=7,
        confidence=.86,duration=1.23,created_at='2026-12-21T01:02:03+00:00',evidence={}),**changes)

class FakeApiCase(unittest.TestCase):
    def setUp(self):
        self.fake=FakeTelegram(); self.addCleanup(self.fake.close)
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.root=Path(temp.name)
        for patcher in (patch('backend.app.services.delivery.TELEGRAM_API',self.fake.url),
                        patch.dict(os.environ,{'TELEGRAM_BOT_TOKEN':TOKEN,'TELEGRAM_CHAT_ID':CHAT})):
            patcher.start(); self.addCleanup(patcher.stop)
        self.service=TelegramService(self.root,PerformanceMonitor()); self.addCleanup(self.service.close)

class Telegram(FakeApiCase):
    def test_violation_is_sent_as_photo_with_readable_caption(self):
        (self.root/'photo.jpg').write_bytes(b'\xff\xd8jpeg\xff\xd9')
        self.service.send(violation(evidence={'external':'photo.jpg','original':'private.jpg'}))
        (method,data,photo),=self.fake.calls
        self.assertEqual((method,data['chat_id'],photo),('sendPhoto',CHAT,b'\xff\xd8jpeg\xff\xd9'))
        for text in ('KHÔNG ĐỘI MŨ','Cổng chính – Khu A','Người #7','86%','1.2 giây','event-1'): self.assertIn(text,data['caption'])

    def test_caption_uses_local_time_and_marks_demo_video(self):
        from datetime import datetime
        expected=datetime.fromisoformat('2026-12-21T01:02:03+00:00').astimezone().strftime('%H:%M:%S ngày %d/%m/%Y')
        self.assertIn(expected,telegram_caption(violation()))
        self.assertNotIn('video',telegram_caption(violation()))
        demo=telegram_caption(violation(mode='SIMULATION',violation_type='WRONG',confidence=None,camera_location=''))
        self.assertIn('video thử nghiệm',demo); self.assertIn('SAI CÁCH',demo)

    def test_missing_evidence_file_still_alerts(self):
        self.service.send(violation(evidence={'external':'deleted.jpg'}))
        self.assertEqual([c[0] for c in self.fake.calls],['sendMessage'])

    def test_large_photo_is_reduced_and_connection_reused(self):
        import cv2,numpy as np
        noise=np.random.default_rng(0).integers(0,255,(2160,3840,3),np.uint8)
        cv2.imwrite(str(self.root/'4k.jpg'),noise)
        with patch('httpx.Client',wraps=httpx.Client) as created:
            for _ in range(2): self.service.send(violation(evidence={'external':'4k.jpg'}))
        self.assertEqual(created.call_count,1)
        sent=cv2.imdecode(np.frombuffer(self.fake.calls[0][2],np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(sent.shape,(720,1280,3))
        self.assertLess(len(self.fake.calls[0][2]),(self.root/'4k.jpg').stat().st_size/4)

    def test_connection_test_verifies_chat_without_sending(self):
        self.assertEqual(self.service.test(),{'status':'ONLINE','bot':'@helmet_bot','chat':'Công trường A','chat_delivery_verified':False})
        self.assertFalse([c for c in self.fake.calls if c[0].startswith('send')])

    def test_errors_explain_the_cause_without_secrets(self):
        def message():
            with self.assertRaises(DeliveryError) as caught: self.service.send_message('x')
            self.assertNotIn(os.environ['TELEGRAM_BOT_TOKEN'],str(caught.exception)); return caught.exception
        with patch.dict(os.environ,{'TELEGRAM_CHAT_ID':'1'}): self.assertIn('không tìm thấy chat',str(message()))
        with patch.dict(os.environ,{'TELEGRAM_BOT_TOKEN':'1:wrong'}): self.assertIn('sai bot token',str(message()))
        self.fake.failure=(403,{'ok':False,'description':'Forbidden: bot was blocked by the user'}); self.assertIn('bị chặn',str(message()))
        self.fake.failure=(400,{'ok':False,'description':'secret detail'}); self.assertNotIn('secret',str(message()))
        self.fake.failure=(429,{'ok':False,'parameters':{'retry_after':17}}); self.assertEqual(message().retry_after,17)

    def test_worker_delivers_once_and_records_failure_reason(self):
        store=Store(self.root/'db.sqlite3'); self.addCleanup(store.close)
        workers=DeliveryWorkers(store,self.root,PerformanceMonitor(),lambda:Settings(telegram_enabled=True))
        def delivery(event_id,done):
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                row,=store.get_event(event_id)['deliveries']
                if row['state'] in done: return row
                time.sleep(.02)
            self.fail(f'{event_id} stuck: {row}')
        # test_store.event supplies the columns the store requires.
        store.persist(dict(store_event(),**violation(id='good')),['telegram'])
        workers.start()
        try:
            self.assertEqual(delivery('good',{'SUCCESS'})['state'],'SUCCESS')
            self.fake.failure=(403,{'ok':False,'description':'Forbidden'})
            store.persist(dict(store_event(),**violation(id='blocked')),['telegram'])
            self.assertIn('bot bị chặn',delivery('blocked',{'RETRYING'})['last_error'])
        finally: workers.close()
        self.assertEqual(len([c for c in self.fake.calls if c[0]=='sendMessage']),1)

class Setup(FakeApiCase):
    def test_setup_saves_credentials_and_keeps_other_lines(self):
        env=self.root/'.env'
        env.write_bytes('\ufeff# ghi chú\r\nSHSMS_API_TOKEN=giữ-nguyên\r\nTELEGRAM_BOT_TOKEN=\r\nMQTT_PORT=1883\r\n'.encode())
        self.fake.updates=[{'message':{'chat':{'id':55,'first_name':'An','last_name':'Lê'}}},{'my_chat_member':{'chat':{'id':int(CHAT),'title':'Công trường A'}}}]
        saved=[]
        output=[]
        with patch.object(setup_telegram,'ENV',env),patch('getpass.getpass',side_effect=['nhầm',TOKEN]),\
             patch('builtins.input',side_effect=['9','2','y','n']),patch('builtins.print',side_effect=lambda *a:output.append(' '.join(map(str,a)))),\
             patch('backend.app.core.config.load_settings',return_value=Settings()),patch('backend.app.core.config.save_settings',side_effect=saved.append),\
             patch('sys.stdout'),patch('sys.stderr'):
            setup_telegram.main()
        self.assertEqual(env.read_bytes().decode(),f'# ghi chú\r\nSHSMS_API_TOKEN=giữ-nguyên\r\nTELEGRAM_BOT_TOKEN={TOKEN}\r\nMQTT_PORT=1883\r\nTELEGRAM_CHAT_ID={CHAT}\r\n')
        self.assertTrue(saved[0].telegram_enabled); self.assertFalse(saved[0].external_simulation)
        self.assertEqual(self.fake.calls[-1][0],'sendMessage')
        self.assertNotIn(TOKEN,'\n'.join(output))

if __name__=='__main__': unittest.main()
