import base64
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from backend.app.core.config import Settings
from backend.app.metrics.monitor import PerformanceMonitor
from backend.app.services.delivery import DeliveryError,SupabaseService
from backend.tests.test_store import event as store_event
from scripts import setup_supabase

SECRET='sb_secret_'+'k'*32
def jwt(role):
    part=lambda data:base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b'=').decode()
    return part({'alg':'HS256'})+'.'+part({'role':role,'iss':'supabase'})+'.signature'
LEGACY=jwt('service_role')

class FakeSupabase:
    """Local REST + Storage gateway with Supabase's answers for a wrong key, missing tables and a missing bucket."""
    def __init__(self):
        self.calls=[]; self.keys={SECRET,LEGACY}; self.tables=True; self.bucket=True
        fake=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def handle_any(self):
                body=self.rfile.read(int(self.headers.get('Content-Length',0)))
                fake.calls.append((self.command,self.path,self.headers.get('apikey'),self.headers.get('Authorization'),body))
                status,payload=fake.answer(self.command,self.path,self.headers)
                raw=json.dumps(payload).encode() if payload is not None else b''
                self.send_response(status); self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
            do_GET=do_POST=do_DELETE=handle_any
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.url=f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever,args=(.05,),daemon=True).start()
    def answer(self,method,path,headers):
        key,auth=headers.get('apikey'),headers.get('Authorization')
        if key not in self.keys: return 401,{'message':'Invalid API key'}
        if auth and not auth.removeprefix('Bearer ').startswith('eyJ'): return 401,{'message':'Invalid JWT'}
        if path.startswith('/rest/v1/') and not self.tables:
            return 404,{'code':'PGRST205','message':"Could not find the table 'public.violations' in the schema cache"}
        if path.startswith('/storage/v1/') and not self.bucket:
            return 400,{'statusCode':'404','error':'Bucket not found','message':'Bucket not found'}
        if path.startswith('/storage/v1/object/sign/'): return 200,{'signedURL':'/object/sign/helmet-evidence/e.jpg?token=t'}
        if path.startswith('/storage/v1/bucket/'): return 200,{'id':'helmet-evidence','public':False}
        if method=='POST' and path.startswith('/rest/v1/'): return 201,None
        return 200,[] if method=='GET' else {}
    def close(self): self.server.shutdown(); self.server.server_close()

class FakeSupabaseCase(unittest.TestCase):
    def setUp(self):
        self.fake=FakeSupabase(); self.addCleanup(self.fake.close)
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.root=Path(temp.name)
        env=patch.dict(os.environ,{'SUPABASE_URL':self.fake.url+'/','SUPABASE_SERVICE_KEY':SECRET,'SUPABASE_BUCKET':'helmet-evidence'})
        env.start(); self.addCleanup(env.stop)
        self.service=SupabaseService(self.root,PerformanceMonitor())

class Supabase(FakeSupabaseCase):
    def test_secret_key_is_sent_only_as_apikey(self):
        self.assertEqual(self.service.test(),{'status':'ONLINE','bucket':'helmet-evidence'})
        self.assertEqual([(c[1].split('?')[0],c[2],c[3]) for c in self.fake.calls],
                         [('/rest/v1/violations',SECRET,None),('/storage/v1/bucket/helmet-evidence',SECRET,None)])

    def test_legacy_service_role_key_still_uses_bearer(self):
        with patch.dict(os.environ,{'SUPABASE_SERVICE_KEY':LEGACY}):
            self.assertEqual(self.service.test()['status'],'ONLINE')
        self.assertTrue(all(c[3]=='Bearer '+LEGACY for c in self.fake.calls))

    def test_violation_uploads_evidence_then_parent_rows_first(self):
        (self.root/'evidence').mkdir(); (self.root/'evidence/external.jpg').write_bytes(b'\xff\xd8jpeg\xff\xd9')
        self.service.send(dict(store_event(),evidence={'external':'evidence/external.jpg'}))
        self.assertEqual([c[1].split('?')[0] for c in self.fake.calls],['/storage/v1/object/helmet-evidence/evidence/external.jpg',
            '/rest/v1/cameras','/rest/v1/monitoring_sessions','/rest/v1/violations','/rest/v1/violation_evidence'])
        self.assertEqual(self.fake.calls[0][4],b'\xff\xd8jpeg\xff\xd9')
        self.assertEqual(json.loads(self.fake.calls[3][4])['violation_type'],'NONE')
        self.assertEqual(self.service.signed_url('e.jpg'),self.fake.url+'/storage/v1/object/sign/helmet-evidence/e.jpg?token=t')

    def test_failures_explain_the_fix_without_the_key(self):
        def reason(**state):
            for name,value in state.items(): setattr(self.fake,name,value)
            with self.assertRaises(DeliveryError) as caught: self.service.test()
            self.assertNotIn(SECRET,str(caught.exception))
            return str(caught.exception)
        self.assertIn('migrations/001_initial.sql',reason(tables=False))
        self.assertIn('chưa có bucket helmet-evidence',reason(tables=True,bucket=False))
        self.assertIn('khóa bị từ chối',reason(keys=set()))
        with patch.dict(os.environ,{'SUPABASE_URL':'http://127.0.0.1:9'}):
            self.assertIn('không kết nối được',reason())

class Setup(FakeSupabaseCase):
    def test_setup_waits_for_migration_then_saves_and_enables(self):
        env=self.root/'.env'
        env.write_bytes('\ufeff# ghi chú\r\nSHSMS_API_TOKEN=giữ-nguyên\r\nSUPABASE_URL=\r\nSUPABASE_SERVICE_KEY=\r\nTELEGRAM_CHAT_ID=1\r\n'.encode())
        self.fake.tables=False
        answers=iter([self.fake.url,'','y','n'])
        def answer(prompt):
            if prompt.startswith('Chạy xong'): self.fake.tables=True  # the user ran the SQL in the editor
            return next(answers)
        saved=[]; output=[]
        with patch.dict(os.environ,{'SUPABASE_URL':'','SUPABASE_SERVICE_KEY':''}),patch.object(setup_supabase,'ENV',env),\
             patch.object(setup_supabase,'copy_to_clipboard',return_value=True),\
             patch('getpass.getpass',side_effect=['sb_publishable_abc',jwt('anon'),SECRET]),patch('builtins.input',side_effect=answer),\
             patch('builtins.print',side_effect=lambda *a:output.append(' '.join(map(str,a)))),\
             patch('backend.app.core.config.load_settings',return_value=Settings()),patch('backend.app.core.config.save_settings',side_effect=saved.append),\
             patch('sys.stdout'),patch('sys.stderr'):
            setup_supabase.main()
        self.assertEqual(env.read_bytes().decode(),f'# ghi chú\r\nSHSMS_API_TOKEN=giữ-nguyên\r\nSUPABASE_URL={self.fake.url}\r\nSUPABASE_SERVICE_KEY={SECRET}\r\nTELEGRAM_CHAT_ID=1\r\n')
        self.assertTrue(saved[0].supabase_enabled); self.assertFalse(saved[0].external_simulation)
        text='\n'.join(output)
        self.assertIn('publishable key',text); self.assertIn('Đây là khóa anon',text); self.assertIn('Ctrl+V',text)
        self.assertNotIn(SECRET,text)

if __name__=='__main__': unittest.main()
