import hashlib
import re
import socket
import socketserver
import threading
import unittest
from unittest.mock import patch
from urllib.parse import unquote,urlsplit
from backend.app.capture.rtsp import normalize_url,check

def md5(text): return hashlib.md5(text.encode()).hexdigest()

class FakeCamera(socketserver.ThreadingTCPServer):
    """Answers DESCRIBE like the Yoosee firmware: Digest without qop, 400 for a wrong login."""
    allow_reuse_address=True; daemon_threads=True
    def __init__(self,user,password):
        self.user,self.password,self.attempts=user,password,0
        super().__init__(('127.0.0.1',0),FakeCamera.Handler)
        threading.Thread(target=self.serve_forever,daemon=True).start()
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            server=self.server
            while True:
                lines=[]
                while (line:=self.rfile.readline().decode()) not in ('\r\n',''): lines.append(line.strip())
                if not lines: return
                method,url,_=lines[0].split(' ')
                cseq=next(l.split(':',1)[1].strip() for l in lines if l.lower().startswith('cseq'))
                auth=next((l.split(':',1)[1].strip() for l in lines if l.lower().startswith('authorization')),None)
                if not urlsplit(url).path=='/onvif1': status='404 Not Found'; extra=''
                elif auth is None: status='401 Unauthorized'; extra='WWW-Authenticate: Digest realm="HIipCamera",nonce="n0nce"\r\n'
                else:
                    server.attempts+=1
                    fields=dict(re.findall(r'(\w+)="([^"]*)"',auth))
                    expected=md5(f'{md5(f"{server.user}:HIipCamera:{server.password}")}:n0nce:{md5(f"{method}:{url}")}')
                    ok=fields.get('username')==server.user and fields.get('response')==expected and '@' not in url.split('//')[1].split('/')[0]
                    status,extra=('200 OK','Content-Type: application/sdp\r\n') if ok else ('400 Bad Request','')
                self.wfile.write(f'RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n{extra}\r\n'.encode())

class NormalizeUrlTests(unittest.TestCase):
    def test_symbols_in_password_are_encoded_and_decode_back(self):
        for password in ('Abc@123','a#b?c/d%e','Nguyen&_!@'):
            url=normalize_url(f' rtsp://admin:{password}@192.168.1.64:554/onvif1 ')
            parts=urlsplit(url)
            self.assertEqual((parts.hostname,parts.port,parts.path),('192.168.1.64',554,'/onvif1'))
            self.assertEqual(unquote(parts.password),password)
    def test_already_encoded_plain_and_path_at_urls_are_unchanged(self):
        for url in ('rtsp://admin:Abc%40123@192.168.1.64:554/onvif1','rtsp://192.168.1.64:554/onvif1',
                    'rtsp://admin:pw@192.168.1.64:554/live@main','http://cam.local/video?user=a@b.com'):
            self.assertEqual(normalize_url(url),url)
    def test_bad_prefix_explains_the_expected_format(self):
        with self.assertRaisesRegex(ValueError,'rtsp://admin:PASSWORD@'): normalize_url('0rtsp://admin:x@192.168.1.64:554/onvif1')

class RtspCheckTests(unittest.TestCase):
    def setUp(self):
        self.camera=FakeCamera('admin','Pass@word#1'); self.port=self.camera.server_address[1]
    def tearDown(self):
        self.camera.shutdown(); self.camera.server_close()
    def url(self,login='',path='/onvif1'): return normalize_url(f'rtsp://{login}127.0.0.1:{self.port}{path}')
    def test_correct_login_with_symbols_passes_with_one_attempt(self):
        self.assertEqual(check(self.url('admin:Pass@word#1@')),(None,None)); self.assertEqual(self.camera.attempts,1)
    def test_wrong_password_is_reported_as_rejected_after_one_attempt(self):
        reason,message=check(self.url('admin:wrong@'))
        self.assertEqual(reason,'login_rejected'); self.assertIn('NVR',message); self.assertEqual(self.camera.attempts,1)
    def test_missing_login_wrong_path_and_closed_port(self):
        self.assertEqual(check(self.url())[0],'login_required')
        self.assertEqual(check(self.url('admin:Pass@word#1@','/live'))[0],'path_not_found')
        with socket.socket() as s:
            s.bind(('127.0.0.1',0)); closed=s.getsockname()[1]
        self.assertEqual(check(f'rtsp://admin:x@127.0.0.1:{closed}/onvif1')[0],'unreachable')
    def test_probe_returns_the_reason_without_opening_the_stream(self):
        from backend.app.capture.manager import probe
        with patch('backend.app.capture.manager.open_capture') as opened:
            result=probe(self.url('admin:wrong@'))
        opened.assert_not_called()
        self.assertFalse(result['connected']); self.assertEqual(result['reason'],'login_rejected')

if __name__=='__main__': unittest.main()
