import os
import re
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from backend.app.capture import rtsp
from backend.app.capture.manager import probe
from backend.tests.test_rtsp_check import md5

def mpeg4_frames():
    """A short MPEG-4 clip as raw frames; the first one also carries the decoder configuration."""
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'clip.avi'; writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'XVID'),25,(320,240))
        for i in range(12): writer.write(np.full((240,320,3),(i*20,90,200),np.uint8))
        writer.release(); data=path.read_bytes()
    frames=[]; at=data.index(b'movi')+4
    while data[at:at+4]==b'00dc':
        size=struct.unpack('<I',data[at+4:at+8])[0]; frames.append(data[at+8:at+8+size]); at+=8+size+size%2
    return frames

class Camera(socketserver.ThreadingTCPServer):
    """Like the Yoosee firmware: Digest login, accepts TCP but sends pictures only over UDP."""
    allow_reuse_address=True; daemon_threads=True
    def __init__(self,password):
        self.password,self.frames,self.transports=password,mpeg4_frames(),[]
        super().__init__(('127.0.0.1',0),Camera.Handler)
        threading.Thread(target=self.serve_forever,args=(.05,),daemon=True).start()
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            port=None; stop=threading.Event()
            try:
                while True:
                    lines=[]
                    while (line:=self.rfile.readline().decode('latin1')) not in ('\r\n',''): lines.append(line.strip())
                    if not lines: return
                    method,url,_=lines[0].split(' '); headers={k.lower():v.strip() for k,v in (l.split(':',1) for l in lines[1:])}
                    status,extra,body='200 OK','',b''
                    login=dict(re.findall(r'(\w+)="([^"]*)"',headers.get('authorization','')))
                    expected=md5(f'{md5(f"admin:HIipCamera:{self.server.password}")}:n0nce:{md5(f"{method}:{url}")}')
                    if method!='OPTIONS' and login.get('response')!=expected:
                        status='400 Bad Request' if login else '401 Unauthorized'; extra='WWW-Authenticate: Digest realm="HIipCamera",nonce="n0nce"\r\n'
                    elif method=='OPTIONS': extra='Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n'
                    elif method=='DESCRIBE':
                        first=self.server.frames[0]; config=first[:first.index(b'\0\0\1\xb6')].hex()
                        body=(f'v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=cam\r\nt=0 0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 MP4V-ES/90000\r\n'
                              f'a=fmtp:96 profile-level-id=1;config={config}\r\na=control:track1\r\n').encode()
                        extra='Content-Type: application/sdp\r\n'
                    elif method=='SETUP':
                        transport=headers['transport']; self.server.transports.append('TCP' if 'TCP' in transport else 'UDP')
                        udp=re.search(r'client_port=(\d+)',transport); port=int(udp.group(1)) if udp else None
                        extra=f'Transport: {transport}{";server_port=50000-50001" if udp else ""}\r\nSession: 1\r\n'
                    elif method=='PLAY':
                        extra='Session: 1\r\n'
                        if port: threading.Thread(target=self.send,args=(port,stop),daemon=True).start()
                    self.wfile.write(f'RTSP/1.0 {status}\r\nCSeq: {headers["cseq"]}\r\n{extra}Content-Length: {len(body)}\r\n\r\n'.encode()+body)
            except OSError: pass
            finally: stop.set()
        def send(self,port,stop):
            sequence=0
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as out:
                for number in range(1000):
                    frame=self.server.frames[number%len(self.server.frames)]
                    for at in range(0,len(frame),1200):
                        last=at+1200>=len(frame)
                        out.sendto(struct.pack('>BBHII',0x80,96|(128 if last else 0),sequence&0xffff,number*3600,1)+frame[at:at+1200],('127.0.0.1',port)); sequence+=1
                    if stop.wait(.04): return

class StreamTests(unittest.TestCase):
    def setUp(self):
        self.camera=Camera('Pass@word1'); self.addCleanup(self.camera.server_close); self.addCleanup(self.camera.shutdown)
        for patcher in (patch.object(rtsp,'OPEN_MS',1500),patch.object(rtsp,'READ_MS',1000),patch.dict(rtsp._udp,clear=True)):
            patcher.start(); self.addCleanup(patcher.stop)
        self.url=rtsp.normalize_url(f'rtsp://admin:Pass@word1@127.0.0.1:{self.camera.server_address[1]}/onvif1')

    def test_camera_that_is_silent_over_tcp_is_shown_over_udp(self):
        result=probe(self.url)
        self.assertTrue(result['connected'],result); self.assertEqual((result['width'],result['height']),(320,240))
        self.assertEqual(self.camera.transports,['TCP','UDP'])
        again=rtsp.open_stream(self.url); self.addCleanup(again.release)  # the working transport is remembered
        self.assertTrue(again.isOpened()); self.assertEqual(self.camera.transports[2:],['UDP'])
        self.assertNotIn(rtsp._OPTIONS,os.environ)

    def test_decoder_messages_do_not_print_the_password(self):
        code='import sys;from backend.app.capture import rtsp;rtsp.OPEN_MS=rtsp.READ_MS=500;[rtsp.open_stream(sys.argv[1]).release() for _ in range(2)]'
        done=subprocess.run([sys.executable,'-c',code,self.url.replace('word1','word2')],capture_output=True,text=True,errors='replace',timeout=60)
        self.assertEqual(done.returncode,0,done.stderr[-500:])
        self.assertNotIn('word2',done.stdout+done.stderr)

if __name__=='__main__': unittest.main()
