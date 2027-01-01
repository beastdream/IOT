import hashlib
import threading
import time
import cv2
from ..schemas.types import Frame
from .browser import SOURCE as BROWSER_SOURCE,BrowserCapture
from .rtsp import check,open_stream,stream_failed

def open_capture(source,is_file=False,stop=None):
    if source==BROWSER_SOURCE: return BrowserCapture(stop)
    if isinstance(source,int):
        return cv2.VideoCapture(source,cv2.CAP_DSHOW if __import__('os').name=='nt' else cv2.CAP_ANY)
    if is_file: return cv2.VideoCapture(source)
    return open_stream(source)

class CaptureManager:
    def __init__(self,source,is_file,mode,speed,buffer,metrics,stop,pause,target_fps=None,max_frames=None):
        self.source,self.is_file,self.mode,self.speed=source,is_file,mode,speed
        self.buffer,self.metrics,self.stop,self.pause=buffer,metrics,stop,pause
        self.state='CONNECTING'
        self.info={}
        self.eof=False
        self.capture=None
        self.reconnections=0
        self.target_fps=target_fps
        self.max_frames=max_frames

    def run(self):
        sequence=0
        anchor=None
        last_pts=-1
        next_sample=None
        fingerprint=None
        unchanged_since=time.monotonic()
        try:
            while not self.stop.is_set():
                opened=time.perf_counter_ns()
                self.capture=open_capture(self.source,self.is_file,self.stop)
                if not self.capture.isOpened():
                    self.capture.release()
                    self.state='DISCONNECTED'
                    if self.is_file: raise ValueError('Cannot open video')
                    self.stop.wait(1)
                    continue
                self.metrics.add(**{('camera_reconnection_ms' if self.reconnections else 'camera_connection_ms'):(time.perf_counter_ns()-opened)/1e6})
                self.state='CONNECTED'
                fps=self.capture.get(cv2.CAP_PROP_FPS)
                self.info=dict(width=int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               reported_fps=fps if 0<fps<1000 else None,source_timestamp_trusted=self.is_file)
                while not self.stop.is_set():
                    if self.max_frames is not None and sequence>=self.max_frames:
                        self.eof=True; self.state='EOF'; return
                    if not self.pause.is_set():
                        began=time.monotonic()
                        self.pause.wait(.2)
                        if anchor is not None: anchor+=time.monotonic()-began
                        continue
                    start=time.perf_counter_ns()
                    ok,image=self.capture.read()
                    received=time.perf_counter_ns()
                    self.metrics.add(capture_read_ms=(received-start)/1e6)
                    if not ok:
                        if self.is_file:
                            self.eof=True
                            self.state='EOF'
                            return
                        self.state='DISCONNECTED'
                        break
                    pts=self.capture.get(cv2.CAP_PROP_POS_MSEC)/1000 if self.is_file else received/1e9
                    if self.is_file and (pts<=last_pts and sequence>0):
                        if not (fps and fps>0): raise ValueError('Video has no usable PTS or FPS')
                        pts=last_pts+1/fps
                    last_pts=pts
                    due=None
                    if self.is_file and self.mode in {'playback','realtime'}:
                        if anchor is None: anchor=time.monotonic()-pts/self.speed
                        due=anchor+pts/self.speed
                        self.stop.wait(max(0,due-time.monotonic()))
                    if self.stop.is_set(): break
                    if not self.is_file:
                        # INTER_AREA averages every pixel. The default reads only a few, so a camera shown in part of a
                        # shared window looked frozen while someone moved in it.
                        digest=hashlib.blake2b(cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA).tobytes(),digest_size=8).digest()
                        if digest!=fingerprint: unchanged_since=time.monotonic()
                        fingerprint=digest
                        # Identical frames are flagged as suspected freeze, not proven disconnect.
                        self.state='SUSPECTED_FROZEN' if time.monotonic()-unchanged_since>10 else 'CONNECTED'
                    self.metrics.tick('input_fps')
                    if self.mode!='analysis' and self.target_fps:
                        if next_sample is not None and pts+1e-6<next_sample:
                            self.buffer.sampled_out(); sequence+=1
                            continue
                        interval=1/self.target_fps
                        if next_sample is None: next_sample=pts
                        # Preserve fractional phase: 30→20 FPS must not become 30→15 FPS.
                        steps=max(1,int((pts-next_sample+1e-6)/interval)+1)
                        next_sample+=steps*interval
                    put_started=time.monotonic()
                    if not self.buffer.put(Frame(image,sequence,pts,received)): return
                    if due is not None and self.buffer.lossless:
                        # Backpressure slows playback without a later burst to catch up.
                        # Do not accumulate OS timer oversleep: that turns 30 FPS into ~24 FPS on Windows.
                        blocked=time.monotonic()-put_started
                        if blocked>.002: anchor+=blocked
                    sequence+=1
                self.capture.release()
                self.reconnections+=1
                self.stop.wait(.5)
        except Exception as exc:
            self.state='ERROR'
            self.info['error']=type(exc).__name__
        finally:
            if self.capture: self.capture.release()
            self.buffer.close()

def probe(source,is_file=False):
    if source==BROWSER_SOURCE: return dict(connected=True,width=None,height=None,reported_fps=None)  # frames arrive once a device sends them
    rtsp=isinstance(source,str) and source.lower().startswith('rtsp://') and not is_file
    # Ask the camera first (one login attempt): a refusal is explained, and the stream is not tried in vain.
    reason,message=check(source) if rtsp else (None,None)
    if reason: return dict(connected=False,width=None,height=None,reported_fps=None,reason=reason,message=message)
    cap=open_capture(source,is_file)
    if rtsp and not cap.isOpened(): cap=open_capture(source,is_file)  # the other transport
    try:
        ok,image=cap.read()
        result=dict(connected=bool(ok),width=image.shape[1] if ok else None,height=image.shape[0] if ok else None,
                    reported_fps=cap.get(cv2.CAP_PROP_FPS) if ok else None)
        if rtsp and not ok: result['reason'],result['message']=stream_failed()
        return result
    finally:
        cap.release()
