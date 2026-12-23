"""Camera frames pushed by a browser (phone or laptop camera) through POST /api/browser-camera/frame.

BrowserCapture looks like cv2.VideoCapture, so CaptureManager runs it like any live camera.
Only the newest frame is kept: a live camera should show what is in front of it now.
"""
import threading
import cv2

SOURCE='browser'

class BrowserFeed:
    def __init__(self):
        self.condition=threading.Condition()
        self.frame=None
        self.sequence=self.taken=0

    def put(self,image):
        with self.condition:
            self.frame=image; self.sequence+=1
            self.condition.notify_all()

    def take(self,timeout):
        with self.condition:
            if not self.condition.wait_for(lambda:self.sequence>self.taken,timeout): return None
            self.taken=self.sequence
            return self.frame

    def discard(self):
        """Forget frames sent before this session, so a new session never starts on a stale picture."""
        with self.condition: self.taken=self.sequence; self.frame=None

FEED=BrowserFeed()

class BrowserCapture:
    def __init__(self,stop=None,feed=FEED,timeout=20):
        self.stop,self.feed,self.timeout=stop,feed,timeout
        self.pending=None; self.shape=None
        feed.discard()

    def next_frame(self):
        """Wait in short slices so Stop is never held up by a phone that stopped sending."""
        waited=0
        while waited<self.timeout and not (self.stop and self.stop.is_set()):
            image=self.feed.take(.25)
            if image is not None:
                self.shape=image.shape
                return image
            waited+=.25
        return None

    def isOpened(self):
        # Opening waits for the first picture so the reported size (portrait phone or laptop) is real.
        if self.pending is None: self.pending=self.next_frame()
        return self.pending is not None

    def read(self):
        image,self.pending=(self.pending,None) if self.pending is not None else (self.next_frame(),None)
        return (image is not None),image

    def get(self,prop):
        if self.shape is not None:
            if prop==cv2.CAP_PROP_FRAME_WIDTH: return self.shape[1]
            if prop==cv2.CAP_PROP_FRAME_HEIGHT: return self.shape[0]
        return 0

    def release(self): self.pending=None
