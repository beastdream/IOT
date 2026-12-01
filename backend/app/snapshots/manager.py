from pathlib import Path
import cv2
import numpy as np
from collections import OrderedDict

def draw_head(result,box,label,confidence,settings):
    x1,y1,x2,y2=map(int,box)
    status=label.lower().split(' ',1)[0].removeprefix('head:')
    color=(60,190,60) if status=='correct' else ((60,60,230) if status in {'none','wrong'} else (225,180,70))
    cv2.rectangle(result,(x1,y1),(x2,y2),color,2)
    text=label+(' '+f'{confidence:.2f}' if settings.show_confidence else '')
    cv2.putText(result,text,(x1,max(14,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)

def annotate(image,people,settings,detections=None):
    result=image.copy()
    for p in people:
        x1,y1,x2,y2=map(int,p.box)
        color=(60,190,60) if p.status=='CORRECT' else ((60,60,230) if p.status in {'NONE','WRONG'} else (160,160,160))
        if settings.show_boxes: cv2.rectangle(result,(x1,y1),(x2,y2),color,2)
        text=(f'#{p.track_id} ' if settings.show_track_id else '')+p.status
        if settings.show_confidence and not settings.show_head_boxes: text+=f' {p.helmet_confidence:.2f}'
        cv2.putText(result,text,(x1,max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        if settings.show_head_boxes and detections is None and p.helmet_box is not None:
            draw_head(result,p.helmet_box,'head:'+p.status.lower(),p.helmet_confidence,settings)
    if settings.show_head_boxes and detections is not None:
        for detection in detections:
            label=settings.class_mapping.get(detection.class_id,'')
            if not label or label=='person': continue
            threshold={'correct':settings.correct_threshold,'none':settings.none_threshold,'wrong':settings.wrong_threshold}.get(label,.25)
            if detection.confidence>=threshold:
                # Raw detections remain visible before tracking/voting obtains enough evidence.
                draw_head(result,detection.box,label,detection.confidence,settings)
    return result

def render_preview(image,people,settings,detections=None):
    scale=min(1,settings.preview_max_width/image.shape[1])
    if scale==1: return annotate(image,people,settings,detections)
    from dataclasses import replace
    from ..schemas.types import Detection
    resized=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    people=[replace(p,box=p.box*scale,helmet_box=p.helmet_box*scale if p.helmet_box is not None else None,
                    color_box=p.color_box*scale if p.color_box is not None else None) for p in people]
    detections=[Detection(d.box*scale,d.confidence,d.class_id) for d in detections] if detections is not None else None
    return annotate(resized,people,settings,detections)

class SnapshotManager:
    def __init__(self,capacity=32,max_bytes=128*1024*1024):
        self.candidates=OrderedDict()
        self.capacity=capacity
        self.max_bytes=max_bytes
        self.last_evaluated={}

    def consider(self,person,frame,timestamp,people=None):
        previous=self.last_evaluated.get(person.track_id)
        if previous is not None and 0<=timestamp-previous<.2: return
        self.last_evaluated[person.track_id]=timestamp
        x1,y1,x2,y2=map(int,person.box)
        crop=frame[y1:y2,x1:x2]
        if not crop.size: return
        scale=min(1,256/max(crop.shape[:2]))
        sample=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale)))) if scale<1 else crop
        sharpness=cv2.Laplacian(cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()
        area=(x2-x1)*(y2-y1)/(frame.shape[0]*frame.shape[1])
        score=.35*person.helmet_confidence+.3*person.association_confidence+.2*min(1,sharpness/500)+.15*min(1,area*5)
        old=self.candidates.get(person.track_id)
        if old is None or timestamp-old[0]>1 or score>old[1]:
            import copy
            self.candidates[person.track_id]=(timestamp,score,frame.copy(),copy.deepcopy(person),[p.box.copy() for p in (people or [person])])
            self.candidates.move_to_end(person.track_id)
        while len(self.candidates)>self.capacity or sum(c[2].nbytes for c in self.candidates.values())>self.max_bytes:
            self.candidates.popitem(last=False)

    def pop(self,tid): return self.candidates.pop(tid,None)

    def prune(self,active):
        for tid in list(self.candidates):
            if tid not in active: del self.candidates[tid]
        self.last_evaluated={k:v for k,v in self.last_evaluated.items() if k in active}

def save_evidence(root,event,candidate,settings):
    _,score,image,person,privacy_boxes=candidate
    directory=Path(root)/'evidence'/event['id']
    directory.mkdir(parents=True,exist_ok=True)
    annotated=annotate(image,[person],settings)
    files={}
    for name,array in [('original',image),('annotated',annotated)]:
        path=directory/(name+'.jpg')
        if not cv2.imwrite(str(path),array): raise OSError('Cannot write evidence; check disk space')
        files[name]=str(path.relative_to(root)).replace('\\','/')
    if settings.crop_evidence:
        x1,y1,x2,y2=map(int,person.box)
        crop=image[y1:y2,x1:x2]
        if crop.size:
            path=directory/'person.jpg'
            if not cv2.imwrite(str(path),crop): raise OSError('Cannot write crop')
            files['person']=str(path.relative_to(root)).replace('\\','/')
    # Backend-only external evidence. Blur upper body region conservatively, without face recognition.
    external=annotated.copy()
    if settings.blur_external:
        for box in privacy_boxes:
            x1,y1,x2,y2=map(int,box)
            y2=min(y2,y1+max(1,int((y2-y1)*settings.head_region_fraction)))
            region=external[y1:y2,x1:x2]
            if region.size: external[y1:y2,x1:x2]=cv2.GaussianBlur(region,(71,71),30)
    path=directory/'external.jpg'
    if not cv2.imwrite(str(path),external): raise OSError('Cannot write external evidence')
    files['external']=str(path.relative_to(root)).replace('\\','/')
    return files,score
