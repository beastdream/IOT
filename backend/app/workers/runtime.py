import copy
import json
import os
import queue
import threading
import time
from datetime import datetime,timezone,timedelta
from uuid import uuid4
import cv2
from ..core.config import DATA,Settings
from ..capture.manager import CaptureManager
from ..scheduler.buffer import FrameBuffer,AdaptiveScheduler
from ..inference.engine import create_backend
from ..tracking.manager import TrackingManager
from ..association.matching import associate
from ..temporal.voting import TemporalVoting
from ..violations.fsm import ViolationMachine
from ..snapshots.manager import SnapshotManager,save_evidence,annotate

# A phone sending over the Internet delivers a few frames a second, unevenly; the defaults (5 observations within
# 1 s, a 0.75 s gap ends the evidence) would almost never confirm. Browser cameras get room for that; looser user
# settings are kept.
BROWSER_TIMING={'temporal_window':3.0,'max_observation_gap':2.5,'lost_seconds':5.0}

class Runtime:
    def __init__(self,store,metrics,settings_getter):
        self.store,self.metrics,self.settings_getter=store,metrics,settings_getter
        self.lock=threading.RLock()
        self.operation_lock=threading.RLock()
        self.state='STOPPED'
        self.error=None
        self.people=[]
        self.jpeg=None
        self.jpeg_seq=0
        self.frame_condition=threading.Condition()
        self.events=queue.Queue(maxsize=32)
        self.display=queue.Queue(maxsize=1)
        self.shutdown=threading.Event()
        self.session_stop=threading.Event()
        self.pause=threading.Event(); self.pause.set()
        self.threads=[]
        self.session_id=None
        self.camera=None
        self.capture=None
        self.buffer=None
        self.backend_info=None
        self.tracking_stats={}
        self.display_dropped=0
        self.display_encoded=0
        self.display_last_sequence=-1
        self.busy_benchmark=False
        self.retention_callback=None
        self.previous_connection_state=None
        self.worker_threads=[threading.Thread(target=self.persist_loop,name='event-persistence',daemon=True),
                             threading.Thread(target=self.display_loop,name='display-encoding',daemon=True),
                             threading.Thread(target=self.metric_loop,name='metrics',daemon=True),
                             threading.Thread(target=self.retention_loop,name='retention',daemon=True)]
        self.last_retention=0
        for t in self.worker_threads: t.start()

    def start(self,camera,mode='realtime'):
        with self.operation_lock:
            if self.busy_benchmark: raise ValueError('Benchmark owns inference engine')
            self.stop()
            self.settings=self.settings_getter().model_copy(deep=True)
            if camera['kind']!='file' and os.getenv('SHSMS_LIVE_SETTINGS'):
                # Slow servers see a live camera a few times a minute: the cloud deployment loosens the timing here.
                self.settings=Settings.model_validate({**self.settings.model_dump(),**json.loads(os.environ['SHSMS_LIVE_SETTINGS'])})
            if camera['kind']=='browser':
                for name,value in BROWSER_TIMING.items(): setattr(self.settings,name,max(getattr(self.settings,name),value))
            if self.settings.box_convention=='unverified': raise ValueError('Verify dataset box convention')
            engine=create_backend(self.settings)
            self.backend_info=dict(engine.info,model=self.settings.model)
            self.session_id=str(uuid4())
            self.camera=camera
            self.event_mode='SIMULATION' if camera['kind']=='file' else 'LIVE'
            self.mode=mode
            self.base_utc=datetime.now(timezone.utc)
            self.start_clock=time.perf_counter()
            self.session_stop=threading.Event(); self.pause.set()
            self.lossless=mode=='analysis' or (camera['kind']=='file' and mode=='playback' and not self.settings.playback_drop_frames)
            self.buffer=FrameBuffer(self.settings.buffer_size,self.lossless)
            self.metrics.begin_session()
            self.capture=CaptureManager(camera['source'],camera['kind']=='file',mode,self.settings.playback_speed,
                                        self.buffer,self.metrics,self.session_stop,self.pause,None if self.lossless else self.settings.target_fps)
            self.people=[]; self.error=None; self.jpeg=None; self.tracking_stats={}
            self.display_dropped=0; self.display_encoded=0; self.display_last_sequence=-1
            self.state='RUNNING'
            self.threads=[threading.Thread(target=self.capture.run,name='capture',daemon=True),
                          threading.Thread(target=self.infer_loop,args=(engine,),name='inference',daemon=True)]
            for t in self.threads: t.start()
            self.store.log('INFO',f'Monitoring started: {self.session_id} ({self.event_mode})')
            return self.status()

    def infer_loop(self,engine):
        s=self.settings
        person_cls=next(k for k,v in engine.names.items() if v=='person')
        color_map={k:v for k,v in engine.names.items() if v in {'blue','white','yellow','red','orange'}}
        start_id=self.store.get_next_track_id(self.camera['id']) if s.persist_track_ids else 1
        persisted_next_id=start_id
        tracker=TrackingManager(
            person_cls,
            s.lost_seconds,
            reid_enabled=s.reid_enabled,
            reid_memory_seconds=s.reid_memory_seconds,
            reid_threshold=s.reid_threshold,
            person_dedupe_iou=s.person_dedupe_iou,
            start_id=start_id,
            color_map=color_map,
        )
        voting=TemporalVoting(s); machine=ViolationMachine(s); snapshots=SnapshotManager()
        scheduler=AdaptiveScheduler(s.target_fps)
        effective_fps=s.target_fps
        last_infer=0
        last_media=None
        last_received=None
        last_track_ts=None
        dt_track_ema=None
        last_camera_state=None
        first_evidence={}
        last_display_sequence=-1
        try:
            while not self.session_stop.is_set():
                if not self.pause.wait(.2): continue
                frame=self.buffer.get()
                if frame is None:
                    if self.buffer.closed: break
                    continue
                dequeued_ns=time.perf_counter_ns()
                if not self.lossless:
                    delay=max(0,1/effective_fps-(time.perf_counter()-last_infer))
                    if self.session_stop.wait(delay): break
                began=time.perf_counter_ns()
                last_infer=began/1e9
                if self.capture and self.capture.info.get('reported_fps'):
                    self.metrics.set_source_fps(self.capture.info.get('reported_fps'))
                timestamp=frame.media_time if self.camera['kind']=='file' else frame.received_ns/1e9
                # Any receive-time gap resets temporal continuity and closes open events at last evidence.
                gap=last_received is not None and (frame.received_ns-last_received)/1e9>s.max_observation_gap
                if gap:
                    voting.observations.clear()
                    for change in machine.suspend_all('evidence_gap'):
                        self.enqueue_change(change,snapshots,None,timestamp,{},0)
                last_received=frame.received_ns
                if self.capture.state=='SUSPECTED_FROZEN':
                    voting.observations.clear()
                    for change in machine.suspend_all('camera_frozen'):
                        self.enqueue_change(change,snapshots,None,timestamp,{},0)
                    continue
                detections,timing=engine.predict(frame.image)
                tracked_at=time.perf_counter_ns()
                # Filter ROI on person detections BEFORE tracking so people outside ROI never consume Track IDs.
                track_detections=detections
                if s.roi:
                    h,w=frame.image.shape[:2]
                    track_detections=[
                        d for d in detections
                        if d.class_id!=person_cls or (s.roi[0]*w<=(d.box[0]+d.box[2])/2<=s.roi[2]*w and s.roi[1]*h<=(d.box[1]+d.box[3])/2<=s.roi[3]*h)
                    ]
                if last_track_ts is not None and 0<timestamp-last_track_ts<=2.0:
                    dt_obs=timestamp-last_track_ts
                    dt_track_ema=dt_obs if dt_track_ema is None else 0.7*dt_track_ema+0.3*dt_obs
                last_track_ts=timestamp
                reported_fps=self.capture.info.get('reported_fps') if self.capture else None
                if self.lossless and self.camera['kind']=='file' and reported_fps and 0<reported_fps<1000:
                    track_fps=float(reported_fps)
                elif dt_track_ema and dt_track_ema>0:
                    track_fps=min(float(s.target_fps),max(1.0,1.0/dt_track_ema))
                else:
                    track_fps=min(s.target_fps,1/max(.001,scheduler.ema)) if scheduler.ema else s.target_fps
                fps=track_fps
                people=tracker.update(track_detections,timestamp,track_fps,frame.image.shape[:2],image=frame.image)
                if s.persist_track_ids and tracker.next_stable_id>persisted_next_id:
                    self.store.set_next_track_id(self.camera['id'],tracker.next_stable_id)
                    persisted_next_id=tracker.next_stable_id
                track_end=time.perf_counter_ns()
                if s.roi:
                    h,w=frame.image.shape[:2]
                    people=[p for p in people if s.roi[0]*w<=(p.box[0]+p.box[2])/2<=s.roi[2]*w and s.roi[1]*h<=(p.box[1]+p.box[3])/2<=s.roi[3]*h]
                associate(
                    people,
                    detections,
                    engine.names,
                    s.box_convention,
                    s.class_scopes,
                    s.head_region_fraction,
                    s.minimum_match_score,
                    top_padding=s.head_top_padding,
                    status_agnostic_nms=s.status_agnostic_nms,
                )
                tracker.observe_colors(people)
                assoc_end=time.perf_counter_ns()
                for p in people:
                    raw=p.status
                    if raw in {'NONE','WRONG'}:
                        old=first_evidence.get(p.track_id)
                        if old is None or old[0]!=raw: first_evidence[p.track_id]=(raw,timestamp)
                    else: first_evidence.pop(p.track_id,None)
                    if raw in {'NONE','WRONG'}:
                        snapshots.consider(p,frame.image,timestamp,people)
                    p.status=voting.update(p.track_id,timestamp,raw,p.helmet_confidence)
                    for change in machine.update(p.track_id,timestamp,p.status):
                        if change['action']=='created':
                            change['first_observed']=first_evidence.get(p.track_id,(raw,timestamp))[1]
                            change['confirmation_source_ms']=(timestamp-change['first_observed'])*1000
                            self.metrics.add(violation_confirmation_source_ms=change['confirmation_source_ms'])
                        self.enqueue_change(change,snapshots,p,timestamp,timing,fps)
                    state=machine.tracks[p.track_id]
                    p.violation_state=state.state
                    p.violation_duration=state.active_duration(timestamp)
                active=set(machine.tracks)
                for change in machine.expire({p.track_id for p in people},timestamp):
                    self.enqueue_change(change,snapshots,None,timestamp,timing,fps)
                voting.prune(set(machine.tracks)); snapshots.prune(set(machine.tracks))
                first_evidence={k:v for k,v in first_evidence.items() if k in machine.tracks}
                temporal_end=time.perf_counter_ns()
                queue_wait_ms=(dequeued_ns-frame.queued_ns)/1e6
                pacing_sleep_ms=(began-dequeued_ns)/1e6
                pipeline_compute_ms=(temporal_end-began)/1e6
                self.metrics.add_frame(
                    **timing,
                    queue_ms=queue_wait_ms,
                    queue_wait_ms=queue_wait_ms,
                    pacing_sleep_ms=pacing_sleep_ms,
                    frame_age_ms=(dequeued_ns-frame.received_ns)/1e6,
                    tracking_ms=(track_end-tracked_at)/1e6,
                    association_ms=(assoc_end-track_end)/1e6,
                    temporal_ms=(temporal_end-assoc_end)/1e6,
                    pipeline_compute_ms=pipeline_compute_ms,
                    application_e2e_ms=(temporal_end-frame.received_ns)/1e6,
                )
                self.metrics.tick('processing_fps')
                self.buffer.mark_processed()
                with self.lock:
                    self.people=people
                    self.tracking_stats={**tracker.stats(),**machine.stats()}
                if self.display.full():
                    try:
                        self.display.get_nowait()
                        self.display_dropped+=1
                    except queue.Empty: pass
                try:
                    self.display.put_nowait((self.session_id,frame,people,s,detections))
                    last_display_sequence=frame.sequence
                except queue.Full: pass
                adjusted=scheduler.observe((time.perf_counter_ns()-began)/1e9,len(self.buffer.items),self.metrics.resources.get('cpu_percent',0))
                if adjusted and not self.lossless:
                    effective_fps=adjusted
                    self.capture.target_fps=adjusted
                last_media=timestamp
            for change in machine.close(): self.enqueue_change(change,snapshots,None,last_media or 0,{},0)
            if not self.session_stop.is_set() and last_display_sequence>=0:
                with self.frame_condition:
                    self.frame_condition.wait_for(lambda:self.display_last_sequence>=last_display_sequence or self.session_stop.is_set(),timeout=2)
            if not self.session_stop.is_set(): self.state='COMPLETED' if self.capture.eof else 'ERROR'
        except Exception as exc:
            self.error=type(exc).__name__+': processing failed; see configuration and tests'
            self.state='ERROR'
            self.store.log('ERROR',self.error)
        finally:
            if s.persist_track_ids and tracker.next_stable_id>persisted_next_id:
                try: self.store.set_next_track_id(self.camera['id'],tracker.next_stable_id)
                except Exception: pass
            self.session_stop.set(); self.buffer.close()
            engine.close()
            with self.lock: self.people=[]

    def enqueue_change(self,change,snapshots,person,timestamp,timing,fps):
        candidate=None
        if change['action']=='created':
            candidate=snapshots.pop(change['track_id'])
            change.update(camera_id=self.camera['id'],camera_name=self.camera['name'],camera_location=self.camera.get('location',''),
                session_id=self.session_id,mode=self.event_mode,created_at=datetime.now(timezone.utc).isoformat(),
                source_timestamp=timestamp,confidence=person.helmet_confidence,association_confidence=person.association_confidence,
                ai_latency_ms=sum(timing.get(k,0) or 0 for k in ('preprocessing_ms','inference_ms','postprocessing_ms')),processing_fps=fps,scope_verified=self.settings.scope_verification.get(change['violation_type'].lower())!='unverified')
        # Bounded backpressure preserves confirmed events rather than silently dropping evidence.
        while not self.shutdown.is_set():
            try:
                self.events.put((change,candidate,self.settings),timeout=.2)
                return
            except queue.Full: continue

    @property
    def capture_start_clock(self):
        return self.start_clock

    def persist_loop(self):
        while not self.shutdown.is_set() or not self.events.empty():
            try: change,candidate,settings=self.events.get(timeout=.2)
            except queue.Empty: continue
            try:
                if change['action']=='created':
                    began=time.perf_counter_ns()
                    if candidate:
                        change['evidence'],change['snapshot_score']=save_evidence(DATA,change,candidate,settings)
                    self.metrics.add(snapshot_ms=(time.perf_counter_ns()-began)/1e6)
                    destinations=[d for d in ('supabase','telegram') if getattr(settings,d+'_enabled') and (change['mode']=='LIVE' or settings.external_simulation)]
                    began=time.perf_counter_ns()
                    self.store.persist(change,destinations)
                    self.metrics.add(local_persistence_ms=(time.perf_counter_ns()-began)/1e6)
                else:
                    self.store.update_event(change['id'],{k:v for k,v in change.items() if k!='action'})
                    if change['action']=='reminder': self.store.reminder(change['id'])
            except Exception as exc:
                self.error=f'LOCAL_PERSISTENCE_FAILED ({type(exc).__name__}); check disk space'
                self.state='ERROR'; self.session_stop.set()
                try: self.store.log('ERROR',self.error)
                except Exception: pass
            finally: self.events.task_done()

    def display_loop(self):
        while not self.shutdown.is_set():
            try: sid,frame,people,settings,detections=self.display.get(timeout=.2)
            except queue.Empty: continue
            from ..snapshots.manager import render_preview
            started=time.perf_counter_ns()
            annotated=render_preview(frame.image,people,settings,detections)
            ok,jpeg=cv2.imencode('.jpg',annotated,[cv2.IMWRITE_JPEG_QUALITY,80])
            if ok and sid==self.session_id:
                with self.frame_condition:
                    self.jpeg=jpeg.tobytes(); self.jpeg_seq+=1
                    self.display_encoded+=1
                    self.display_last_sequence=frame.sequence
                    self.frame_condition.notify_all()
                e2e_disp=(time.perf_counter_ns()-frame.received_ns)/1e6
                self.metrics.add(display_delivery_ms=e2e_disp,end_to_end_display_ms=e2e_disp)
                self.metrics.add(preview_encoding_ms=(time.perf_counter_ns()-started)/1e6)
                self.metrics.tick('preview_encoding_fps')

    def metric_loop(self):
        while not self.shutdown.wait(1):
            self.metrics.sample_resources()
            if self.capture and self.capture.state!=self.previous_connection_state:
                self.previous_connection_state=self.capture.state
                self.store.log('WARNING' if self.capture.state in {'DISCONNECTED','ERROR','SUSPECTED_FROZEN'} else 'INFO',
                    'Camera connection state: '+self.capture.state)

    def retention_loop(self):
        while not self.shutdown.wait(60):
            try:
                self.apply_retention()
                if self.metrics.resources.get('disk_percent',0)>95: self.store.log('WARNING','Local disk above 95% capacity')
            except Exception as exc:
                self.error='Retention failed: '+type(exc).__name__
                self.store.log('WARNING',self.error)

    def apply_retention(self):
        cutoff=(datetime.now(timezone.utc)-timedelta(days=self.settings_getter().retention_days)).isoformat()
        for row in self.store.retention_candidates(cutoff):
            # Only delete evidence files named in a persisted event; never recursively delete a computed directory.
            import json
            from uuid import UUID
            UUID(row['id'])
            event=self.store.get_event(row['id'])
            if self.retention_callback and not self.retention_callback(event): continue
            directory=(DATA/'evidence'/row['id']).resolve()
            if not directory.is_relative_to((DATA/'evidence').resolve()): raise ValueError('Invalid retention path')
            for path in directory.glob('*.jpg'):
                if path.is_file() and path.resolve().is_relative_to(directory): path.unlink()
            if directory.exists() and not any(directory.iterdir()): directory.rmdir()
            self.store.purge_event(row['id'])

    def status(self):
        with self.lock:
            return dict(state=self.state,error=self.error,session_id=self.session_id,
                camera_id=self.camera['id'] if self.camera else None,mode=getattr(self,'event_mode',None),
                scheduling_mode=getattr(self,'mode',None),capture_state=self.capture.state if self.capture else None,
                lossless=getattr(self,'lossless',False),
                display=dict(encoded_frames=self.display_encoded,dropped_frames=self.display_dropped),
                tracking=self.tracking_stats,
                source_info=self.capture.info if self.capture else {},backend=self.backend_info,
                queue=self.buffer.stats() if self.buffer else {},
                people=[dict(track_id=p.track_id,box=p.box.tolist(),confidence=p.confidence,status=p.status,
                             violation_state=getattr(p,'violation_state','UNKNOWN'),
                             helmet_confidence=p.helmet_confidence,association_confidence=p.association_confidence,
                             helmet_box=p.helmet_box.tolist() if p.helmet_box is not None else None,
                             color=p.color,first_seen=p.first_seen,last_seen=p.last_seen,violation_duration=p.violation_duration) for p in self.people])

    def stop(self):
        with self.operation_lock:
            self.session_stop.set(); self.pause.set()
            if self.buffer: self.buffer.close()
            for t in self.threads: t.join(10)
            if any(t.is_alive() for t in self.threads):
                self.state='ERROR'
                raise RuntimeError('Capture/inference still shutting down; cannot start another engine')
            self.threads=[]; self.state='STOPPED'; self.people=[]
            with self.frame_condition: self.jpeg=None; self.frame_condition.notify_all()
            return self.status()

    def close(self):
        self.stop()
        self.events.join()
        self.shutdown.set()
        for t in self.worker_threads: t.join(10)
