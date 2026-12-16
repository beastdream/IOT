"""Network-free benchmark of the same capture, detection and decision modules used live."""
import threading
import time
import cv2
import numpy as np
import psutil
from ..capture.manager import CaptureManager
from ..scheduler.buffer import FrameBuffer,AdaptiveScheduler
from ..metrics.monitor import PerformanceMonitor
from ..tracking.manager import TrackingManager
from ..association.matching import associate
from ..temporal.voting import TemporalVoting
from ..violations.fsm import ViolationMachine
from ..schemas.types import Person

def measure_pipeline(engine,source,settings,options,warmup,frames,cancel):
    cap=cv2.VideoCapture(source)
    try:
        if not cap.isOpened(): raise ValueError('Cannot open benchmark video')
        for _ in range(warmup):
            ok,image=cap.read()
            if not ok: break
            engine.predict(image)
    finally: cap.release()
    metrics=PerformanceMonitor()
    lossless=options['scheduler']=='fifo'
    buffer=FrameBuffer(settings.buffer_size,lossless)
    stop=threading.Event(); pause=threading.Event(); pause.set()
    capture=CaptureManager(source,True,'analysis' if lossless else 'playback',settings.playback_speed,
        buffer,metrics,stop,pause,None if lossless else settings.target_fps,max_frames=frames)
    worker=threading.Thread(target=capture.run,name='benchmark-capture',daemon=True)
    color_map={k:v for k,v in engine.names.items() if v in {'blue','white','yellow','red','orange'}}
    tracker=TrackingManager(
        next(k for k,v in engine.names.items() if v=='person'),
        settings.lost_seconds,
        reid_enabled=settings.reid_enabled,
        reid_memory_seconds=settings.reid_memory_seconds,
        reid_threshold=settings.reid_threshold,
        person_dedupe_iou=settings.person_dedupe_iou,
        color_map=color_map,
    ) if options['tracking'] else None
    voter=TemporalVoting(settings)
    machine=ViolationMachine(settings)
    adaptive=AdaptiveScheduler(settings.target_fps)
    samples=[]; event_count=0; last_infer=0; last_resource_sample=0.0
    metrics.sample_resources()
    elapsed_start=time.perf_counter()
    worker.start()
    try:
        while not cancel.is_set():
            frame=buffer.get()
            if frame is None:
                if buffer.closed: break
                continue
            dequeued_ns=time.perf_counter_ns()
            if not lossless:
                target=capture.target_fps or settings.target_fps
                if cancel.wait(max(0,1/target-(time.perf_counter()-last_infer))): break
            began=time.perf_counter_ns(); last_infer=began/1e9
            detections,timing=engine.predict(frame.image)
            inferred=time.perf_counter_ns()
            if tracker:
                reported_fps=capture.info.get('reported_fps')
                track_fps=float(reported_fps) if (lossless and reported_fps and 0<reported_fps<1000) else (1/max(.001,adaptive.ema) if adaptive.ema else settings.target_fps)
                people=tracker.update(detections,frame.media_time,track_fps,frame.image.shape[:2],image=frame.image)
            else:
                people=[Person(i,d.box,d.confidence) for i,d in enumerate(detections) if engine.names[d.class_id]=='person']
            tracked=time.perf_counter_ns()
            associate(
                people,
                detections,
                engine.names,
                settings.box_convention,
                settings.class_scopes,
                settings.head_region_fraction,
                settings.minimum_match_score,
                top_padding=settings.head_top_padding,
                status_agnostic_nms=settings.status_agnostic_nms,
            )
            if tracker:
                tracker.observe_colors(people)
            associated=time.perf_counter_ns()
            if tracker:
                for p in people:
                    status=voter.update(p.track_id,frame.media_time,p.status,p.helmet_confidence) if options['temporal'] else p.status
                    event_count+=sum(c['action']=='created' for c in machine.update(p.track_id,frame.media_time,status))
                machine.expire({p.track_id for p in people},frame.media_time)
                voter.prune(set(machine.tracks))
            end=time.perf_counter_ns()
            now_mono=time.monotonic()
            if now_mono-last_resource_sample>=0.5:
                metrics.sample_resources()
                last_resource_sample=now_mono
            queue_wait_ms=(dequeued_ns-frame.queued_ns)/1e6
            pacing_sleep_ms=(began-dequeued_ns)/1e6
            samples.append(dict(
                **timing,
                tracking_ms=(tracked-inferred)/1e6,
                association_ms=(associated-tracked)/1e6,
                temporal_ms=(end-associated)/1e6,
                pipeline_compute_ms=(end-began)/1e6,
                total_ms=(end-began)/1e6,
                application_e2e_ms=(end-frame.received_ns)/1e6,
                queue_ms=queue_wait_ms,
                queue_wait_ms=queue_wait_ms,
                pacing_sleep_ms=pacing_sleep_ms,
                ram_mb=metrics.resources['ram_mb'],
                vram_mb=metrics.resources.get('vram_mb'),
            ))
            buffer.mark_processed()
            adjusted=adaptive.observe((end-began)/1e9,len(buffer.items),metrics.resources.get('cpu_percent',0))
            if options['adaptive'] and not lossless and adjusted: capture.target_fps=adjusted
    finally:
        stop.set(); buffer.close(); worker.join(10)
        if worker.is_alive(): raise RuntimeError('Benchmark capture did not stop')
    if not samples: raise ValueError('No measured benchmark frames')
    statistics={}
    for key in samples[0]:
        values=[s[key] for s in samples if s[key] is not None]
        statistics[key]=dict(average=float(np.mean(values)),p95=float(np.percentile(values,95)),p99=float(np.percentile(values,99))) if values else None
    elapsed=time.perf_counter()-elapsed_start
    return dict(statistics=statistics,measured_frames=len(samples),average_fps=len(samples)/elapsed,
        compute_fps=1000/statistics['total_ms']['average'],elapsed_seconds=elapsed,queue=buffer.stats(),
        frame_drop_rate=buffer.dropped/max(1,buffer.received),tracking_enabled=options['tracking'],
        temporal_enabled=options['temporal'],scheduler=options['scheduler'],adaptive_enabled=options['adaptive'],
        tracking_stats=tracker.stats() if tracker else None,
        event_count=event_count if tracker else None)
