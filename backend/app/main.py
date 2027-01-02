import asyncio
import csv
import fnmatch
import io
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4
import cv2
import numpy as np
from fastapi import FastAPI,Depends,HTTPException,UploadFile,File,Request,WebSocket,WebSocketDisconnect,Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse,FileResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field,model_validator
from .core.auth import SessionStore, SESSION_TTL_SECONDS, verify_admin_credentials
from .core.config import ROOT,DATA,MODEL_DIR,Settings,load_settings,save_settings
from .core.evidence import supabase_path
from .database.store import Store
from .inference.engine import CudaUnavailableError
from .metrics.monitor import PerformanceMonitor
from .workers.runtime import Runtime
from .workers.benchmark import BenchmarkEngine
from .services.delivery import DeliveryError,DeliveryWorkers
from .capture.manager import probe
from .capture.browser import FEED as BROWSER_FEED,SOURCE as BROWSER_SOURCE
from .capture.rtsp import check as check_rtsp,normalize_url

class CameraInput(BaseModel):
    name: str=Field(min_length=1,max_length=100)
    location: str=Field('',max_length=200)
    kind: Literal['webcam','stream','file','browser']
    source: str | int

    @model_validator(mode='after')
    def source_validation(self):
        if self.kind=='webcam':
            if not isinstance(self.source,int) or not 0<=self.source<=16: raise ValueError('Webcam index must be 0–16')
        elif self.kind=='browser':
            if self.source!=BROWSER_SOURCE: raise ValueError(f'Browser camera source must be {BROWSER_SOURCE!r}')
        elif self.kind=='stream':
            if not isinstance(self.source,str): raise ValueError('Unsupported stream URL')
            self.source=normalize_url(self.source)
        else:
            path=Path(str(self.source)).resolve()
            if path.suffix.lower() not in {'.mp4','.avi','.mkv','.mov'} or not path.is_file(): raise ValueError('Select an existing video file')
            self.source=str(path)
        return self

class StartInput(BaseModel):
    camera_id: str
    mode: Literal['realtime','playback','analysis']='realtime'

class BenchmarkVariant(BaseModel):
    scheduler: Literal['fifo','latest']='fifo'
    tracking: bool=True
    temporal: bool=True
    adaptive: bool=False
    @model_validator(mode='after')
    def valid_ablation(self):
        if self.temporal and not self.tracking: raise ValueError('Temporal voting requires persistent person tracking')
        if self.adaptive and self.scheduler=='fifo': raise ValueError('FIFO full analysis must remain lossless; adaptive applies to latest playback')
        return self

class BenchmarkInput(BaseModel):
    camera_id: str
    models: list[str]=Field(default_factory=lambda:['best_o2m.onnx','best_o2o.onnx'],min_length=1,max_length=5)
    provider: Literal['CPUExecutionProvider','CUDAExecutionProvider']='CPUExecutionProvider'
    warmup: int=Field(3,ge=0,le=100)
    frames: int=Field(100,ge=1,le=10000)
    variants: list[BenchmarkVariant]=Field(default_factory=lambda:[BenchmarkVariant()],min_length=1,max_length=12)

class LoginInput(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)

def get_state(request: Request): return request.app.state

def verify_request_session(request: Request, allow_query: bool = False) -> str | None:
    sessions: SessionStore = request.app.state.sessions
    candidates: list[str] = []
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        bearer = auth.removeprefix('Bearer ').strip()
        if bearer:
            candidates.append(bearer)
    cookie = request.cookies.get('shsms_session', '')
    if cookie:
        candidates.append(cookie)
    if allow_query:
        qtok = request.query_params.get('token', '').strip()
        if qtok:
            candidates.append(qtok)
    for tok in candidates:
        user = sessions.verify(tok)
        if user:
            return user
    return None

def authorized(request: Request):
    user = verify_request_session(request, allow_query=False)
    if not user:
        raise HTTPException(401, 'Authentication required. Sign in with your Admin account.')
    return user

def authorized_media(request: Request):
    user = verify_request_session(request, allow_query=True)
    if not user:
        raise HTTPException(401, 'Authentication required. Sign in with your Admin account.')
    return user

@asynccontextmanager
async def lifespan(app):
    app.state.sessions = SessionStore()
    app.state.settings=load_settings()
    app.state.store=Store(DATA/'shsms.sqlite3')
    app.state.metrics=PerformanceMonitor()
    getter=lambda:app.state.settings
    app.state.runtime=Runtime(app.state.store,app.state.metrics,getter)
    app.state.deliveries=DeliveryWorkers(app.state.store,DATA,app.state.metrics,getter)
    def retain_or_purge(event):
        if any(d['destination']=='supabase' and d['state']=='SUCCESS' for d in event.get('deliveries',[])):
            service=app.state.deliveries.services['supabase']
            if not getter().supabase_enabled or not service.configured(): return False
            service.purge(event)
        return True
    app.state.runtime.retention_callback=retain_or_purge
    app.state.benchmark=BenchmarkEngine(app.state.runtime,app.state.store,getter)
    app.state.deliveries.start()
    try: yield
    finally:
        await asyncio.to_thread(app.state.benchmark.close)
        await asyncio.to_thread(app.state.runtime.close)
        await asyncio.to_thread(app.state.deliveries.close)
        app.state.sessions.clear()
        app.state.store.close()

def extra_allowed_origins() -> set[str]:
    raw = os.getenv('SHSMS_ALLOWED_ORIGINS', '')
    return {item.strip().rstrip('/') for item in raw.split(',') if item.strip()}

def _build_cors_origin_regex() -> str | None:
    wildcards = [p for p in extra_allowed_origins() if '*' in p]
    if not wildcards:
        return None
    parts = [re.escape(p).replace(r'\*', r'[^/]+') for p in sorted(wildcards)]
    return '^(?:' + '|'.join(parts) + ')$'

def is_https_request(request) -> bool:
    proto = request.headers.get('x-forwarded-proto', '').split(',')[0].strip().lower()
    return proto == 'https' or request.url.scheme == 'https'

def _cookie_samesite(request) -> Literal['strict', 'none']:
    return 'none' if (is_https_request(request) and extra_allowed_origins()) else 'strict'

def origin_is_allowed(origin: str, request) -> bool:
    cleaned = origin.rstrip('/')
    exact = {'http://localhost:5173', 'http://127.0.0.1:5173', str(request.base_url).rstrip('/')}
    host = (request.headers.get('x-forwarded-host') or request.headers.get('host') or '').split(',')[0].strip()
    if host:
        scheme = 'https' if is_https_request(request) else request.url.scheme
        exact.add(f'{scheme}://{host}')
        exact.add(f'{request.url.scheme}://{host}')
    extras = extra_allowed_origins()
    exact |= {p for p in extras if '*' not in p}
    if cleaned in exact:
        return True
    return any(fnmatch.fnmatchcase(cleaned, pattern) for pattern in extras if '*' in pattern)

app=FastAPI(title='Smart Helmet Safety Monitoring System',version='0.1.0',lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted({'http://localhost:5173','http://127.0.0.1:5173'}|{p for p in extra_allowed_origins() if '*' not in p}),
    allow_origin_regex=_build_cors_origin_regex(),
    allow_credentials=True,
    allow_methods=['GET','POST','PUT','DELETE','OPTIONS'],
    allow_headers=['Authorization','Content-Type'],
)

@app.middleware('http')
async def protect_cookie_requests(request,call_next):
    # SameSite cookies support MJPEG/WS. Mutations from foreign origins are rejected.
    origin=request.headers.get('origin')
    if request.method=='POST' and request.url.path=='/api/videos/upload':
        length=request.headers.get('content-length')
        if length is None: return Response('Content-Length required for bounded video uploads',411)
        try:
            if int(length)>1024*1024*1024+128*1024: return Response('Video limit is 1 GiB',413)
        except ValueError: return Response('Invalid Content-Length',400)
    if request.method in {'POST','PUT','DELETE','PATCH'} and origin:
        if not origin_is_allowed(origin,request): return Response('Origin denied',403)
    return await call_next(request)

@app.get('/api/health')
def health(): return {'status':'ok','version':'0.1.0'}

@app.get('/api/auth/session')
def session_status(request:Request):
    user=verify_request_session(request,allow_query=False)
    return {'authenticated':bool(user),'configured':True,'username':user}

@app.post('/api/auth/session')
def login(body:LoginInput,request:Request,response:Response):
    username=body.username.strip()
    if not verify_admin_credentials(username,body.password):
        raise HTTPException(401,'Invalid username or password')
    session_token=request.app.state.sessions.create(username)
    response.set_cookie('shsms_session',session_token,httponly=True,samesite=_cookie_samesite(request),
                        secure=is_https_request(request),max_age=SESSION_TTL_SECONDS)
    return {'authenticated':True,'username':username,'token':session_token}

@app.delete('/api/auth/session')
def logout(request:Request):
    request.app.state.sessions.revoke(request.cookies.get('shsms_session',''))
    auth=request.headers.get('Authorization','')
    if auth.startswith('Bearer '):
        request.app.state.sessions.revoke(auth.removeprefix('Bearer ').strip())
    response=Response(status_code=204)
    response.delete_cookie('shsms_session',httponly=True,samesite=_cookie_samesite(request),secure=is_https_request(request))
    return response

@app.get('/api/system/status',dependencies=[Depends(authorized)])
def system(s=Depends(get_state)):
    return dict(monitor=s.runtime.status(),services=s.deliveries.states,
                benchmark={'state':s.benchmark.state,'error':s.benchmark.error},scope_verification=s.settings.scope_verification)

@app.get('/api/models',dependencies=[Depends(authorized)])
def models():
    import onnx
    output=[]
    for path in MODEL_DIR.glob('*'):
        if path.suffix=='.onnx':
            model=onnx.load(str(path),load_external_data=False)
            output.append(dict(name=path.name,size_bytes=path.stat().st_size,metadata={x.key:x.value for x in model.metadata_props},
                outputs=[dict(name=x.name,shape=[d.dim_value or d.dim_param for d in x.type.tensor_type.shape.dim]) for x in model.graph.output]))
        elif path.suffix=='.pt': output.append(dict(name=path.name,size_bytes=path.stat().st_size))
    return output

def public_camera(camera):
    # Stream credentials are never returned to dashboard or logs.
    result=camera.copy()
    if result['kind']=='stream':
        from urllib.parse import urlsplit,urlunsplit
        parsed=urlsplit(result['source'])
        host=parsed.hostname or ''
        result['source']=urlunsplit((parsed.scheme,host+(':'+str(parsed.port) if parsed.port else ''),parsed.path,'',''))
    return result

@app.get('/api/cameras',dependencies=[Depends(authorized)])
def cameras(page:int|None=Query(None,ge=1),limit:int=Query(10,ge=1,le=100),search:str|None=None,s=Depends(get_state)):
    if page is None and not search:
        return [public_camera(c) for c in s.store.cameras()]
    res=s.store.list_cameras(page=page or 1,limit=limit,search=search)
    res['items']=[public_camera(c) for c in res['items']]
    return res

@app.post('/api/cameras',dependencies=[Depends(authorized)])
def add_camera(camera:CameraInput,s=Depends(get_state)): return public_camera(s.store.save_camera(camera.model_dump()))

@app.delete('/api/cameras/{camera_id}',dependencies=[Depends(authorized)])
def delete_camera(camera_id:str,s=Depends(get_state)):
    if s.runtime.camera and s.runtime.camera['id']==camera_id and s.runtime.state in {'RUNNING','PAUSED'}: raise HTTPException(409,'Stop this camera first')
    s.store.delete_camera(camera_id); return {'deleted':True}

@app.post('/api/cameras/{camera_id}/reset-track-id',dependencies=[Depends(authorized)])
def reset_camera_track_id(camera_id:str,s=Depends(get_state)):
    if not s.store.camera(camera_id): raise HTTPException(404,'Camera not found')
    if s.runtime.camera and s.runtime.camera['id']==camera_id and s.runtime.state in {'RUNNING','PAUSED'}: raise HTTPException(409,'Stop this camera before resetting Track ID counter')
    s.store.reset_track_id(camera_id)
    return {'camera_id':camera_id,'next_track_id':1}

@app.post('/api/cameras/test',dependencies=[Depends(authorized)])
def camera_test(camera:CameraInput): return probe(camera.source,camera.kind=='file')

@app.get('/api/cameras/webcams',dependencies=[Depends(authorized)])
def webcams(): return [dict(index=i,**probe(i)) for i in range(5)]

@app.post('/api/videos/upload',dependencies=[Depends(authorized)])
async def upload(file:UploadFile=File(...),s=Depends(get_state)):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.avi','.mkv','.mov'}: raise HTTPException(422,'Unsupported video extension')
    directory=DATA/'uploads'; directory.mkdir(exist_ok=True)
    path=directory/(str(uuid4())+suffix)
    size=0
    try:
        with path.open('wb') as output:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>1024*1024*1024: raise HTTPException(413,'Video limit is 1 GiB')
                await asyncio.to_thread(output.write,chunk)
        result=await asyncio.to_thread(probe,str(path),True)
        if not result['connected']: raise HTTPException(422,'Not a readable video')
        return public_camera(s.store.save_camera(dict(name=Path(file.filename).stem[:100],location='',kind='file',source=str(path))))
    except Exception:
        path.unlink(missing_ok=True); raise
    finally: await file.close()

MAX_BROWSER_FPS = 15

def frame_interval_ms(metrics):
    """How often a browser should send: about one frame per pipeline run, so a slow server is not flooded."""
    with metrics.lock:  # the first frames count as warm-up: on a slow server they alone take tens of seconds
        recent=sorted(list(metrics.samples.get('pipeline_compute_ms') or metrics.warmup_samples.get('pipeline_compute_ms') or ())[-5:])
    if not recent:
        # The first inference may take several seconds while the tracker initializes.
        return 500
    min_interval_ms = round(1000 / MAX_BROWSER_FPS)
    return min(5000, max(min_interval_ms, round(recent[len(recent)//2] * 1.1)))

@app.post('/api/browser-camera/frame',dependencies=[Depends(authorized)])
async def browser_frame(request:Request,session:str='',s=Depends(get_state)):
    """A JPEG from the camera of the device that has the dashboard open (phone or laptop)."""
    # The device sends the session id it started; when another device starts a new session, the old one is told to stop.
    body=await request.body()
    if len(body)>4*1024*1024: raise HTTPException(413,'Ảnh quá lớn (tối đa 4 MB)')
    image=await asyncio.to_thread(cv2.imdecode,np.frombuffer(body,np.uint8),cv2.IMREAD_COLOR) if body else None
    if image is None: raise HTTPException(422,'Không đọc được ảnh JPEG')
    camera=s.runtime.camera or {}
    monitoring=s.runtime.state in {'RUNNING','PAUSED'} and camera.get('kind')=='browser' and session==s.runtime.session_id
    if monitoring: BROWSER_FEED.put(image)
    return {'monitoring':monitoring,'interval_ms':frame_interval_ms(s.metrics)}

@app.post('/api/monitor/start',dependencies=[Depends(authorized)])
def start(body:StartInput,s=Depends(get_state)):
    camera=s.store.camera(body.camera_id)
    if not camera: raise HTTPException(404,'Camera not found')
    if camera['kind']!='file' and body.mode!='realtime': raise HTTPException(422,'Playback/analysis require file input')
    running=s.runtime.state in {'RUNNING','PAUSED'} and (s.runtime.camera or {}).get('id')==camera['id']
    if camera['kind']=='stream' and not running:
        # Say why now: a session would retry a refused login every second, and some cameras then lock RTSP.
        reason,message=check_rtsp(camera['source'])
        if reason: raise HTTPException(409,message)
    try: return s.runtime.start(camera,body.mode)
    except CudaUnavailableError as exc:
        raise HTTPException(503,str(exc)) from None
    except (ValueError,RuntimeError,FileNotFoundError) as exc: raise HTTPException(409,str(exc)) from None
    except Exception as exc:
        s.store.log('ERROR','Model initialization failed: '+type(exc).__name__)
        raise HTTPException(422,'Model initialization failed; check execution provider, file and class mapping') from None

@app.post('/api/monitor/stop',dependencies=[Depends(authorized)])
def stop(s=Depends(get_state)): return s.runtime.stop()

@app.post('/api/monitor/pause',dependencies=[Depends(authorized)])
def pause(s=Depends(get_state)):
    with s.runtime.operation_lock:
        if s.runtime.state!='RUNNING': raise HTTPException(409,'Monitor is not running')
        s.runtime.pause.clear(); s.runtime.state='PAUSED'; s.metrics.mark_pause(); return s.runtime.status()

@app.post('/api/monitor/resume',dependencies=[Depends(authorized)])
def resume(s=Depends(get_state)):
    with s.runtime.operation_lock:
        if s.runtime.state!='PAUSED': raise HTTPException(409,'Monitor is not paused')
        s.metrics.mark_resume(); s.runtime.pause.set(); s.runtime.state='RUNNING'; return s.runtime.status()

@app.get('/api/monitor/status',dependencies=[Depends(authorized)])
def status(s=Depends(get_state)): return s.runtime.status()

@app.get('/api/metrics',dependencies=[Depends(authorized)])
def metrics(s=Depends(get_state)): return s.metrics.snapshot()

@app.post('/api/metrics/reset',dependencies=[Depends(authorized)])
def reset_metrics(s=Depends(get_state)):
    s.metrics.reset_samples()
    return s.metrics.snapshot()

@app.get('/api/metrics/export',dependencies=[Depends(authorized_media)])
def metric_csv(s=Depends(get_state)):
    rows=s.metrics.snapshot()['history']
    buffer=io.StringIO()
    keys=sorted({k for r in rows for k in r})
    writer=csv.DictWriter(buffer,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    return Response(buffer.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=metrics.csv'})

@app.get('/api/violations',dependencies=[Depends(authorized)])
def violations(page:int=Query(1,ge=1),limit:int=Query(25,ge=1,le=100),camera:str|None=None,kind:str|None=None,
               mode:str|None='LIVE',search:str|None=None,start:str|None=None,end:str|None=None,s=Depends(get_state)):
    return s.store.list_events(page,limit,camera,kind,mode,search,start,end)

@app.get('/api/violations/{event_id}',dependencies=[Depends(authorized)])
def violation(event_id:str,s=Depends(get_state)):
    event=s.store.get_event(event_id)
    if not event: raise HTTPException(404,'Event not found')
    return event

@app.get('/api/statistics/violations',dependencies=[Depends(authorized)])
def violation_statistics(mode:Literal['LIVE','SIMULATION']='LIVE',s=Depends(get_state)):
    return s.store.violation_summary(mode)

@app.post('/api/violations/{event_id}/acknowledge',dependencies=[Depends(authorized)])
def acknowledge(event_id:str,false_alarm:bool=False,s=Depends(get_state)):
    if not s.store.acknowledge(event_id,false_alarm): raise HTTPException(404,'Event not found')
    return {'acknowledged':True}

@app.post('/api/violations/{event_id}/supabase',dependencies=[Depends(authorized)])
def sync_supabase(event_id: str, s=Depends(get_state)):
    with s.runtime.operation_lock:
        event = s.store.get_event(event_id)
        if not event:
            raise HTTPException(404, 'Không tìm thấy sự kiện')
        if not s.deliveries.services['supabase'].configured() or not s.settings.supabase_enabled:
            raise HTTPException(409, 'Bật đồng bộ Supabase trong Settings trước khi gửi.')
        if event['mode'] != 'LIVE' and not s.settings.external_simulation:
            raise HTTPException(409, 'Bật gửi vi phạm từ video demo trong Settings trước khi gửi.')
        return {'state': s.store.enqueue_supabase(event_id)}

@app.post('/api/violations/{event_id}/retry',dependencies=[Depends(authorized)])
def retry(event_id:str,s=Depends(get_state)): return {'retried':s.store.retry(event_id)}

@app.get('/api/violations/{event_id}/signed-url',dependencies=[Depends(authorized)])
def signed_evidence_url(event_id:str,s=Depends(get_state)):
    event=s.store.get_event(event_id)
    path=supabase_path(event) if event else None
    service=s.deliveries.services['supabase']
    if not path or not service.configured(): raise HTTPException(404,'Cloud evidence not available')
    try: return {'url':service.signed_url(path),'expires_in':300}
    except Exception: raise HTTPException(502,'Cannot create signed evidence URL') from None

@app.get('/api/evidence/{event_id}/{kind}',dependencies=[Depends(authorized_media)])
def evidence(event_id:str,kind:Literal['original','annotated','person','external'],s=Depends(get_state)):
    event=s.store.get_event(event_id)
    path=event.get('evidence',{}).get(kind) if event else None
    if not path or not (DATA/path).is_file(): raise HTTPException(404,'Evidence unavailable')
    resolved=(DATA/path).resolve()
    if not resolved.is_relative_to(DATA/'evidence'): raise HTTPException(403,'Invalid evidence path')
    return FileResponse(resolved,media_type='image/jpeg')

@app.get('/api/settings',dependencies=[Depends(authorized)])
def settings(s=Depends(get_state)): return s.settings

@app.put('/api/settings',dependencies=[Depends(authorized)])
def update_settings(body:Settings,s=Depends(get_state)):
    with s.runtime.operation_lock:
        if s.runtime.state in {'RUNNING','PAUSED'} or s.runtime.busy_benchmark: raise HTTPException(409,'Stop processing before changing settings')
        save_settings(body); s.settings=body
    return body

@app.post('/api/benchmark/start',dependencies=[Depends(authorized)])
def benchmark(body:BenchmarkInput,s=Depends(get_state)):
    camera=s.store.camera(body.camera_id)
    if not camera or camera['kind']!='file': raise HTTPException(422,'Select uploaded/file video')
    try: return s.benchmark.start(camera['source'],body.models,body.provider,body.warmup,body.frames,[v.model_dump() for v in body.variants])
    except ValueError as exc: raise HTTPException(409,str(exc)) from None

@app.get('/api/benchmark/results',dependencies=[Depends(authorized)])
def benchmark_results(page:int=Query(1,ge=1),limit:int=Query(10,ge=1,le=100),s=Depends(get_state)):
    res=s.store.list_benchmarks(page=page,limit=limit)
    return {'state':s.benchmark.state,'error':s.benchmark.error,**res}

@app.post('/api/services/{name}/test',dependencies=[Depends(authorized)])
def service_test(name:Literal['supabase','telegram'],s=Depends(get_state)):
    service=s.deliveries.services[name]
    if not service.configured(): return {'status':'NOT_CONFIGURED'}
    try:
        result=service.test(); s.deliveries.states[name]=result; return result
    except DeliveryError as exc: return {'status':'OFFLINE','error':str(exc)}
    except Exception: return {'status':'OFFLINE','error':name+' connection test failed'}

@app.post('/api/services/telegram/notify-test',dependencies=[Depends(authorized)])
def telegram_notify(s=Depends(get_state)):
    service=s.deliveries.services['telegram']
    if not service.configured(): raise HTTPException(409,'Telegram not configured')
    try: service.send_message('✅ SHSMS: tin nhắn thử. Cảnh báo vi phạm mũ bảo hộ sẽ được gửi vào đây.'); return {'accepted':True}
    except DeliveryError as exc: raise HTTPException(502,str(exc)) from None
    except Exception: raise HTTPException(502,'Telegram test delivery failed') from None

@app.get('/api/logs',dependencies=[Depends(authorized)])
def logs(level:str|None=None,search:str|None=None,page:int=Query(1,ge=1),limit:int=Query(25,ge=1,le=100),s=Depends(get_state)):
    return s.store.list_logs(level=level,search=search,page=page,limit=limit)

@app.get('/api/video/mjpeg',dependencies=[Depends(authorized_media)])
def mjpeg(request:Request):
    runtime=request.app.state.runtime
    def next_frame(seq):
        with runtime.frame_condition:
            runtime.frame_condition.wait_for(lambda:(runtime.jpeg is not None and runtime.jpeg_seq!=seq) or runtime.shutdown.is_set(),timeout=1)
            return runtime.jpeg_seq,runtime.jpeg
    async def generate():
        seq=-1
        while not runtime.shutdown.is_set():
            if await request.is_disconnected(): break
            next_seq,jpeg=await asyncio.to_thread(next_frame,seq)
            if jpeg is None or next_seq==seq: continue
            seq=next_seq
            runtime.metrics.tick('display_fps')
            yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n'
    return StreamingResponse(generate(),media_type='multipart/x-mixed-replace; boundary=frame')

@app.websocket('/ws/{channel}')
async def websocket(websocket:WebSocket,channel:str):
    user=(
        websocket.app.state.sessions.verify(websocket.query_params.get('token',''))
        or websocket.app.state.sessions.verify(websocket.cookies.get('shsms_session',''))
    )
    origin=websocket.headers.get('origin','')
    allowed={'localhost','127.0.0.1'}
    if websocket.url.hostname:
        allowed.add(websocket.url.hostname)
    host=(websocket.headers.get('x-forwarded-host') or websocket.headers.get('host') or '').split(',')[0].strip()
    if host:
        allowed.add(host.split(':')[0])
    extras=extra_allowed_origins()
    for extra in extras:
        if '*' not in extra:
            extra_host=urlsplit(extra).hostname
            if extra_host:
                allowed.add(extra_host)
    origin_ok=True
    if origin:
        cleaned=origin.rstrip('/')
        origin_host=urlsplit(cleaned).hostname
        origin_ok=(origin_host in allowed) or any(fnmatch.fnmatchcase(cleaned,p) for p in extras if '*' in p)
    if not user or channel not in {'metrics','events','status'} or not origin_ok:
        await websocket.close(code=1008); return
    await websocket.accept()
    s=websocket.app.state
    try:
        while True:
            payload=(s.metrics.snapshot() if channel=='metrics' else s.runtime.status() if channel=='status' else s.store.list_events(limit=10))
            await websocket.send_json(payload)
            await asyncio.sleep(1)
    except (WebSocketDisconnect,RuntimeError): pass

dist=ROOT/'frontend'/'dist'
if dist.exists():
    app.mount('/',StaticFiles(directory=dist,html=True),name='dashboard')
else:
    @app.get('/')
    def root_info():
        return {'service':'Smart Helmet Safety Monitoring System API','status':'ok','version':'0.1.0'}
