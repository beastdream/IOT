import json
import os
import threading
import time
from datetime import datetime,timezone
from uuid import uuid4
from urllib.parse import quote
import httpx

class DeliveryError(Exception):
    def __init__(self,message,retry_after=None):
        super().__init__(message)
        self.retry_after=retry_after

def supabase_error(status,body):
    """Actionable message for a rejected Supabase request. The response body is only matched, never returned."""
    text=str(body).lower()
    if 'pgrst205' in text or 'could not find the table' in text or ('relation' in text and 'does not exist' in text):
        return 'Supabase: chưa có bảng dữ liệu. Mở SQL Editor của project, dán nội dung migrations/001_initial.sql rồi bấm Run'
    if 'bucket not found' in text:
        return 'Supabase: chưa có bucket helmet-evidence. Chạy migrations/001_initial.sql trong SQL Editor'
    if status in (401,403) or any(word in text for word in ('invalid api key','invalid jwt','unauthorized','invalid signature')):
        return 'Supabase: khóa bị từ chối. SUPABASE_SERVICE_KEY phải là secret key (sb_secret_...) hoặc service_role, không phải publishable/anon key'
    if status==404: return 'Supabase: không tìm thấy project, kiểm tra SUPABASE_URL'
    return f'Supabase từ chối yêu cầu (HTTP {status})'

class SupabaseService:
    name='supabase'
    def __init__(self,root,metrics): self.root,self.metrics=root,metrics
    def configured(self): return bool(os.getenv('SUPABASE_URL') and os.getenv('SUPABASE_SERVICE_KEY'))
    def bucket(self): return os.getenv('SUPABASE_BUCKET') or 'helmet-evidence'
    def headers(self):
        key=os.getenv('SUPABASE_SERVICE_KEY','').strip()
        # Secret keys (sb_secret_...) are not JWTs: Supabase rejects them in Authorization ("Invalid JWT").
        return {'apikey':key,'Authorization':'Bearer '+key} if key.startswith('eyJ') else {'apikey':key}
    def call(self,client,method,path,headers=None,**kwargs):
        url=os.environ['SUPABASE_URL'].strip().rstrip('/')+path
        try: r=client.request(method,url,headers={**self.headers(),**(headers or {})},**kwargs)
        except (httpx.TransportError,httpx.InvalidURL): raise DeliveryError('Supabase: không kết nối được, kiểm tra SUPABASE_URL và mạng Internet') from None
        if r.is_error: raise DeliveryError(supabase_error(r.status_code,r.text))
        return r
    def test(self):
        with httpx.Client(timeout=10) as client:
            self.call(client,'GET','/rest/v1/violations?select=id&limit=1')
            self.call(client,'GET','/storage/v1/bucket/'+quote(self.bucket()))
        return {'status':'ONLINE','bucket':self.bucket()}
    def send(self,event):
        evidence=event.get('evidence',{})
        path=evidence.get('external')
        with httpx.Client(timeout=15) as client:
            if path:
                start=time.perf_counter_ns()
                self.call(client,'POST','/storage/v1/object/'+quote(self.bucket())+'/'+quote(path,safe='/'),
                    headers={'Content-Type':'image/jpeg','x-upsert':'true'},content=(self.root/path).read_bytes())
                self.metrics.add(supabase_upload_ms=(time.perf_counter_ns()-start)/1e6)
            # Parent records are upserted first to preserve FK integrity.
            camera={'id':event['camera_id'],'name':event.get('camera_name','Camera'),'location':event.get('camera_location','')}
            session={'id':event['session_id'],'camera_id':event['camera_id'],'mode':event['mode']}
            upsert={'Prefer':'resolution=merge-duplicates'}
            for table,payload in [('cameras',camera),('monitoring_sessions',session),('violations',{
                'id':event['id'],'camera_id':event['camera_id'],'session_id':event['session_id'],
                'track_id':event['track_id'],'violation_type':event['violation_type'],'mode':event['mode'],
                'created_at':event['created_at'],'duration':event['duration'],'acknowledged':event.get('acknowledged',False),
                'false_alarm':event.get('false_alarm',False),'metadata':event})]:
                start=time.perf_counter_ns()
                self.call(client,'POST','/rest/v1/'+table+'?on_conflict=id',headers=upsert,json=payload)
                self.metrics.add(supabase_database_ms=(time.perf_counter_ns()-start)/1e6)
            if path:
                self.call(client,'POST','/rest/v1/violation_evidence?on_conflict=violation_id,kind',headers=upsert,
                          json={'violation_id':event['id'],'kind':'external','storage_path':path})

    def signed_url(self,path):
        with httpx.Client(timeout=10) as client:
            r=self.call(client,'POST','/storage/v1/object/sign/'+quote(self.bucket())+'/'+quote(path,safe='/'),json={'expiresIn':300})
            return os.environ['SUPABASE_URL'].strip().rstrip('/')+'/storage/v1'+r.json()['signedURL']

    def purge(self,event):
        path=event.get('evidence',{}).get('external')
        with httpx.Client(timeout=15) as client:
            if path: self.call(client,'DELETE','/storage/v1/object/'+quote(self.bucket()),json={'prefixes':[path]})
            self.call(client,'DELETE','/rest/v1/violations',params={'id':'eq.'+event['id']})

TELEGRAM_API='https://api.telegram.org'
VIOLATION_TITLES={'NONE':'🚨 KHÔNG ĐỘI MŨ BẢO HỘ','WRONG':'⚠️ ĐỘI MŨ BẢO HỘ SAI CÁCH'}

def telegram_error(status,description):
    """Actionable message for a rejected request. The raw description is only matched, never returned."""
    text=str(description).lower()
    if status in (401,404): return 'Telegram: sai bot token (kiểm tra TELEGRAM_BOT_TOKEN)'
    if 'chat not found' in text: return 'Telegram: không tìm thấy chat (kiểm tra TELEGRAM_CHAT_ID và gửi /start cho bot)'
    if 'upgraded to a supergroup' in text: return 'Telegram: nhóm đã đổi ID, chạy lại scripts/setup_telegram.py'
    if status==403: return 'Telegram: bot bị chặn hoặc không còn trong nhóm'
    if status==409: return 'Telegram: bot đang được chương trình khác đọc tin nhắn (webhook hoặc getUpdates)'
    return f'Telegram từ chối yêu cầu (HTTP {status})'

def telegram_caption(event):
    """Alert text for people on site: Vietnamese, local time, no internal metrics."""
    kind=event['violation_type']
    lines=[VIOLATION_TITLES.get(kind,kind)]
    if event['mode']!='LIVE': lines.append('🎬 Từ video thử nghiệm, không phải camera trực tiếp')
    place=' – '.join(v for v in (event.get('camera_name'),event.get('camera_location')) if v)
    if place: lines.append('📍 '+place)
    lines.append('🕒 '+datetime.fromisoformat(event['created_at']).astimezone().strftime('%H:%M:%S ngày %d/%m/%Y'))
    lines.append(f"👤 Người #{event['track_id']} · độ tin cậy {event.get('confidence') or 0:.0%}")
    lines.append(f"⏱ Đã kéo dài {event['duration']:.1f} giây")
    lines.append('Mã vi phạm: '+event['id'])
    return '\n'.join(lines)

def telegram_photo(path,max_side=1280):
    """JPEG bytes no larger than Telegram displays; full-resolution evidence stays on disk."""
    import cv2
    raw=path.read_bytes()
    image=cv2.imread(str(path)) if len(raw)>300_000 else None
    scale=max_side/max(image.shape[:2]) if image is not None else 1
    if scale>=1: return raw
    ok,small=cv2.imencode('.jpg',cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,88])
    return small.tobytes() if ok else raw

class TelegramService:
    name='telegram'
    def __init__(self,root,metrics):
        self.root,self.metrics,self.last_sent=root,metrics,0
        self.http=None
        self.http_lock=threading.Lock()
    def client(self):
        # One client for all alerts: a new TLS setup per message costs about a second.
        with self.http_lock:
            if self.http is None: self.http=httpx.Client(timeout=httpx.Timeout(15,write=30),limits=httpx.Limits(keepalive_expiry=60))
            return self.http
    def close(self):
        with self.http_lock:
            if self.http: self.http.close(); self.http=None
    def configured(self): return bool(os.getenv('TELEGRAM_BOT_TOKEN') and os.getenv('TELEGRAM_CHAT_ID'))
    def request(self,method,data,files=None):
        # Never surface a request URL or response text: both may contain secrets.
        try:
            r=self.client().post(TELEGRAM_API+'/bot'+os.environ['TELEGRAM_BOT_TOKEN']+'/'+method,data=data,files=files)
            payload=r.json()
            if r.status_code==429: raise DeliveryError('Telegram: gửi quá nhanh, đang chờ để gửi lại',payload.get('parameters',{}).get('retry_after',30))
            if r.status_code!=200 or not payload.get('ok'): raise DeliveryError(telegram_error(r.status_code,payload.get('description','')))
            return payload['result']
        except DeliveryError: raise
        except Exception: raise DeliveryError('Telegram: không kết nối được, kiểm tra mạng Internet') from None
    def test(self):
        # getMe and getChat verify the token and the chat ID without sending a notification.
        bot=self.request('getMe',{})
        chat=self.request('getChat',{'chat_id':os.environ['TELEGRAM_CHAT_ID']})
        return {'status':'ONLINE','bot':'@'+bot.get('username',''),'chat':chat.get('title') or chat.get('first_name') or chat.get('username') or '',
                'chat_delivery_verified':False}
    def send_message(self,text): return self.request('sendMessage',{'chat_id':os.environ['TELEGRAM_CHAT_ID'],'text':text})
    def send(self,event):
        wait=max(0,1.1-(time.monotonic()-self.last_sent))
        if wait: time.sleep(wait)
        caption=telegram_caption(event)
        start=time.perf_counter_ns()
        path=event.get('evidence',{}).get('external')
        if path and (self.root/path).is_file():
            self.request('sendPhoto',{'chat_id':os.environ['TELEGRAM_CHAT_ID'],'caption':caption[:1024]},
                         files={'photo':('evidence.jpg',telegram_photo(self.root/path),'image/jpeg')})
        else: self.send_message(caption)  # an alert without its photo is better than no alert
        self.last_sent=time.monotonic()
        self.metrics.add(telegram_api_ms=(time.perf_counter_ns()-start)/1e6)

class MQTTService:
    name='mqtt'
    def __init__(self,root,metrics):
        self.metrics=metrics
        self.client=None
        self.connected=threading.Event()
        self.pending={}
        self.devices={}
        self.lock=threading.Lock()
    def configured(self): return bool(os.getenv('MQTT_HOST'))
    def connect(self):
        if self.client: return
        import paho.mqtt.client as mqtt
        self.client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,client_id='shsms-'+str(uuid4()),protocol=mqtt.MQTTv311)
        if os.getenv('MQTT_USERNAME'): self.client.username_pw_set(os.environ['MQTT_USERNAME'],os.getenv('MQTT_PASSWORD'))
        def on_connect(client,userdata,flags,reason,properties):
            if reason==0:
                self.connected.set()
                client.subscribe('helmet/devices/+/ack',1)
                client.subscribe('helmet/devices/+/heartbeat',1)
        def on_disconnect(*args): self.connected.clear()
        self.client.on_connect=on_connect
        self.client.on_disconnect=on_disconnect
        self.client.on_message=self.on_message
        self.client.connect_async(os.environ['MQTT_HOST'],int(os.getenv('MQTT_PORT',1883)),30)
        self.client.loop_start()
    def on_message(self,client,userdata,message):
        try:
            payload=json.loads(message.payload)
            device=message.topic.split('/')[2]
            with self.lock:
                if message.topic.endswith('/heartbeat'):
                    self.devices[device]={'last_seen':time.time(),'state':payload.get('state','UNKNOWN')}
                elif message.topic.endswith('/ack') and payload.get('executed') is True:
                    cid=payload.get('correlation_id')
                    pending=self.pending.get(cid)
                    if pending and pending['device']==device:
                        self.metrics.add(esp32_ack_ms=(time.perf_counter_ns()-pending['start'])/1e6)
                        pending['ack'].set()
        except Exception: pass
    def test(self):
        self.connect()
        if not self.connected.wait(5): raise DeliveryError('MQTT broker connection timeout')
        return {'status':'ONLINE','device_ack_verified':False}
    def publish(self,topic,payload):
        self.connect()
        if not self.connected.wait(5): raise DeliveryError('MQTT broker offline')
        start=time.perf_counter_ns()
        info=self.client.publish(topic,json.dumps(payload),qos=1,retain=False)
        info.wait_for_publish(timeout=5)
        if not info.is_published(): raise DeliveryError('MQTT publish timeout')
        self.metrics.add(mqtt_publish_ms=(time.perf_counter_ns()-start)/1e6)
    def send(self,event):
        device=os.getenv('MQTT_DEVICE_ID','esp32-01')
        self.publish('helmet/violations/events',event)
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(event['created_at'])).total_seconds()
        # Persisted historical events remain telemetry, never fresh physical commands.
        if event.get('reason') or age>5 or age < -2: return
        cid=str(uuid4())
        ack=threading.Event()
        with self.lock: self.pending[cid]={'device':device,'start':time.perf_counter_ns(),'ack':ack}
        try:
            self.publish(f'helmet/devices/{device}/command',{'correlation_id':cid,'event_id':event['id'],
                'state':'VIOLATION','expires_at':time.time()+5,'issued_at':time.time()})
            if not ack.wait(5): raise DeliveryError('ESP32 execution ACK timeout (broker acceptance is insufficient)')
        finally:
            with self.lock: self.pending.pop(cid,None)
    def status(self):
        with self.lock:
            return {k:dict(v,online=self.connected.is_set() and v['state']!='OFFLINE' and time.time()-v['last_seen']<15) for k,v in self.devices.items()}
    def update_monitor_status(self,status,metrics):
        people=status.get('people',[])
        current='UNKNOWN'
        if status.get('state')=='RUNNING' and status.get('capture_state')=='CONNECTED':
            if any(p.get('violation_state') in {'CONFIRMED_VIOLATION','ACTIVE_VIOLATION'} for p in people): current='VIOLATION'
            elif people and all(p['status']=='CORRECT' for p in people): current='SAFE'
        camera=status.get('camera_id')
        if camera: self.publish(f'helmet/cameras/{camera}/status',{'state':status.get('capture_state'),'session_id':status.get('session_id')})
        self.publish('helmet/system/metrics',metrics)
        device=os.getenv('MQTT_DEVICE_ID','esp32-01')
        # File simulation is never allowed to drive devices implicitly.
        self.publish(f'helmet/devices/{device}/command',{'correlation_id':str(uuid4()),'state':current,
                     'issued_at':time.time(),'expires_at':time.time()+5})
    def close(self):
        if self.client:
            self.client.disconnect(); self.client.loop_stop()

class DeliveryWorkers:
    def __init__(self,store,root,metrics,settings_getter,status_getter=None):
        self.store,self.metrics,self.settings_getter=store,metrics,settings_getter
        self.services={s.name:s for s in (SupabaseService(root,metrics),TelegramService(root,metrics),MQTTService(root,metrics))}
        self.stop=threading.Event()
        self.status_getter=status_getter
        self.last_status_publish=0
        self.threads=[]
        self.states={name:{'status':'NOT_CONFIGURED'} for name in self.services}
    def start(self):
        for name in self.services:
            t=threading.Thread(target=self.run,args=(name,),name='delivery-'+name,daemon=True)
            t.start(); self.threads.append(t)
    def run(self,name):
        service=self.services[name]
        while not self.stop.is_set():
            settings=self.settings_getter()
            if not getattr(settings,name+'_enabled') or not service.configured():
                self.states[name]={'status':'DISABLED' if service.configured() else 'NOT_CONFIGURED'}
                self.stop.wait(.5); continue
            claimed=self.store.claim(name)
            if not claimed:
                if name=='mqtt' and self.status_getter and time.monotonic()-self.last_status_publish>2:
                    self.last_status_publish=time.monotonic()
                    status=self.status_getter()
                    if status.get('mode')=='LIVE' or settings.external_simulation:
                        try:
                            service.update_monitor_status(status,self.metrics.resources)
                            self.states[name]={'status':'ONLINE'}
                        except Exception:
                            self.states[name]={'status':'OFFLINE','error':'MQTT status publish failed'}
                self.states[name].setdefault('status','CONFIGURED')
                if self.states[name]['status'] in {'DISABLED','NOT_CONFIGURED'}: self.states[name]={'status':'CONFIGURED'}
                self.stop.wait(.5); continue
            event,attempt=claimed
            # Check simulation authorization again at delivery time.
            if event['mode']!='LIVE' and not settings.external_simulation:
                self.store.delivered(event['id'],name,False,8,'Simulation delivery disabled')
                continue
            try:
                service.send(event)
                self.store.delivered(event['id'],name,True,attempt,revision=event.get('revision',1))
                self.states[name]={'status':'ONLINE','last_success':time.time()}
            except Exception as exc:
                # DeliveryError messages are written here without secrets; other exceptions may embed URLs.
                safe_error=str(exc) if isinstance(exc,DeliveryError) else f'{name} delivery failed ({type(exc).__name__})'
                self.store.delivered(event['id'],name,False,attempt,safe_error,getattr(exc,'retry_after',None))
                self.states[name]={'status':'OFFLINE','error':safe_error}
                self.store.log('WARNING',safe_error)
    def close(self):
        self.stop.set()
        for t in self.threads: t.join(35)
        self.services['mqtt'].close()
        if hasattr(self.services['telegram'],'close'): self.services['telegram'].close()
        if any(t.is_alive() for t in self.threads): raise RuntimeError('Delivery worker failed to stop')
