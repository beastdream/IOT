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

class SupabaseService:
    name='supabase'
    def __init__(self,root,metrics): self.root,self.metrics=root,metrics
    def configured(self): return bool(os.getenv('SUPABASE_URL') and os.getenv('SUPABASE_SERVICE_KEY'))
    def headers(self):
        key=os.getenv('SUPABASE_SERVICE_KEY','')
        return {'apikey':key,'Authorization':'Bearer '+key}
    def test(self):
        with httpx.Client(timeout=10) as client:
            r=client.get(os.environ['SUPABASE_URL'].rstrip('/')+'/rest/v1/violations?select=id&limit=1',headers=self.headers())
            r.raise_for_status()
        return {'status':'ONLINE'}
    def send(self,event):
        base=os.environ['SUPABASE_URL'].rstrip('/')
        bucket=os.getenv('SUPABASE_BUCKET','helmet-evidence')
        evidence=event.get('evidence',{})
        path=evidence.get('external')
        with httpx.Client(timeout=15) as client:
            if path:
                start=time.perf_counter_ns()
                result=client.post(base+'/storage/v1/object/'+quote(bucket)+'/'+quote(path,safe='/'),
                    headers={**self.headers(),'Content-Type':'image/jpeg','x-upsert':'true'},content=(self.root/path).read_bytes())
                result.raise_for_status()
                self.metrics.add(supabase_upload_ms=(time.perf_counter_ns()-start)/1e6)
            # Parent records are upserted first to preserve FK integrity.
            camera={'id':event['camera_id'],'name':event.get('camera_name','Camera'),'location':event.get('camera_location','')}
            session={'id':event['session_id'],'camera_id':event['camera_id'],'mode':event['mode']}
            for table,payload in [('cameras',camera),('monitoring_sessions',session),('violations',{
                'id':event['id'],'camera_id':event['camera_id'],'session_id':event['session_id'],
                'track_id':event['track_id'],'violation_type':event['violation_type'],'mode':event['mode'],
                'created_at':event['created_at'],'duration':event['duration'],'acknowledged':event.get('acknowledged',False),
                'false_alarm':event.get('false_alarm',False),'metadata':event})]:
                start=time.perf_counter_ns()
                r=client.post(base+'/rest/v1/'+table+'?on_conflict=id',headers={**self.headers(),'Prefer':'resolution=merge-duplicates'},json=payload)
                r.raise_for_status()
                self.metrics.add(supabase_database_ms=(time.perf_counter_ns()-start)/1e6)
            if path:
                r=client.post(base+'/rest/v1/violation_evidence?on_conflict=violation_id,kind',headers={**self.headers(),'Prefer':'resolution=merge-duplicates'},
                              json={'violation_id':event['id'],'kind':'external','storage_path':path})
                r.raise_for_status()

    def signed_url(self,path):
        base=os.environ['SUPABASE_URL'].rstrip('/')
        with httpx.Client(timeout=10) as c:
            r=c.post(base+'/storage/v1/object/sign/'+quote(os.getenv('SUPABASE_BUCKET','helmet-evidence'))+'/'+quote(path,safe='/'),
                     headers=self.headers(),json={'expiresIn':300})
            r.raise_for_status()
            return base+'/storage/v1'+r.json()['signedURL']

    def purge(self,event):
        base=os.environ['SUPABASE_URL'].rstrip('/')
        path=event.get('evidence',{}).get('external')
        with httpx.Client(timeout=15) as client:
            if path:
                r=client.request('DELETE',base+'/storage/v1/object/'+quote(os.getenv('SUPABASE_BUCKET','helmet-evidence')),
                    headers=self.headers(),json={'prefixes':[path]})
                r.raise_for_status()
            r=client.delete(base+'/rest/v1/violations',headers=self.headers(),params={'id':'eq.'+event['id']})
            r.raise_for_status()

class TelegramService:
    name='telegram'
    def __init__(self,root,metrics): self.root,self.metrics,self.last_sent=root,metrics,0
    def configured(self): return bool(os.getenv('TELEGRAM_BOT_TOKEN') and os.getenv('TELEGRAM_CHAT_ID'))
    def request(self,method,data,files=None):
        # Never surface a request URL or response text: both may contain secrets.
        try:
            with httpx.Client(timeout=15) as c:
                r=c.post('https://api.telegram.org/bot'+os.environ['TELEGRAM_BOT_TOKEN']+'/'+method,data=data,files=files)
            payload=r.json()
            if r.status_code==429: raise DeliveryError('Telegram rate limited',payload.get('parameters',{}).get('retry_after',30))
            if r.status_code!=200 or not payload.get('ok'): raise DeliveryError('Telegram API rejected request')
            return payload['result']
        except DeliveryError: raise
        except Exception: raise DeliveryError('Telegram connection failed') from None
    def test(self):
        # getMe verifies credentials without sending a notification.
        self.request('getMe',{})
        return {'status':'ONLINE','chat_delivery_verified':False}
    def send_message(self,text): return self.request('sendMessage',{'chat_id':os.environ['TELEGRAM_CHAT_ID'],'text':text})
    def send(self,event):
        wait=max(0,1.1-(time.monotonic()-self.last_sent))
        if wait: time.sleep(wait)
        caption=(f"SHSMS {event['mode']} | {event['violation_type']}\nEvent: {event['id']}\n"
            f"Camera: {event.get('camera_name','')} | {event.get('camera_location','')}\n"
            f"Track: {event['track_id']} | confidence: {event.get('confidence',0):.2f}\n"
            f"UTC: {event['created_at']} | duration: {event['duration']:.2f}s\n"
            f"AI: {event.get('ai_latency_ms',0):.2f}ms | FPS: {event.get('processing_fps',0):.1f}")
        start=time.perf_counter_ns()
        path=event.get('evidence',{}).get('external')
        if path:
            with (self.root/path).open('rb') as image:
                self.request('sendPhoto',{'chat_id':os.environ['TELEGRAM_CHAT_ID'],'caption':caption[:1024]},files={'photo':('evidence.jpg',image,'image/jpeg')})
        else: self.send_message(caption)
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
                safe_error=f'{name} delivery failed ({type(exc).__name__})'
                self.store.delivered(event['id'],name,False,attempt,safe_error,getattr(exc,'retry_after',None))
                self.states[name]={'status':'OFFLINE','error':safe_error}
                self.store.log('WARNING',safe_error)
    def close(self):
        self.stop.set()
        for t in self.threads: t.join(35)
        self.services['mqtt'].close()
        if any(t.is_alive() for t in self.threads): raise RuntimeError('Delivery worker failed to stop')
