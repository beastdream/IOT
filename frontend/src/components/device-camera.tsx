import {useEffect,useRef,useSyncExternalStore} from 'react'
import {Smartphone,SwitchCamera,Square} from 'lucide-react'
import {Button} from './ui/button'
import {deviceCamera} from '../services/device-camera'

export function DeviceCamera({floating,disabled,onStarted,onStopped,onError}:{floating:boolean;disabled:boolean;onError:(message:string)=>void;onStarted:(cameraId:string)=>Promise<void>;onStopped:()=>void}){
  const state=useSyncExternalStore(deviceCamera.subscribe,deviceCamera.snapshot)
  const preview=useRef<HTMLVideoElement>(null)
  useEffect(()=>{deviceCamera.onStopped=onStopped},[onStopped])
  useEffect(()=>{
    const video=preview.current
    if(video&&video.srcObject!==state.stream){video.srcObject=state.stream; if(state.stream)void video.play().catch(()=>{})}
  },[state.stream])
  const start=()=>{
    if(!deviceCamera.supported){
      onError('Mở trang bằng HTTPS hoặc localhost để dùng camera thiết bị.')
      return
    }
    void deviceCamera.start(onStarted)
  }
  if(floating&&!state.on)return null

  const controls=<>
    {!state.on&&<Button type="button" disabled={disabled||state.starting} onClick={start}><Smartphone size={16}/>{state.starting?'Đang mở…':'Bật camera thiết bị'}</Button>}
    {state.on&&<Button type="button" variant="outline" className="flip" title={state.facing==='environment'?'Chuyển sang camera trước':'Chuyển sang camera sau'} onClick={()=>void deviceCamera.flip()}><SwitchCamera size={16}/>Đổi camera</Button>}
    {state.on&&<Button type="button" variant="destructive" onClick={()=>void deviceCamera.stop()}><Square size={16}/>Tắt camera</Button>}
    <div className="device-camera-live" hidden={!state.on&&!state.starting}>
      <video ref={preview} playsInline muted autoPlay aria-label="Xem trước camera thiết bị"/>
      <span className="muted">Đã gửi {state.sent} ảnh{state.interval!==null&&` · Mục tiêu ${Math.round(state.interval)} ms/ảnh`}</span>
    </div>
  </>
  return floating?<section className="panel device-camera floating">{controls}</section>:controls
}
