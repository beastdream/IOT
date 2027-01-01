import {useEffect,useRef,useSyncExternalStore} from 'react'
import {MonitorUp,Smartphone,SwitchCamera,Square} from 'lucide-react'
import {Button} from './ui/button'
import {deviceCamera} from '../services/device-camera'

/** Live Monitoring panel for the camera of the device that has the dashboard open. */
export function DeviceCamera({hidden,disabled,onStarted,onStopped}:{hidden:boolean;disabled:boolean;onStarted:(cameraId:string)=>Promise<void>;onStopped:()=>void}){
  const state=useSyncExternalStore(deviceCamera.subscribe,deviceCamera.snapshot)
  const preview=useRef<HTMLVideoElement>(null)
  useEffect(()=>{deviceCamera.onStopped=onStopped},[onStopped])
  useEffect(()=>{
    const video=preview.current
    if(video&&video.srcObject!==state.stream){video.srcObject=state.stream; if(state.stream)void video.play().catch(()=>{})}
  },[state.stream])
  const supported=deviceCamera.supported,sharing=state.source==='screen'
  const floating=hidden&&state.on // left Live Monitoring with the camera on: a small preview stays in the corner
  return <section className={'panel device-camera'+(floating?' floating':'')} hidden={hidden&&!state.on}>
    <div className="device-camera-row">
      <div className="device-camera-text">
        <h2>Camera của thiết bị này</h2>
        <p>Dùng camera điện thoại hoặc laptop đang mở trang này: ảnh được gửi lên máy chủ để nhận diện và cảnh báo, kết quả hiện ở khung video bên dưới.</p>
        {deviceCamera.canShareScreen&&<p>Camera chỉ xem được trong app (như Yoosee): chiếu màn hình điện thoại lên máy tính, bấm <strong>Chia sẻ màn hình</strong> rồi chọn cửa sổ đang chiếu.</p>}
      </div>
      <div className="device-camera-actions">
        {!state.on&&<Button type="button" disabled={!supported||disabled||state.starting} onClick={()=>void deviceCamera.start('camera',onStarted)}><Smartphone size={16}/>{state.starting?'Đang mở…':'Bật camera thiết bị'}</Button>}
        {!state.on&&deviceCamera.canShareScreen&&<Button type="button" variant="outline" disabled={disabled||state.starting} onClick={()=>void deviceCamera.start('screen',onStarted)}><MonitorUp size={16}/>Chia sẻ màn hình</Button>}
        {state.on&&!sharing&&<Button type="button" variant="outline" className="flip" title={state.facing==='environment'?'Chuyển sang camera trước':'Chuyển sang camera sau'} onClick={()=>void deviceCamera.flip()}><SwitchCamera size={16}/>Đổi camera</Button>}
        {state.on&&<Button type="button" variant="destructive" onClick={()=>void deviceCamera.stop()}><Square size={15}/>{sharing?'Dừng chia sẻ':'Tắt camera'}</Button>}
      </div>
    </div>
    <div className="device-camera-live" hidden={!state.on&&!state.starting}>
      <video ref={preview} playsInline muted autoPlay aria-label={sharing?'Xem trước màn hình chia sẻ':'Xem trước camera thiết bị'}/>
      <span className="muted">Đã gửi {state.sent} ảnh{state.interval!==null&&` · khoảng ${(state.interval/1000).toFixed(1)} s/ảnh`}{sharing&&'. Đừng thu nhỏ cửa sổ đang chia sẻ, nếu không hình sẽ đứng lại.'}</span>
    </div>
    {!supported&&<p className="warning">Trình duyệt chỉ cho dùng camera trên trang HTTPS (ví dụ trang trên Render) hoặc localhost. Trang này đang mở qua http nên không bật được camera.</p>}
    {state.message&&<p className="bad">{state.message}</p>}
  </section>
}
