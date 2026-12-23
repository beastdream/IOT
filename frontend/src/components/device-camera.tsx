import {useEffect,useRef,useState} from 'react'
import {Smartphone,SwitchCamera,Square} from 'lucide-react'
import {Button} from './ui/button'
import {api} from '../services/api'

type Facing='environment'|'user'
const MAX_SIDE=1280 // the model sees 640x640; evidence photos keep a little more detail
const sleep=(ms:number)=>new Promise(resolve=>setTimeout(resolve,ms))

function cameraError(error:unknown){
  const name=error instanceof DOMException?error.name:''
  if(name==='NotAllowedError')return 'Bạn đã chặn quyền camera. Cho phép camera cho trang này trong cài đặt trình duyệt rồi thử lại.'
  if(name==='NotFoundError'||name==='OverconstrainedError')return 'Không tìm thấy camera trên thiết bị này.'
  if(name==='NotReadableError')return 'Camera đang được ứng dụng khác dùng. Đóng ứng dụng đó rồi thử lại.'
  return error instanceof Error?error.message:String(error)
}

/** Sends this device's camera (phone or laptop) to the server, which runs detection and alerts as for any camera. */
export function DeviceCamera({hidden,disabled,onStarted,onStopped}:{hidden:boolean;disabled:boolean;onStarted:(cameraId:string)=>Promise<void>;onStopped:()=>Promise<void>}){
  const video=useRef<HTMLVideoElement>(null),stream=useRef<MediaStream|null>(null),session=useRef(''),wakeLock=useRef<any>(null)
  const [on,setOn]=useState(false),[starting,setStarting]=useState(false),[facing,setFacing]=useState<Facing>('environment')
  const [sent,setSent]=useState(0),[interval,setFrameInterval]=useState<number|null>(null),[message,setMessage]=useState('')
  const supported=window.isSecureContext&&!!navigator.mediaDevices?.getUserMedia

  const release=()=>{
    session.current=''
    stream.current?.getTracks().forEach(track=>track.stop()); stream.current=null
    if(video.current)video.current.srcObject=null
    void wakeLock.current?.release?.().catch(()=>{}); wakeLock.current=null
    setOn(false)
  }
  useEffect(()=>release,[])

  const open=async(side:Facing)=>{
    const next=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:side},width:{ideal:1280},height:{ideal:720}}})
    stream.current?.getTracks().forEach(track=>track.stop())
    stream.current=next
    next.getVideoTracks()[0]?.addEventListener('ended',()=>{if(stream.current===next){release();setMessage('Camera đã bị tắt.')}})
    if(video.current){video.current.srcObject=next; await video.current.play().catch(()=>{})}
  }

  const send=async(id:string)=>{
    const canvas=document.createElement('canvas'),context=canvas.getContext('2d')
    let wait=500
    while(session.current===id){
      const began=performance.now(),v=video.current
      if(v&&context&&v.videoWidth){
        const scale=Math.min(1,MAX_SIDE/Math.max(v.videoWidth,v.videoHeight))
        canvas.width=Math.round(v.videoWidth*scale); canvas.height=Math.round(v.videoHeight*scale)
        context.drawImage(v,0,0,canvas.width,canvas.height)
        const image=await new Promise<Blob|null>(resolve=>canvas.toBlob(resolve,'image/jpeg',.8))
        if(image&&session.current===id){
          try{
            const response=await fetch('/api/browser-camera/frame?session='+encodeURIComponent(id),{method:'POST',credentials:'same-origin',headers:{'Content-Type':'image/jpeg'},body:image})
            if(response.status===401){window.dispatchEvent(new Event('shsms:unauthorized')); break}
            if(!response.ok)throw new Error('HTTP '+response.status)
            const answer=await response.json()
            if(session.current!==id)break
            if(!answer.monitoring){release(); setMessage('Phiên giám sát đã dừng (bấm Stop hoặc đã chuyển sang nguồn/thiết bị khác).'); void onStopped(); break}
            wait=answer.interval_ms; setFrameInterval(wait); setSent(n=>n+1); setMessage('')
          }catch{
            wait=2000; setMessage('Mất kết nối tới máy chủ, đang thử lại…')
          }
        }
      }
      await sleep(Math.max(0,wait-(performance.now()-began)))
    }
  }

  const start=async()=>{
    setMessage(''); setStarting(true)
    try{
      await open(facing) // first, while the tap still counts as a user gesture (needed on iPhone)
      const cameras=await api<{id:string;kind:string}[]>('/cameras')
      const camera=cameras.find(c=>c.kind==='browser')??await api<{id:string}>('/cameras','POST',{name:'Camera thiết bị',location:'',kind:'browser',source:'browser'})
      const status=await api<{session_id:string}>('/monitor/start','POST',{camera_id:camera.id,mode:'realtime'})
      session.current=status.session_id; setSent(0); setFrameInterval(null); setOn(true)
      wakeLock.current=await (navigator as any).wakeLock?.request('screen').catch(()=>null) // keep a phone's screen awake
      void send(status.session_id)
      await onStarted(camera.id)
    }catch(error){
      release(); setMessage(cameraError(error))
    }finally{setStarting(false)}
  }

  const stop=async()=>{
    const ours=session.current!==''
    release()
    if(ours){try{await api('/monitor/stop','POST')}catch(error){setMessage(cameraError(error))}}
    await onStopped()
  }

  const flip=async()=>{
    const side=facing==='environment'?'user':'environment'
    try{await open(side); setFacing(side)}catch(error){setMessage(cameraError(error))}
  }

  const floating=hidden&&on // left Live Monitoring with the camera on: a small preview stays in the corner
  return <section className={'panel device-camera'+(floating?' floating':'')} hidden={hidden&&!on}>
    <div className="device-camera-row">
      <div className="device-camera-text">
        <h2>Camera của thiết bị này</h2>
        <p>Dùng camera điện thoại hoặc laptop đang mở trang này: ảnh được gửi lên máy chủ để nhận diện và cảnh báo, kết quả hiện ở khung video bên dưới.</p>
      </div>
      <div className="device-camera-actions">
        {!on&&<Button type="button" disabled={!supported||disabled||starting} onClick={()=>void start()}><Smartphone size={16}/>{starting?'Đang mở camera…':'Bật camera thiết bị'}</Button>}
        {on&&<Button type="button" variant="outline" className="flip" title={facing==='environment'?'Chuyển sang camera trước':'Chuyển sang camera sau'} onClick={()=>void flip()}><SwitchCamera size={16}/>Đổi camera</Button>}
        {on&&<Button type="button" variant="destructive" onClick={()=>void stop()}><Square size={15}/>Tắt camera</Button>}
      </div>
    </div>
    <div className="device-camera-live" hidden={!on&&!starting}>
      <video ref={video} playsInline muted autoPlay aria-label="Xem trước camera thiết bị"/>
      <span className="muted">Đã gửi {sent} ảnh{interval!==null&&` · khoảng ${(interval/1000).toFixed(1)} s/ảnh (theo tốc độ xử lý của máy chủ)`}</span>
    </div>
    {!supported&&<p className="warning">Trình duyệt chỉ cho dùng camera trên trang HTTPS (ví dụ https://shsms.onrender.com) hoặc localhost. Trang này đang mở qua http nên không bật được camera.</p>}
    {message&&<p className="bad">{message}</p>}
  </section>
}
