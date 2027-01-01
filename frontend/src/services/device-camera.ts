import {api,postBytes,ApiError} from './api'

export type Facing='environment'|'user'
export type Source='camera'|'screen'
export type DeviceCameraState={on:boolean;starting:boolean;source:Source;facing:Facing;sent:number;interval:number|null;message:string;stream:MediaStream|null}

const MAX_SIDE=960        // the model sees 640x640; about 50 KB a frame on a phone
const MIN_INTERVAL_MS=200 // at most 5 frames a second, so mobile data lasts
const MAX_IN_FLIGHT=2     // overlap uploads: a round trip to a far server can take longer than the interval
const CAMERA_NAMES:Record<Source,string>={camera:'Camera thiết bị',screen:'Màn hình chia sẻ'}

// Browsers slow a page's own timers to once a second, later once a minute, while another window covers it.
// That is normal when sharing a window; a worker's timers keep their pace.
let clock:Worker|null=null
const waiting=new Map<number,()=>void>()
let ticket=0
function sleep(ms:number){
  if(!clock){
    clock=new Worker(URL.createObjectURL(new Blob(['onmessage=e=>setTimeout(()=>postMessage(e.data.id),e.data.ms)'],{type:'text/javascript'})))
    clock.onmessage=event=>{waiting.get(event.data)?.(); waiting.delete(event.data)}
  }
  return new Promise<void>(resolve=>{waiting.set(++ticket,resolve); clock!.postMessage({id:ticket,ms})})
}

export function cameraError(error:unknown,source:Source='camera'){
  const name=error instanceof DOMException?error.name:''
  if(source==='screen'&&name==='NotAllowedError')return 'Chưa chia sẻ: bạn đã hủy hoặc trình duyệt chặn chia sẻ màn hình.'
  if(source==='screen'&&name==='NotSupportedError')return 'Trình duyệt này không hỗ trợ chia sẻ màn hình (ví dụ khung web trong VS Code). Hãy mở trang bằng Chrome hoặc Edge.'
  if(source==='screen'&&name==='NotReadableError')return 'Không lấy được hình từ cửa sổ đó. Mở lại cửa sổ rồi chia sẻ lần nữa.'
  if(name==='NotAllowedError')return 'Bạn đã chặn quyền camera. Cho phép camera cho trang này trong cài đặt trình duyệt rồi thử lại.'
  if(name==='NotFoundError'||name==='OverconstrainedError')return 'Không tìm thấy camera trên thiết bị này.'
  if(name==='NotReadableError')return 'Camera đang được ứng dụng khác dùng. Đóng ứng dụng đó rồi thử lại.'
  return error instanceof Error?error.message:String(error)
}

/**
 * Sends this device's camera (phone or laptop), or a shared window such as a mirrored camera app, to the server, which runs detection and alerts as for any camera.
 * It lives outside React: leaving Live Monitoring, or the sign-in screen shown during a brief disconnect,
 * must not turn the camera off mid-session.
 */
class DeviceCamera{
  private state:DeviceCameraState={on:false,starting:false,source:'camera',facing:'environment',sent:0,interval:null,message:'',stream:null}
  private listeners=new Set<()=>void>()
  private session=''
  private wait=500
  private video:HTMLVideoElement|null=null
  private wakeLock:{release?:()=>Promise<void>}|null=null
  onStopped:()=>void=()=>{}

  subscribe=(listener:()=>void)=>{this.listeners.add(listener);return()=>{this.listeners.delete(listener)}}
  snapshot=()=>this.state
  get supported(){return window.isSecureContext&&!!navigator.mediaDevices?.getUserMedia}
  get canShareScreen(){return window.isSecureContext&&!!navigator.mediaDevices?.getDisplayMedia} // computers only

  private set(patch:Partial<DeviceCameraState>){this.state={...this.state,...patch};this.listeners.forEach(listener=>listener())}

  private captureVideo(){
    // Frames are drawn from an element that always stays in the page (a hidden one may stop updating on iPhone).
    if(!this.video){
      const video=document.createElement('video')
      video.muted=true; video.playsInline=true; video.setAttribute('playsinline',''); video.setAttribute('aria-hidden','true')
      video.style.cssText='position:fixed;left:0;bottom:0;width:2px;height:2px;opacity:.01;pointer-events:none'
      document.body.appendChild(video); this.video=video
    }
    return this.video
  }

  private async open(source:Source,facing:Facing){
    const stream=source==='screen'
      ?await navigator.mediaDevices.getDisplayMedia({audio:false,video:{displaySurface:'window',frameRate:{ideal:10}}})
      :await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{ideal:1280},height:{ideal:720}}})
    this.state.stream?.getTracks().forEach(track=>track.stop())
    stream.getVideoTracks()[0]?.addEventListener('ended',()=>{if(this.state.stream===stream)void this.stop().then(()=>this.set({message:source==='screen'?'Đã dừng chia sẻ màn hình.':'Camera đã bị tắt.'}))})
    const video=this.captureVideo(); video.srcObject=stream; await video.play().catch(()=>{})
    this.set({stream,source,facing})
  }

  private release(){
    this.session=''
    this.state.stream?.getTracks().forEach(track=>track.stop())
    if(this.video)this.video.srcObject=null
    void this.wakeLock?.release?.().catch(()=>{}); this.wakeLock=null
    this.set({on:false,stream:null})
  }

  async start(source:Source,onStarted:(cameraId:string)=>Promise<void>){
    if(this.state.on||this.state.starting)return
    this.set({message:'',starting:true})
    try{
      await this.open(source,this.state.facing) // first, while the tap still counts as a user gesture (needed on iPhone)
      const cameras=await api<{id:string;kind:string;name:string}[]>('/cameras'),name=CAMERA_NAMES[source] // alerts show this name
      const camera=cameras.find(c=>c.kind==='browser'&&c.name===name)??await api<{id:string}>('/cameras','POST',{name,location:'',kind:'browser',source:'browser'})
      const status=await api<{session_id:string}>('/monitor/start','POST',{camera_id:camera.id,mode:'realtime'})
      this.session=status.session_id; this.wait=500
      this.set({on:true,sent:0,interval:null})
      this.wakeLock=await (navigator as any).wakeLock?.request('screen').catch(()=>null) // keep a phone's screen awake
      void this.loop(status.session_id)
      await onStarted(camera.id)
    }catch(error){
      this.release(); this.set({message:cameraError(error,source)})
    }finally{this.set({starting:false})}
  }

  async stop(){
    const ours=this.session!==''
    this.release()
    if(ours){try{await api('/monitor/stop','POST')}catch(error){this.set({message:cameraError(error)})}}
    this.onStopped()
  }

  async flip(){
    try{await this.open('camera',this.state.facing==='environment'?'user':'environment')}catch(error){this.set({message:cameraError(error)})}
  }

  private async loop(id:string){
    const canvas=document.createElement('canvas'),context=canvas.getContext('2d')
    let inFlight=0
    while(this.session===id){
      const began=performance.now(),video=this.video
      if(inFlight<MAX_IN_FLIGHT&&video&&context&&video.videoWidth){
        const scale=Math.min(1,MAX_SIDE/Math.max(video.videoWidth,video.videoHeight))
        canvas.width=Math.round(video.videoWidth*scale); canvas.height=Math.round(video.videoHeight*scale)
        context.drawImage(video,0,0,canvas.width,canvas.height)
        // toBlob waits for idle time, which a page covered by another window gets only about once a second.
        const image=document.hidden
          ?await (await fetch(canvas.toDataURL('image/jpeg',.75))).blob()
          :await new Promise<Blob|null>(resolve=>canvas.toBlob(resolve,'image/jpeg',.75))
        if(image&&this.session===id){inFlight++; void this.send(id,image).finally(()=>{inFlight--})}
      }
      await sleep(Math.max(0,this.wait-(performance.now()-began)))
    }
  }

  private async send(id:string,image:Blob){
    try{
      const answer=await postBytes<{monitoring:boolean;interval_ms:number}>('/browser-camera/frame?session='+encodeURIComponent(id),image)
      if(this.session!==id)return
      if(!answer.monitoring){
        this.release(); this.set({message:'Phiên giám sát đã dừng (bấm Stop hoặc đã chuyển sang nguồn/thiết bị khác).'}); this.onStopped(); return
      }
      this.wait=Math.max(MIN_INTERVAL_MS,answer.interval_ms)
      this.set({sent:this.state.sent+1,interval:this.wait,message:''})
    }catch(error){
      if(this.session!==id)return
      if(error instanceof ApiError&&error.status===401){this.release(); this.set({message:'Phiên đăng nhập đã hết hạn. Đăng nhập lại rồi bật camera.'}); return}
      this.wait=2000; this.set({message:'Mất kết nối tới máy chủ, đang thử lại…'})
    }
  }
}

export const deviceCamera=new DeviceCamera()
