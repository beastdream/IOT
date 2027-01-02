import {useEffect,useRef,useState} from 'react'
import {Camera,Maximize,Minimize,ZoomIn,ZoomOut,RotateCcw} from 'lucide-react'
import {clampPan,fitVideo,nextZoom} from '../services/video-view'
import {mediaUrl} from '../services/api'
import './video-monitor.css'

type Props={
  name?:string;mode?:string;active:boolean;completed:boolean;sessionId?:string;aspectRatio?:number
  sourceFps?:number;processingFps?:number;onError:(message:string)=>void
}

function formatFps(value?:number){
  return typeof value==='number'&&Number.isFinite(value)?value.toFixed(1):'—'
}

export function VideoMonitor({name,mode,active,completed,sessionId,aspectRatio=16/9,sourceFps,processingFps,onError}:Props){
  const shell=useRef<HTMLDivElement>(null)
  const viewport=useRef<HTMLDivElement>(null)
  const drag=useRef<{id:number;x:number;y:number;panX:number;panY:number}|null>(null)
  const [fullscreen,setFullscreen]=useState(false)
  const [zoom,setZoom]=useState(1)
  const [pan,setPan]=useState({x:0,y:0})
  const [size,setSize]=useState({width:640,height:360})
  const [dragging,setDragging]=useState(false)
  const visible=active||completed
  const fitted=fitVideo(size,aspectRatio)
  const reset=()=>{setZoom(1);setPan({x:0,y:0})}

  useEffect(()=>{reset()},[sessionId])
  useEffect(()=>{
    const element=viewport.current
    if(!element)return
    const observer=new ResizeObserver(([entry])=>setSize({width:entry.contentRect.width,height:entry.contentRect.height}))
    observer.observe(element)
    return()=>observer.disconnect()
  },[])
  useEffect(()=>{setPan(previous=>clampPan(previous,size,fitted,zoom))},[size.width,size.height,fitted.width,fitted.height,zoom])
  useEffect(()=>{
    const changed=()=>setFullscreen(document.fullscreenElement===shell.current)
    document.addEventListener('fullscreenchange',changed)
    return()=>document.removeEventListener('fullscreenchange',changed)
  },[])
  async function toggleFullscreen(){
    try{
      if(document.fullscreenElement===shell.current)await document.exitFullscreen()
      else if(shell.current?.requestFullscreen)await shell.current.requestFullscreen()
      else onError('Trình duyệt không hỗ trợ toàn màn hình. Bạn vẫn có thể dùng nút + / −.')
    }catch{onError('Không mở được toàn màn hình. Hãy thử lại bằng nút ở thanh video.')}
  }
  function endDrag(event:React.PointerEvent<HTMLDivElement>){
    if(drag.current?.id!==event.pointerId)return
    drag.current=null;setDragging(false)
    if(event.currentTarget.hasPointerCapture(event.pointerId))event.currentTarget.releasePointerCapture(event.pointerId)
  }
  return <div ref={shell} className="video-shell monitor-player" tabIndex={0} aria-label="Video monitoring player"
    onKeyDown={event=>{
      if(event.target!==event.currentTarget)return
      if(['+','=','-','0','f','F'].includes(event.key))event.preventDefault()
      if(event.key==='+'||event.key==='=')setZoom(value=>nextZoom(value,1))
      if(event.key==='-')setZoom(value=>nextZoom(value,-1))
      if(event.key==='0')reset()
      if(event.key.toLowerCase()==='f')void toggleFullscreen()
    }}>
    <div className="video-top">
      <span><span className={'indicator '+(active?'online':'')}/>{name||'Select a video source'}</span>
      {fullscreen&&<div className="video-fps">
        <span>FPS nguồn <strong>{formatFps(visible?sourceFps:undefined)}</strong></span>
        <span>FPS xử lý <strong>{formatFps(visible?processingFps:undefined)}</strong></span>
      </div>}
      <span className="chip">{mode||'IDLE'}</span>
    </div>
    <div ref={viewport} className={'video-viewport '+(zoom>1&&visible?'can-pan ':'')+(dragging?'is-dragging':'')}
      onDoubleClick={()=>void toggleFullscreen()}
      onPointerDown={event=>{
        if(!visible||zoom<=1||event.button!==0)return
        event.currentTarget.setPointerCapture(event.pointerId)
        drag.current={id:event.pointerId,x:event.clientX,y:event.clientY,panX:pan.x,panY:pan.y};setDragging(true)
      }}
      onPointerMove={event=>{
        const start=drag.current
        if(!start||start.id!==event.pointerId)return
        setPan(clampPan({x:start.panX+event.clientX-start.x,y:start.panY+event.clientY-start.y},size,fitted,zoom))
      }} onPointerUp={endDrag} onPointerCancel={endDrag} onLostPointerCapture={()=>{drag.current=null;setDragging(false)}}>
      {visible?<img src={mediaUrl('/video/mjpeg')} alt="Live camera with AI annotations" draggable={false}
        onError={()=>onError('Không tải được hình ảnh giám sát. Hãy kiểm tra kết nối với máy chủ.')}
        style={{width:fitted.width,height:fitted.height,transform:`translate(-50%,-50%) translate(${pan.x}px,${pan.y}px) scale(${zoom})`}}/>:
        <div className="video-empty"><Camera size={48}/><h2>Monitoring is ready</h2><p>Select a camera or upload a video to begin.</p><small>File sources use simulation mode by default.</small></div>}
    </div>
    <div className="video-view-controls" role="toolbar" aria-label="Video view controls">
      <button type="button" aria-label="Thu nhỏ video" title="Thu nhỏ (-)" disabled={!visible||zoom<=.5} onClick={()=>setZoom(value=>nextZoom(value,-1))}><ZoomOut size={19}/></button>
      <output aria-live="polite">{Math.round(zoom*100)}%</output>
      <button type="button" aria-label="Phóng to video" title="Phóng to (+)" disabled={!visible||zoom>=4} onClick={()=>setZoom(value=>nextZoom(value,1))}><ZoomIn size={19}/></button>
      <button type="button" aria-label="Vừa khung video" title="Vừa khung (0)" disabled={!visible} onClick={reset}><RotateCcw size={18}/><span>Vừa khung</span></button>
      <span className="video-pan-hint">{zoom>1?'Kéo video để di chuyển':'Nhấp đúp để bật/tắt toàn màn hình'}</span>
      <button type="button" className="video-fullscreen-toggle" aria-label={fullscreen?'Thoát toàn màn hình':'Toàn màn hình'} title={fullscreen?'Thoát toàn màn hình (Esc)':'Toàn màn hình (F)'} onClick={()=>void toggleFullscreen()}>
        {fullscreen?<Minimize size={20}/>:<Maximize size={20}/>}<span>{fullscreen?'Thu về':'Toàn màn hình'}</span>
      </button>
    </div>
  </div>
}
