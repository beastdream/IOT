import {useEffect,useState} from 'react'
import {createPortal} from 'react-dom'
import {CircleAlert,X} from 'lucide-react'

export function ErrorPopup({message,onDismiss}:{message:string;onDismiss:()=>void}){
  const [host,setHost]=useState(()=>document.fullscreenElement??document.body)
  useEffect(()=>{
    const updateHost=()=>setHost(document.fullscreenElement??document.body)
    document.addEventListener('fullscreenchange',updateHost)
    return()=>document.removeEventListener('fullscreenchange',updateHost)
  },[])
  useEffect(()=>{
    if(!message)return
    const timer=window.setTimeout(onDismiss,8000)
    return()=>window.clearTimeout(timer)
  },[message,onDismiss])

  if(!message)return null
  return createPortal(
    <div className="error-popup" role="alert">
      <CircleAlert size={19} aria-hidden="true"/>
      <span>{message}</span>
      <button type="button" aria-label="Đóng thông báo lỗi" onClick={onDismiss}><X size={17}/></button>
    </div>,
    host
  )
}
