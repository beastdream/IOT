import {useRef} from 'react'
import {FolderOpen} from 'lucide-react'
import {Button} from './ui/button'

export function VideoPicker({disabled,onPick}:{disabled:boolean;onPick:(file:File)=>Promise<void>}){
  const input=useRef<HTMLInputElement>(null)
  return <>
    <input ref={input} type="file" accept=".mp4,.avi,.mkv,.mov" hidden aria-label="Chọn video demo từ máy"
      onChange={event=>{
        const file=event.currentTarget.files?.[0]
        event.currentTarget.value=''
        if(file)void onPick(file)
      }}/>
    <Button variant="outline" type="button" disabled={disabled} onClick={()=>input.current?.click()}>
      <FolderOpen size={18}/>Chọn video từ máy
    </Button>
  </>
}
