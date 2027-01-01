// What the operator should know when the video source is not delivering live frames.
type Monitor={state?:string;capture_state?:string|null}|null|undefined

export function sourceHint(monitor:Monitor):string|null{
  if(!monitor||!['RUNNING','PAUSED'].includes(monitor.state||''))return null
  if(monitor.capture_state==='DISCONNECTED')return 'Mất kết nối camera; hệ thống đang tự kết nối lại.'
  if(monitor.capture_state==='SUSPECTED_FROZEN')return 'Hình từ camera không thay đổi hơn 10 giây (có thể bị đứng); AI tạm bỏ qua các khung hình giống hệt nhau.'
  return null
}
