type PollOptions={
  session:()=>Promise<{authenticated:boolean;configured:boolean}>
  refresh:()=>Promise<void>
  onRequired:(configured:boolean)=>void
  onOffline:(error:unknown)=>void
  onConnected:()=>void
  interval?:number
}

// A missing/expired session stops polling. Network failures can retry without overlapping requests.
export function startSessionPolling(options:PollOptions){
  let stopped=false
  let authenticated=false
  let timer:ReturnType<typeof setTimeout>|undefined
  async function tick(){
    try{
      if(!authenticated){
        const session=await options.session()
        if(stopped)return
        if(!session.authenticated){options.onRequired(session.configured);return}
        authenticated=true
      }
      await options.refresh()
      if(stopped)return
      options.onConnected()
    }catch(error){
      if(stopped)return
      if(typeof error==='object'&&error!==null&&'status' in error&&error.status===401){options.onRequired(true);return}
      authenticated=false
      options.onOffline(error)
    }
    if(!stopped)timer=setTimeout(tick,options.interval??1500)
  }
  void tick()
  return ()=>{stopped=true;clearTimeout(timer)}
}
