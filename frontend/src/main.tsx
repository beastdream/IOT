import React,{useEffect,useState,useCallback,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity,Camera,ShieldCheck,LayoutDashboard,Radio,Settings as SettingsIcon,TriangleAlert,FlaskConical,ScrollText,Sun,Moon,Play,Pause,Square,RefreshCw,RotateCcw,Download,LogOut,User,PanelLeftOpen,PanelLeftClose} from 'lucide-react'
import {LineChart,Line,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid} from 'recharts'
import {Button} from './components/ui/button'
import {LoginPage} from './components/login-page'
import {VideoPicker} from './components/video-picker'
import {VideoMonitor} from './components/video-monitor'
import {DemoVideoNotice} from './components/demo-video-card'
import {LiveProcessingControls} from './components/live-processing-controls'
import {Pagination} from './components/pagination'
import {MetricDistribution} from './components/metric-distribution'
import {DeviceCamera} from './components/device-camera'
import {ErrorPopup} from './components/error-popup'
import {deviceCamera} from './services/device-camera'
import {TelegramAlerts} from './components/telegram-alerts'
import {api,authenticate,logout,mediaUrl,wsUrl,ApiError} from './services/api'
import {startSessionPolling} from './services/polling'
import {slicePage} from './services/pagination'
import {sourceHint} from './services/source-hint'
import './style.css'

const navigation=[['Overview',LayoutDashboard],['Live Monitoring',Radio],['Performance',Activity],['Violations',TriangleAlert],['Benchmark',FlaskConical],['Camera Management',Camera],['System Logs',ScrollText],['Settings',SettingsIcon]] as const
const DEFAULT_MONITOR_MODE='realtime'
const eventTime=new Intl.DateTimeFormat('en-GB',{
  timeZone:'Asia/Ho_Chi_Minh',day:'2-digit',month:'2-digit',year:'numeric',
  hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'
})
const fmt=(v:unknown,d=1)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(d):'N/A'
type CameraRecord={id:string;name:string;kind:string;source:string|number;location:string}
type PageResult<T>={items:T[];total:number;page:number;limit:number;total_pages?:number;has_prev?:boolean;has_next?:boolean}

function App(){
 const [page,setPage]=useState('Overview'),[dark,setDark]=useState(true),[connected,setConnected]=useState(false),[error,setError]=useState('')
 const [sidebarOpen,setSidebarOpen]=useState(false)
 const [authState,setAuthState]=useState<'checking'|'required'|'authenticated'|'offline'>('checking')
 const [authAttempt,setAuthAttempt]=useState(0)
 const [adminUser,setAdminUser]=useState('Admin')
 const [system,setSystem]=useState<any>(null),[metrics,setMetrics]=useState<any>(null),[cameras,setCameras]=useState<CameraRecord[]>([]),[selected,setSelected]=useState(''),[mode,setMode]=useState(DEFAULT_MONITOR_MODE),[settings,setSettings]=useState<any>(null),[models,setModels]=useState<any[]>([]),[busy,setBusy]=useState(false)
 const [events,setEvents]=useState<PageResult<any>>({items:[],total:0,page:1,limit:25}),[eventMode,setEventMode]=useState(''),[kind,setKind]=useState(''),[search,setSearch]=useState(''),[eventPage,setEventPage]=useState(1),[eventLimit,setEventLimit]=useState(25),[eventCamera,setEventCamera]=useState(''),[startDate,setStartDate]=useState(''),[endDate,setEndDate]=useState('')
 const [overviewPage,setOverviewPage]=useState(1),[overviewLimit,setOverviewLimit]=useState(10)
 const [bench,setBench]=useState<any>({items:[],total:0,page:1,limit:10}),[benchPage,setBenchPage]=useState(1),[benchLimit,setBenchLimit]=useState(10)
 const [logsData,setLogsData]=useState<PageResult<any>>({items:[],total:0,page:1,limit:25}),[logLevel,setLogLevel]=useState(''),[logSearch,setLogSearch]=useState(''),[logPage,setLogPage]=useState(1),[logLimit,setLogLimit]=useState(25)
 const [cameraPageData,setCameraPageData]=useState<PageResult<CameraRecord>>({items:[],total:0,page:1,limit:10}),[cameraPage,setCameraPage]=useState(1),[cameraLimit,setCameraLimit]=useState(10),[cameraSearch,setCameraSearch]=useState('')
 const [peoplePage,setPeoplePage]=useState(1),[peopleLimit,setPeopleLimit]=useState(10)
 const [cameraForm,setCameraForm]=useState({name:'',location:'',kind:'webcam',source:'0'}),[testResult,setTestResult]=useState<any>(null),[editor,setEditor]=useState('')
 const [detail,setDetail]=useState<any>(null)
 const [benchmarkSuite,setBenchmarkSuite]=useState(false)
 const [benchmarkProvider,setBenchmarkProvider]=useState('CUDAExecutionProvider')
 const [summary,setSummary]=useState<any>({total:0,history:[]})

 const dismissError=useCallback(()=>setError(''),[])
 const reportError=useCallback((cause:unknown)=>{
   if(cause instanceof ApiError&&cause.status===401)return
   if(cause instanceof TypeError&&/fetch|network|load failed/i.test(cause.message)){
     setError('Không thể kết nối tới máy chủ. Hãy kiểm tra kết nối mạng.')
     return
   }
   setError(cause instanceof Error?cause.message:String(cause))
 },[])
 const run=useCallback(async(action:()=>Promise<unknown>)=>{
   setBusy(true)
   try{await action()}catch(e){reportError(e)}finally{setBusy(false)}
 },[reportError])

 // Only announce newly reported faults, even when the server returns the same error on every poll.
 const previousIssues=useRef(new Set<string>())
 useEffect(()=>{
   const issues=[
     authState==='offline'?'Không thể kết nối tới máy chủ. Hãy kiểm tra kết nối mạng.':null,
     system?.monitor?.error,sourceHint(system?.monitor),system?.benchmark?.error,
     system?.services?.supabase?.error,system?.services?.telegram?.error
   ].filter((value):value is string=>typeof value==='string'&&value.length>0)
   const current=new Set(issues)
   const added=[...current].filter(message=>!previousIssues.current.has(message))
   previousIssues.current=current
   if(added.length)setError(added.join('\n'))
 },[authState,system])

 useEffect(()=>{
   let previous=deviceCamera.snapshot().message
   return deviceCamera.subscribe(()=>{
     const message=deviceCamera.snapshot().message
     if(message&&message!==previous)setError(message)
     previous=message
   })
 },[])

 const loadCameraPage=useCallback(async(p=cameraPage,l=cameraLimit,q=cameraSearch)=>{
   const params=new URLSearchParams({page:String(p),limit:String(l)})
   if(q.trim())params.set('search',q.trim())
   setCameraPageData(await api<PageResult<CameraRecord>>('/cameras?'+params))
 },[cameraPage,cameraLimit,cameraSearch])

 const refreshCameras=useCallback(async()=>{
   const list=await api<CameraRecord[]>('/cameras')
   setCameras(list)
   setSelected(previous=>previous||list[0]?.id||'')
   await loadCameraPage()
 },[loadCameraPage])

 const refresh=useCallback(async()=>{
   const sys=await api('/system/status')
   const [met,sum]=await Promise.all([api('/metrics'),api('/statistics/violations')])
   setSystem(sys);setMetrics(met);setSummary(sum)
 },[])

 useEffect(()=>{
   const stop=startSessionPolling({
     session:async()=>{
       const s=await api<{authenticated:boolean;configured:boolean;username?:string|null}>('/auth/session')
       if(s.username)setAdminUser(s.username)
       return s
     },
     refresh,
     onRequired:()=>{setConnected(false);setSystem(null);setAuthState('required')},
     onConnected:()=>{setConnected(true);setAuthState('authenticated')},
     onOffline:()=>{setConnected(false);setAuthState('offline')},
   })
   const unauthorized=()=>{
     stop();setConnected(false);setSystem(null);setAuthState('required')
     setError('Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.')
   }
   window.addEventListener('shsms:unauthorized',unauthorized)
   return()=>{stop();window.removeEventListener('shsms:unauthorized',unauthorized)}
 },[refresh,authAttempt])

 useEffect(()=>{if(!connected)return;void run(async()=>{await refreshCameras();const [s,m]=await Promise.all([api('/settings'),api('/models')]);setSettings(s);setEditor(JSON.stringify(s,null,2));setModels(m)})},[connected,run,refreshCameras])

 useEffect(()=>{if(!connected)return;const ws=new WebSocket(wsUrl('/ws/metrics'));ws.onmessage=e=>setMetrics(JSON.parse(e.data));return()=>ws.close()},[connected])

 const loadEvents=useCallback(async()=>{
   const activePage=page==='Overview'?overviewPage:eventPage
   const activeLimit=page==='Overview'?overviewLimit:eventLimit
   const mode=page==='Overview'&&!eventMode?'LIVE':eventMode
   const q=new URLSearchParams({mode,page:String(activePage),limit:String(activeLimit),kind,search,camera:eventCamera})
   if(startDate)q.set('start',new Date(startDate+'+07:00').toISOString())
   if(endDate)q.set('end',new Date(endDate+'+07:00').toISOString())
   setEvents(await api('/violations?'+q))
 },[page,overviewPage,overviewLimit,eventMode,eventPage,eventLimit,kind,search,eventCamera,startDate,endDate])

 useEffect(()=>{if(!connected||!['Overview','Violations'].includes(page))return;void run(loadEvents);const timer=setInterval(()=>{void loadEvents().catch(reportError)},4000);return()=>clearInterval(timer)},[page,connected,loadEvents,run,reportError])

 useEffect(()=>{
   if(!connected||page!=='Camera Management')return
   void loadCameraPage().catch(reportError)
 },[connected,page,loadCameraPage,reportError])

 const pendingSync=detail?.deliveries?.some((d:any)=>d.destination==='supabase'&&['PENDING','PROCESSING','RETRYING'].includes(d.state))
 useEffect(()=>{
   if(!connected||!detail?.id||!pendingSync)return
   const id=detail.id
   let cancelled=false
   const timer=setInterval(async()=>{
     try{
       const event=await api('/violations/'+id)
       if(!cancelled)setDetail((current:any)=>current?.id===id?event:current)
     }catch(e){if(!cancelled)reportError(e)}
   },2000)
   return()=>{cancelled=true;clearInterval(timer)}
 },[connected,detail?.id,pendingSync,reportError])

 const loadBenchmarks=useCallback(async()=>{
   const q=new URLSearchParams({page:String(benchPage),limit:String(benchLimit)})
   setBench(await api('/benchmark/results?'+q))
 },[benchPage,benchLimit])

 const loadLogs=useCallback(async()=>{
   const q=new URLSearchParams({page:String(logPage),limit:String(logLimit)})
   if(logLevel)q.set('level',logLevel)
   if(logSearch.trim())q.set('search',logSearch.trim())
   setLogsData(await api('/logs?'+q))
 },[logPage,logLimit,logLevel,logSearch])

 useEffect(()=>{
   if(!connected)return
   let timer:ReturnType<typeof setInterval>|undefined
   if(page==='Benchmark'){
     const load=()=>{void loadBenchmarks().catch(reportError)}
     load();timer=setInterval(load,2000)
   }
   if(page==='System Logs'){
     const load=()=>{void loadLogs().catch(reportError)}
     load();timer=setInterval(load,3000)
   }
   return()=>clearInterval(timer)
 },[page,connected,loadBenchmarks,loadLogs,reportError])

 const monitor=system?.monitor,people=monitor?.people||[],stats=metrics?.statistics||{},resources=metrics?.resources||{},history=metrics?.history||[],perfSummary=metrics?.summary||{}
 const inputFps=perfSummary.window_fps?.input_fps??stats.input_fps?.latest
 const processingFps=perfSummary.window_fps?.processing_fps??stats.processing_fps?.latest
 const sourceFps=perfSummary.source_fps??monitor?.source_info?.reported_fps??inputFps
 const breakdown=perfSummary.breakdown||[],bottleneck=perfSummary.bottleneck
 const active=['RUNNING','PAUSED'].includes(monitor?.state),camera=cameras.find(c=>c.id===selected)
 const pagedPeople=slicePage<any>(people,peoplePage,peopleLimit)
 const control=(command:string)=>run(async()=>{await api('/monitor/'+command,'POST',command==='start'?{camera_id:selected,mode:camera?.kind==='file'?mode:DEFAULT_MONITOR_MODE}:undefined);await refresh()})
 const canSync=!!settings?.supabase_enabled&&system?.services?.supabase?.status!=='NOT_CONFIGURED'
 const syncToSupabase=()=>run(async()=>{
   const id=detail.id
   await api('/violations/'+id+'/supabase','POST')
   const event=await api('/violations/'+id)
   setDetail((current:any)=>current?.id===id?event:current)
   await loadEvents()
 })
 const counts=['CORRECT','WRONG','NONE','UNKNOWN'].map(status=>people.filter((p:any)=>p.status===status).length)
 const chart=(keys:string[])=>history.length?<ResponsiveContainer width="100%" height={250}><LineChart data={history}><CartesianGrid strokeDasharray="3 3" stroke="var(--border)"/><XAxis dataKey="timestamp" tickFormatter={v=>new Date(v*1000).toLocaleTimeString()} minTickGap={60}/><YAxis/><Tooltip labelFormatter={v=>new Date(Number(v)*1000).toLocaleTimeString()}/>{keys.map((key,i)=><Line key={key} name={key.replaceAll('_',' ')} dataKey={key} stroke={['#32c8ad','#6e9fff','#ffb75d','#ef6e82'][i%4]} dot={false} isAnimationActive={false} connectNulls={false}/>)}</LineChart></ResponsiveContainer>:<div className="empty">No measurements yet</div>
 const save=()=>run(async()=>{
   let config
   try{config=JSON.parse(editor)}catch{throw new Error('Cấu hình JSON không hợp lệ. Kiểm tra lại cú pháp trước khi lưu.')}
   const result=await api('/settings','PUT',config)
   setSettings(result);setEditor(JSON.stringify(result,null,2))
 })
 useEffect(()=>{setTestResult(null)},[page])
 const testConnection=async(path:string,body?:unknown)=>{
   setTestResult(null)
   const result=await api<{connected?:boolean;message?:string;error?:string;status?:string}>(path,'POST',body)
   if(result.connected===false)throw new Error(result.message||'Không thể kết nối tới nguồn video. Kiểm tra lại camera hoặc đường dẫn.')
   if(result.status==='NOT_CONFIGURED')throw new Error('Dịch vụ chưa được cấu hình.')
   if(result.error||result.status==='OFFLINE')throw new Error(result.error||'Không thể kết nối tới dịch vụ.')
   setTestResult(result)
 }
 const updateProcessing=(patch:Record<string,unknown>)=>run(async()=>{
   if(!settings)throw new Error('Settings are still loading')
   const next=await api('/settings','PUT',{...settings,...patch})
   setSettings(next);setEditor(JSON.stringify(next,null,2))
 })
 const upload=async(file:File)=>{
   if(file.size>1024*1024*1024)throw new Error('Video demo tối đa 1 GiB.')
   const form=new FormData();form.append('file',file)
   const c=await api('/videos/upload','POST',form)
   await refreshCameras();setSelected(c.id);setMode(DEFAULT_MONITOR_MODE);setPage('Live Monitoring')
 }
 const pickDemo=(file:File)=>run(()=>upload(file))
 const exportJson=()=>{const blob=new Blob([JSON.stringify(bench,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='shsms-benchmark.json';a.click();URL.revokeObjectURL(url)}
 const handleLogin=async(username:string,password:string)=>{
   await run(async()=>{
     const res=await authenticate(username,password)
     dismissError()
     setAdminUser(res.username||username)
     setAuthState('checking')
     setAuthAttempt(v=>v+1)
   })
 }
 const handleLogout=async()=>{
   await run(async()=>{
     await logout()
     setConnected(false)
     setSystem(null)
     setAuthState('required')
     setAuthAttempt(v=>v+1)
   })
 }

 const popup=<ErrorPopup message={error} onDismiss={dismissError}/>
 if(!connected){
   return <>{popup}<LoginPage
     dark={dark}
     onToggleDark={()=>setDark(!dark)}
     authState={authState}
     busy={busy}
     onRetryConnection={()=>{setAuthState('checking');setAuthAttempt(v=>v+1)}}
     onSubmit={handleLogin}
   /></>
 }

 const cameraControls=<DeviceCamera
   onError={setError}
   floating={page!=='Live Monitoring'}
   disabled={busy||active&&cameras.find(c=>c.id===monitor?.camera_id)?.kind!=='browser'}
   onStarted={async id=>{setSelected(id);await refreshCameras();await refresh()}}
   onStopped={()=>void refresh().catch(reportError)}
 />

 const sidebarLabel=sidebarOpen?'Thu gọn thanh điều hướng':'Ghim thanh điều hướng mở rộng'
 return <div className={'app'+(dark?' dark':'')+(sidebarOpen?'':' sidebar-compact')}>
  {popup}
  <aside id="workspace-sidebar"><div className="brand"><div className="brand-icon"><ShieldCheck size={25}/></div><div><strong>SHSMS</strong><span>SAFETY OPERATIONS</span></div></div><div className="nav-label">WORKSPACE</div>
   <nav aria-label="Điều hướng chính">
    {navigation.map(([name,Icon])=><button key={name} aria-label={name} aria-current={page===name?'page':undefined}
      className={page===name?'selected':''} onClick={()=>setPage(name)}>
      <Icon size={19}/><span>{name}</span>
    </button>)}
  </nav>
   <div className="sidebar-bottom"><span className={'indicator '+(connected?'online':'')}/>Backend connected<small>Local monitoring · v0.1.0</small></div></aside>
  <main aria-label={page}><header>
    <div className="header-navigation">
      <button type="button" className="icon-button" aria-controls="workspace-sidebar" aria-pressed={sidebarOpen}
        aria-label={sidebarLabel} title={sidebarLabel} onClick={()=>setSidebarOpen(open=>!open)}>
        {sidebarOpen?<PanelLeftClose size={21}/>:<PanelLeftOpen size={21}/>}
      </button>
      <div className="breadcrumb">Safety operations <span>/</span> {page}</div>
    </div>
    <div className="header-right"><span className="chip">{monitor?.mode||'NO SESSION'}</span><span className="chip user-pill"><User size={14}/>{adminUser}</span><button className="icon-button" aria-label="Toggle color theme" onClick={()=>setDark(!dark)}>{dark?<Sun size={19}/>:<Moon size={19}/>}</button><Button variant="outline" className="logout-btn" disabled={busy} onClick={handleLogout}><LogOut size={15}/>Đăng xuất</Button></div></header>
  <div className="content">
  <>
  {page==='Overview'&&<><div className="stat-grid">{[['People tracked',people.length,'neutral'],['Wearing correctly',counts[0],'good'],['Worn incorrectly',counts[1],'warning'],['No helmet',counts[2],'bad'],['Unknown',counts[3],'neutral']].map(([label,value,tone])=><div className="stat-card" key={label}><span>{label}</span><strong className={String(tone)}>{value}</strong><small>Current processed frame</small></div>)}</div><div className="two-col"><section className="panel"><div className="panel-heading"><h2>Processing activity</h2><span className="muted">Sliding-window FPS</span></div>{chart(['input_fps','processing_fps','display_fps'])}</section><section className="panel"><h2>Connection health</h2><div className="health-row"><span>Video source</span><span>{monitor?.capture_state||'Not started'}</span></div>{Object.entries(system?.services||{}).map(([name,value]:any)=><div className="health-row" key={name}><span className="capitalize">{name}</span><span className="chip">{value.status}</span></div>)}<div className="health-row"><span>Live violation events</span><strong>{summary.total}</strong></div></section></div><section className="panel"><h2>Live violations by day (UTC)</h2>{summary.history.length?<ResponsiveContainer width="100%" height={220}><LineChart data={summary.history}><CartesianGrid strokeDasharray="3 3" stroke="var(--border)"/><XAxis dataKey="day"/><YAxis allowDecimals={false}/><Tooltip/><Line dataKey="NONE" stroke="#ef7584" dot={false}/><Line dataKey="WRONG" stroke="#e8ad53" dot={false}/></LineChart></ResponsiveContainer>:<div className="empty">No recorded live violations</div>}</section><section className="panel"><h2>Recent events · {eventMode||'LIVE'}</h2><EventTable events={events.items} onSelect={setDetail}/><Pagination total={events.total} page={overviewPage} limit={overviewLimit} pageSizes={[5,10,25]} label="events" onPageChange={setOverviewPage} onLimitChange={l=>{setOverviewLimit(l);setOverviewPage(1)}}/></section></>}
  {page!=='Live Monitoring'&&cameraControls}
  {page==='Live Monitoring'&&<>
   <section className="panel monitor-controls">
    <LiveProcessingControls settings={settings} models={models} disabled={busy||active}
      cameras={cameras} selected={selected} onSelect={setSelected}
      mode={camera?.kind==='file'?mode:undefined} onModeChange={setMode} onChange={updateProcessing}/>
    <div className="monitor-actions">
     <div className="monitor-transport">
      <Button disabled={busy||active||!selected||camera?.kind==='browser'} title={camera?.kind==='browser'?'Dùng nút "Bật camera thiết bị"':undefined} onClick={()=>control('start')}><Play size={16}/>Start</Button>
      <Button variant="outline" disabled={!active||busy} onClick={()=>control(monitor?.state==='PAUSED'?'resume':'pause')}>{monitor?.state==='PAUSED'?<><Play size={16}/>Resume</>:<><Pause size={16}/>Pause</>}</Button>
      <Button variant="destructive" disabled={busy||!active} onClick={()=>control('stop')}><Square size={16}/>Stop</Button>
      <Button variant="outline" disabled={!selected||busy||camera?.kind==='browser'} onClick={()=>control('start')}><RefreshCw size={16}/>Restart</Button>
      <Button variant="outline" disabled={!selected||busy||active} title="Đặt lại bộ đếm Track ID của nguồn này về #1" onClick={()=>run(async()=>{await api('/cameras/'+selected+'/reset-track-id','POST');await refresh()})}><RotateCcw size={16}/>Reset ID</Button>
     </div>
     <VideoPicker disabled={busy||active} onPick={pickDemo}/>
     {cameraControls}
    </div>
   </section>
   {camera?.kind==='file'&&<DemoVideoNotice name={camera.name} lossless={mode==='analysis'||mode==='playback'&&!settings?.playback_drop_frames}/>}
   <VideoMonitor onError={setError} name={camera?.name} mode={monitor?.mode} active={active}
     completed={monitor?.state==='COMPLETED'} sessionId={monitor?.session_id}
     sourceFps={sourceFps} processingFps={processingFps}
     aspectRatio={monitor?.source_info?.width&&monitor?.source_info?.height?monitor.source_info.width/monitor.source_info.height:16/9}/>
   <div className="stat-grid small">
    {[
      ['Input FPS',inputFps],
      ['Processing FPS',processingFps],
      ['Compute Capacity FPS',perfSummary.compute_capacity_fps],
      ['Pipeline Compute (ms)',stats.pipeline_compute_ms?.latest],
      ['Application E2E (ms)',stats.application_e2e_ms?.latest],
      ['Frame drop (%)',monitor?.queue?.frame_drop_rate!==undefined?monitor.queue.frame_drop_rate*100:null]
    ].map(([label,value])=><div className="stat-card" key={label}><span>{label}</span><strong>{fmt(value)}</strong></div>)}
   </div>
   <section className="panel"><h2>Tracked people</h2><div className="table-wrap"><table><thead><tr><th>Track</th><th>Status</th><th>State</th><th>Color</th><th>Helmet confidence</th><th>Association</th><th>Duration</th></tr></thead><tbody>{pagedPeople.items.map((p:any)=><tr key={p.track_id}><td>#{p.track_id}</td><td><Badge value={p.status}/></td><td><Badge value={p.violation_state||'UNKNOWN'}/></td><td>{p.color||'N/A'}</td><td>{fmt(p.helmet_confidence,2)}</td><td>{fmt(p.association_confidence,2)}</td><td>{fmt(p.violation_duration)}s</td></tr>)}</tbody></table>{!people.length&&<div className="empty">No active tracks</div>}</div>{people.length>0&&<Pagination total={people.length} page={pagedPeople.meta.page} limit={peopleLimit} label="tracks" onPageChange={setPeoplePage} onLimitChange={l=>{setPeopleLimit(l);setPeoplePage(1)}}/>}</section></>}
  {page==='Performance'&&<><div className="toolbar"><a className="button outline" href={mediaUrl('/metrics/export')}><Download size={16}/>Export CSV</a><Button variant="outline" disabled={busy} onClick={()=>run(async()=>{setMetrics(await api('/metrics/reset','POST'))})}><RefreshCw size={16}/>Reset metrics</Button>{bottleneck&&<span className="chip warning">Bottleneck: {bottleneck.stage.replaceAll('_',' ')} ({fmt(bottleneck.share_percent,1)}%)</span>}</div><div className="stat-grid">{[['Input FPS (window)',inputFps,'FPS'],['Processing FPS (window)',processingFps,'True sliding window'],['Session Avg FPS',perfSummary.session_fps?.processing_fps,'Excludes pause time'],['Compute Capacity FPS',perfSummary.compute_capacity_fps,'1000 / avg compute ms'],['Real-Time Factor',perfSummary.realtime_factor,'Processing / Source FPS']].map(([label,val,sub])=><div className="stat-card" key={String(label)}><span>{label}</span><strong>{label==='Real-Time Factor'?(typeof val==='number'?val.toFixed(2)+'x':'N/A'):fmt(val)}</strong><small>{sub}</small></div>)}</div><div className="stat-grid">{[['Pipeline Compute P95 (ms)',stats.pipeline_compute_ms?.p95,'Pure compute per frame'],['Application E2E P95 (ms)',stats.application_e2e_ms?.p95,'Receive to decision'],['Queue Wait P95 (ms)',stats.queue_wait_ms?.p95??stats.queue_ms?.p95,'Excludes pacing sleep'],['Compute Jitter (ms)',stats.pipeline_compute_ms?.jitter,'P95 − P50'],['Warm-up Excluded',perfSummary.warmup_excluded??0,'Initial cold frames']].map(([label,val,sub])=><div className="stat-card" key={String(label)}><span>{label}</span><strong>{label==='Warm-up Excluded'?String(val):fmt(val,2)}</strong><small>{sub}</small></div>)}</div><section className="panel"><div className="panel-heading"><h2>Latency stage breakdown</h2><span className="muted">Share of pipeline compute time (warm-up excluded)</span></div>{breakdown.length?<div className="breakdown-list">{breakdown.map((row:any)=><div className="breakdown-row" key={row.stage}><div className="breakdown-head"><span>{row.stage.replaceAll('_',' ')}{bottleneck?.stage===row.stage&&<span className="bottleneck-tag">Bottleneck</span>}</span><strong>{fmt(row.average_ms,2)} ms avg · {fmt(row.p95_ms,2)} ms P95 ({fmt(row.share_percent,1)}%)</strong></div><div className="breakdown-bar"><div className={'breakdown-fill'+(bottleneck?.stage===row.stage?' peak':'')} style={{width:`${Math.min(100,Math.max(1,row.share_percent||0))}%`}}/></div></div>)}</div>:<div className="empty">No stage timings measured yet</div>}</section><div className="two-col"><section className="panel"><h2>Frame rates (window)</h2>{chart(['input_fps','processing_fps','display_fps'])}</section><section className="panel"><h2>Latency timeline (ms)</h2>{chart(['inference_ms','pipeline_compute_ms','application_e2e_ms','queue_wait_ms'])}</section></div><section className="panel"><h2>Resource utilization</h2>{chart(['cpu_percent','gpu_percent'])}</section><div className="stat-grid resource-grid">
    {Object.entries(resources).filter(([key])=>key!=='gpu_temperature').map(([key,value])=>
      <div className="stat-card" key={key}><span>{key.replaceAll('_',' ')}</span><strong>{fmt(value)}</strong></div>
    )}
   </div>
   <MetricDistribution stats={stats} formatValue={fmt}/>
  </>}
  {page==='Violations'&&<><section className="panel"><div className="toolbar"><input aria-label="Search events" placeholder="Search event or track ID" value={search} onChange={e=>{setSearch(e.target.value);setEventPage(1)}}/><select aria-label="Event mode" value={eventMode} onChange={e=>{setEventMode(e.target.value);setEventPage(1)}}><option value="">Tất cả chế độ</option>{['LIVE','SIMULATION'].map(v=><option key={v}>{v}</option>)}</select><select aria-label="Violation type" value={kind} onChange={e=>{setKind(e.target.value);setEventPage(1)}}><option value="">All types</option><option>NONE</option><option>WRONG</option></select><select aria-label="Filter camera" value={eventCamera} onChange={e=>{setEventCamera(e.target.value);setEventPage(1)}}><option value="">All cameras</option>{cameras.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select><input aria-label="Start date" title="Từ ngày giờ Việt Nam (UTC+7)" type="datetime-local" value={startDate} onChange={e=>{setStartDate(e.target.value);setEventPage(1)}}/><input aria-label="End date" title="Đến ngày giờ Việt Nam (UTC+7)" type="datetime-local" value={endDate} onChange={e=>{setEndDate(e.target.value);setEventPage(1)}}/></div><EventTable events={events.items} onSelect={setDetail}/><Pagination total={events.total} page={eventPage} limit={eventLimit} label="events" onPageChange={setEventPage} onLimitChange={l=>{setEventLimit(l);setEventPage(1)}}/></section></>}
  {page==='Benchmark'&&<><section className="panel"><h2>Reproducible model comparison</h2><p>Runs each selected model sequentially on the same video. Three warm-up frames, then the first 100 source frames. Optional ablations compare tracking, voting, scheduler and adaptive sampling. No external notifications.</p><div className="toolbar"><select aria-label="Benchmark video" value={selected} onChange={e=>setSelected(e.target.value)}><option value="">Select video</option>{cameras.filter(c=>c.kind==='file').map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select><select aria-label="Benchmark provider" value={benchmarkProvider} onChange={e=>setBenchmarkProvider(e.target.value)}><option>CUDAExecutionProvider</option><option>CPUExecutionProvider</option></select><label className="check-label"><input type="checkbox" checked={benchmarkSuite} onChange={e=>setBenchmarkSuite(e.target.checked)}/>Run ablation suite</label><Button disabled={busy||active||bench.state==='RUNNING'||camera?.kind!=='file'} onClick={()=>run(async()=>{await api('/benchmark/start','POST',{camera_id:selected,models:models.map(m=>m.name).filter(n=>n.endsWith('.onnx')),provider:benchmarkProvider,variants:benchmarkSuite?[{scheduler:'fifo',tracking:true,temporal:true,adaptive:false},{scheduler:'fifo',tracking:true,temporal:false,adaptive:false},{scheduler:'fifo',tracking:false,temporal:false,adaptive:false},{scheduler:'latest',tracking:true,temporal:true,adaptive:false},{scheduler:'latest',tracking:true,temporal:true,adaptive:true}]:[{scheduler:'fifo',tracking:true,temporal:true,adaptive:false}]});setBenchPage(1);await loadBenchmarks()})}><FlaskConical size={16}/>Run O2M / O2O</Button><Button variant="outline" onClick={exportJson}><Download size={16}/>Export report</Button><span className="chip">{bench.state||'IDLE'}</span></div><div className="table-wrap"><table><thead><tr><th>Model / variant</th><th>Frames</th><th>Wall FPS</th><th>Compute FPS</th><th>Total P95 ms</th><th>Total P99 ms</th><th>Init ms</th><th>Re-ID</th><th>Provider</th></tr></thead><tbody>{(bench.items||[]).map((b:any)=><tr key={b.id}><td>{b.model}<small>{b.scheduler||'inference'} / tracking {b.tracking_enabled?'on':'off'} / voting {b.temporal_enabled?'on':'off'} / {b.adaptive_enabled?'adaptive':'fixed'}</small></td><td>{b.measured_frames}</td><td>{fmt(b.average_fps)}</td><td>{fmt(b.compute_fps)}</td><td>{fmt(b.statistics?.total_ms?.p95)}</td><td>{fmt(b.statistics?.total_ms?.p99)}</td><td>{fmt(b.initialization_ms)}</td><td>{b.tracking_stats?`${b.tracking_stats.reidentified_count}/${b.tracking_stats.total_unique_ids}`:'N/A'}</td><td>{b.backend?.active_providers?.join(', ')}</td></tr>)}</tbody></table></div>{!(bench.items||[]).length&&<div className="empty">No benchmark runs yet</div>}<Pagination total={bench.total??(bench.items||[]).length} page={benchPage} limit={benchLimit} label="runs" onPageChange={setBenchPage} onLimitChange={l=>{setBenchLimit(l);setBenchPage(1)}}/><p className="muted">Precision, Recall, IDF1 and HOTA remain N/A until evaluated against suitable ground truth. FIFO runs lossless full analysis; latest runs paced playback. Reports include queue drops, policy skips and measured event counts.</p></section></>}
  {page==='Camera Management'&&<><section className="panel"><h2>Add video source</h2><form className="toolbar" onInvalid={e=>{e.preventDefault();setError('Nhập tên camera và nguồn video trước khi thêm.')}} onSubmit={e=>{e.preventDefault();void run(async()=>{await api('/cameras','POST',{...cameraForm,source:cameraForm.kind==='webcam'?Number(cameraForm.source):cameraForm.source});await refreshCameras()})}}><input placeholder="Camera name" aria-label="Camera name" required value={cameraForm.name} onChange={e=>setCameraForm({...cameraForm,name:e.target.value})}/><input placeholder="Location" aria-label="Location" value={cameraForm.location} onChange={e=>setCameraForm({...cameraForm,location:e.target.value})}/><select aria-label="Source type" value={cameraForm.kind} onChange={e=>setCameraForm({...cameraForm,kind:e.target.value})}><option value="webcam">USB webcam</option><option value="stream">RTSP / HTTP stream</option><option value="file">Local video path</option></select><input required placeholder={cameraForm.kind==='stream'?'rtsp://admin:MẬT_KHẨU@IP_CAMERA:554/onvif1':'Index, URL, or absolute file path'} aria-label="Source" value={cameraForm.source} onChange={e=>setCameraForm({...cameraForm,source:e.target.value})}/><Button disabled={busy}>Add source</Button><Button variant="outline" type="button" disabled={busy} onClick={()=>run(async()=>testConnection('/cameras/test',{...cameraForm,source:cameraForm.kind==='webcam'?Number(cameraForm.source):cameraForm.source}))}>Test</Button><Button variant="outline" type="button" onClick={()=>run(async()=>setTestResult(await api('/cameras/webcams')))}>Scan webcams</Button></form>{testResult&&<pre>{JSON.stringify(testResult,null,2)}</pre>}</section><section className="panel"><div className="panel-heading"><h2>Configured sources</h2><input aria-label="Search cameras" placeholder="Search camera or location" value={cameraSearch} onChange={e=>{setCameraSearch(e.target.value);setCameraPage(1)}}/></div>{cameraPageData.items.map(c=><div className="camera-row" key={c.id}><Camera size={24}/><div><strong>{c.name}</strong><p>{c.location||'No location'} · {c.kind} · {c.source}</p></div><Button variant="destructive" disabled={busy||active&&monitor?.camera_id===c.id} onClick={()=>run(async()=>{await api('/cameras/'+c.id,'DELETE');await refreshCameras()})}>Remove</Button></div>)}{!cameraPageData.items.length&&<div className="empty">No video sources configured</div>}<Pagination total={cameraPageData.total} page={cameraPage} limit={cameraLimit} label="sources" onPageChange={setCameraPage} onLimitChange={l=>{setCameraLimit(l);setCameraPage(1)}}/></section></>}
  {page==='System Logs'&&<section className="panel"><div className="panel-heading"><h2>System activity</h2><div className="toolbar" style={{marginBottom:0}}><input aria-label="Search logs" placeholder="Search log message" value={logSearch} onChange={e=>{setLogSearch(e.target.value);setLogPage(1)}}/><select aria-label="Log level" value={logLevel} onChange={e=>{setLogLevel(e.target.value);setLogPage(1)}}><option value="">All levels</option>{['INFO','WARNING','ERROR'].map(l=><option key={l}>{l}</option>)}</select></div></div>{logsData.items.map(l=><div className="log-row" key={l.id}><time>{new Date(l.at).toLocaleString()}</time><Badge value={l.level}/><span>{l.message}</span></div>)}{!logsData.items.length&&<div className="empty">No log entries</div>}<Pagination total={logsData.total} page={logPage} limit={logLimit} label="logs" onPageChange={setLogPage} onLimitChange={l=>{setLogLimit(l);setLogPage(1)}}/></section>}
  {page==='Settings'&&settings&&<><section className="panel"><h2>Model & processing</h2><p>Stop monitoring before saving. Model metadata, class mapping, ByteTrack Re-ID and voting thresholds are validated by the backend.</p><div className="settings-grid"><label>Model<select value={settings.model} onChange={e=>{const s={...settings,model:e.target.value};setSettings(s);setEditor(JSON.stringify(s,null,2))}}>{models.map(m=><option key={m.name}>{m.name}</option>)}</select></label><label>Execution provider<select value={settings.provider} onChange={e=>{const s={...settings,provider:e.target.value};setSettings(s);setEditor(JSON.stringify(s,null,2))}}>{['auto','CUDAExecutionProvider','CPUExecutionProvider'].map(v=><option key={v} value={v}>{v==='auto'?'Auto (CUDA preferred)':v}</option>)}</select></label></div><h3>Processing configuration</h3><p>Per-class scopes, ROI, overlays, scheduling, ByteTrack Re-ID (reid_enabled, reid_memory_seconds, reid_threshold), Hungarian matching (head_top_padding, status_agnostic_nms), voting, thresholds, simulation delivery and service enablement. Credentials are configured only in backend .env.</p><textarea aria-label="Settings JSON" className="settings-editor" spellCheck={false} value={editor} onChange={e=>setEditor(e.target.value)}/><Button disabled={busy||active||bench.state==='RUNNING'} onClick={save}>Save settings</Button></section><section className="panel"><h2>External services</h2>{['supabase','telegram'].map(name=><div className="health-row" key={name}><strong className="capitalize">{name}</strong><span>{system?.services?.[name]?.status}</span><Button variant="outline" disabled={busy} onClick={()=>run(async()=>{await testConnection('/services/'+name+'/test');await refresh()})}>Test connection</Button></div>)}
    <div className="service-options">
      <label className="check-label">
        <input type="checkbox" checked={!!settings.supabase_enabled}
          disabled={busy||active||bench.state==='RUNNING'||system?.services?.supabase?.status==='NOT_CONFIGURED'}
          onChange={event=>void updateProcessing({supabase_enabled:event.target.checked})}/>
        Đồng bộ vi phạm và ảnh lên Supabase
      </label>
      {system?.services?.supabase?.status==='NOT_CONFIGURED'&&<small className="warning">Điền SUPABASE_URL và SUPABASE_SERVICE_KEY trong .env rồi khởi động lại backend.</small>}
      <label className="check-label">
        <input type="checkbox" checked={!!settings.external_simulation} disabled={busy||active||bench.state==='RUNNING'}
          onChange={event=>void updateProcessing({external_simulation:event.target.checked})}/>
        Gửi cả vi phạm từ video demo đến các dịch vụ đã bật
      </label>
      <label className="check-label">
        <input type="checkbox" checked={!!settings.blur_external} disabled={busy||active||bench.state==='RUNNING'}
          onChange={event=>void updateProcessing({blur_external:event.target.checked})}/>
        Làm mờ vùng đầu trong ảnh gửi đi
      </label>
      {(active||bench.state==='RUNNING')&&<small className="muted">Dừng giám sát hoặc benchmark trước khi đổi cài đặt.</small>}
    </div>
    <TelegramAlerts settings={settings} service={system?.services?.telegram} disabled={busy||active||bench.state==='RUNNING'} onChange={updateProcessing}/><Button variant="outline" disabled={busy||system?.services?.telegram?.status==='NOT_CONFIGURED'} onClick={()=>run(async()=>setTestResult(await api('/services/telegram/notify-test','POST')))}>Send Telegram test notification</Button>{testResult&&<pre>{JSON.stringify(testResult,null,2)}</pre>}<p className="muted">Class correct box scope remains unverified pending original annotations. Current matching uses the configured head-region hypothesis.</p></section></>}
  </>
  <footer>SHSMS · Industrial safety intelligence<span>All timestamps displayed in your browser timezone</span></footer></div></main>
  {detail&&<div className="modal-backdrop" onClick={()=>setDetail(null)}><section className="modal panel" onClick={e=>e.stopPropagation()}><div className="panel-heading"><h2>Violation evidence</h2><Button variant="outline" onClick={()=>setDetail(null)}>Close</Button></div><EventEvidence key={detail.id} event={detail} onError={reportError}/><p>{detail.id}</p><p><Badge value={detail.violation_type}/> · {detail.mode} · Track #{detail.track_id}</p><p>{detail.camera_name} · {eventTime.format(new Date(detail.created_at))} (UTC+7) · {fmt(detail.duration)} seconds</p><div className="toolbar"><Button disabled={busy} onClick={()=>run(async()=>{await api('/violations/'+detail.id+'/acknowledge','POST');setDetail(await api('/violations/'+detail.id));await loadEvents()})}>Acknowledge</Button><Button variant="outline" disabled={busy} onClick={()=>run(async()=>{await api('/violations/'+detail.id+'/acknowledge?false_alarm=true','POST');setDetail(await api('/violations/'+detail.id));await loadEvents()})}>Mark false alarm</Button><Button variant="outline" disabled={busy} onClick={()=>run(async()=>{await api('/violations/'+detail.id+'/retry','POST');setDetail(await api('/violations/'+detail.id))})}>Retry failed deliveries</Button></div>
    {!detail.deliveries?.some((d:any)=>d.destination==='supabase')&&<div className="service-options">
      <span>Vi phạm này chưa được đưa vào hàng đợi Supabase.</span>
      {canSync&&(detail.mode==='LIVE'||settings.external_simulation)
        ?<Button variant="outline" disabled={busy} onClick={syncToSupabase}>Gửi vi phạm và ảnh lên Supabase</Button>
        :<small className="muted">{!canSync?'Bật đồng bộ Supabase trong Settings để gửi.':'Bật gửi vi phạm từ video demo trong Settings để gửi.'}</small>}
    </div>}
    <pre>{JSON.stringify(detail.deliveries,null,2)}</pre></section></div>}
 </div>
}
function Badge({value}:{value:string}){return <span className={'badge '+(['CORRECT','SUCCESS','NORMAL'].includes(value)?'good':['NONE','WRONG','ERROR','FAILED','DEAD_LETTER','CONFIRMED_VIOLATION','ACTIVE_VIOLATION'].includes(value)?'bad':['PENDING_VIOLATION','WARNING','RETRYING'].includes(value)?'warning':'')}>{value}</span>}
function EventEvidence({event,onError}:{
  event:{id:string;evidence?:{annotated?:string};supabase_storage_path?:string;deliveries?:{destination:string;state:string}[]}
  onError:(cause:unknown)=>void
}){
  const [cloudUrl,setCloudUrl]=useState('')
  const [loading,setLoading]=useState(false)
  const [copied,setCopied]=useState(false)
  const uploaded=event.deliveries?.some(d=>d.destination==='supabase'&&d.state==='SUCCESS')
  const folder=event.supabase_storage_path?.split('/').at(-2)
  const localUrl=event.evidence?.annotated?mediaUrl('/evidence/'+event.id+'/annotated'):''
  const preview=cloudUrl||localUrl

  async function showCloudImage(){
    setLoading(true)
    try{
      const {url}=await api<{url:string}>('/violations/'+event.id+'/signed-url')
      setCloudUrl(url)
    }catch(error){onError(error)}finally{setLoading(false)}
  }

  async function copyFolder(){
    if(!folder)return
    try{
      await navigator.clipboard.writeText(folder)
      setCopied(true)
    }catch{onError('Không thể sao chép tự động. Hãy chọn tên thư mục và sao chép thủ công.')}
  }

  return <>
    {preview&&<img className="evidence" src={preview} alt={cloudUrl?'Ảnh trên Supabase':'Ảnh vi phạm'}
      onError={()=>{setCloudUrl('');onError(cloudUrl?'Không tải được ảnh trên Supabase.':'Không tải được ảnh vi phạm.')}}/>}
    {uploaded&&folder&&<div className="evidence-folder">
      <span>Supabase / evidence / <code>{folder}</code></span>
      <div className="toolbar">
        <Button type="button" variant="outline" onClick={copyFolder}>{copied?'Đã sao chép':'Sao chép tên thư mục'}</Button>
        <Button type="button" variant="outline" disabled={loading} onClick={()=>cloudUrl?setCloudUrl(''):void showCloudImage()}>
          {loading?'Đang tải…':cloudUrl?'Xem ảnh local':'Xem ảnh Supabase'}
        </Button>
      </div>
    </div>}
  </>
}

function EventTable({events,onSelect}:{events:any[];onSelect:(e:any)=>void}){return <div className="table-wrap"><table><thead><tr><th>Evidence</th><th>Time (UTC+7)</th><th>Camera / Track</th><th>Violation</th><th>Confidence</th><th>Duration</th><th>Delivery</th><th>Review</th></tr></thead><tbody>{events.map(e=><tr key={e.id} onClick={()=>onSelect(e)} className="clickable"><td>{e.evidence?.annotated?<img className="thumbnail" src={mediaUrl('/evidence/'+e.id+'/annotated')} alt="Evidence preview"/>:'N/A'}</td><td>{eventTime.format(new Date(e.created_at))}</td><td>{e.camera_name}<small>#{e.track_id} · {e.mode}</small></td><td><Badge value={e.violation_type}/></td><td>{fmt(e.confidence,2)}</td><td>{fmt(e.duration)}s</td><td>{e.deliveries?.map((d:any)=><small key={d.destination}>{d.destination}: {d.state}</small>)}{!e.deliveries?.some((d:any)=>d.destination==='supabase')&&<small className="muted">Supabase · Chưa gửi</small>}</td><td>{e.false_alarm?'False alarm':e.acknowledged?'Acknowledged':'Open'}</td></tr>)}</tbody></table>{!events.length&&<div className="empty"><ShieldCheck size={30}/><p>No events in this view</p></div>}</div>}
createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>)
