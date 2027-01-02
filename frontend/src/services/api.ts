export class ApiError extends Error {
  constructor(message:string,public status:number){super(message);this.name='ApiError'}
}

const SESSION_TOKEN_KEY='shsms_session_token'

export const API_BASE:string=((import.meta as unknown as {env?:Record<string,string|undefined>}).env?.VITE_API_BASE_URL||'').trim().replace(/\/+$/,'')
export const IS_CROSS_ORIGIN:boolean=Boolean(API_BASE)

export function getSessionToken():string{
  if(!IS_CROSS_ORIGIN||typeof sessionStorage==='undefined')return ''
  try{return sessionStorage.getItem(SESSION_TOKEN_KEY)||''}catch{return ''}
}

function setSessionToken(token:string){
  if(!IS_CROSS_ORIGIN||typeof sessionStorage==='undefined')return
  try{
    if(token)sessionStorage.setItem(SESSION_TOKEN_KEY,token)
    else sessionStorage.removeItem(SESSION_TOKEN_KEY)
  }catch{}
}

export function clearSessionToken(){
  if(typeof sessionStorage==='undefined')return
  try{sessionStorage.removeItem(SESSION_TOKEN_KEY)}catch{}
}

export function apiUrl(path:string):string{
  return `${API_BASE}/api${path}`
}

export function mediaUrl(path:string):string{
  const base=apiUrl(path)
  const token=getSessionToken()
  if(!IS_CROSS_ORIGIN||!token)return base
  return `${base}${base.includes('?')?'&':'?'}token=${encodeURIComponent(token)}`
}

export function wsUrl(path:string):string{
  const token=getSessionToken()
  const base=API_BASE
    ?`${API_BASE.replace(/^https:/i,'wss:').replace(/^http:/i,'ws:')}${path}`
    :`${location.protocol==='https:'?'wss':'ws'}://${location.host}${path}`
  if(!IS_CROSS_ORIGIN||!token)return base
  return `${base}${base.includes('?')?'&':'?'}token=${encodeURIComponent(token)}`
}

function authHeaders(extra:Record<string,string>={}):Record<string,string>{
  const token=getSessionToken()
  return token?{...extra,Authorization:'Bearer '+token}:extra
}

export async function api<T=any>(path:string,method='GET',body?:unknown):Promise<T>{
  const headers=authHeaders(body instanceof FormData?{}:{'Content-Type':'application/json'})
  const response=await fetch(apiUrl(path),{
    method,
    credentials:IS_CROSS_ORIGIN?'include':'same-origin',
    headers,
    body:body===undefined?undefined:body instanceof FormData?body:JSON.stringify(body),
  })
  if(!response.ok)return failed(response)
  return response.status===204?null as T:response.json()
}

async function failed(response:Response):Promise<never>{
  if(response.status===401){
    clearSessionToken()
    window.dispatchEvent(new Event('shsms:unauthorized'))
  }
  const error=await response.json().catch(()=>({detail:response.statusText}))
  const detail=error.detail
  if(Array.isArray(detail)){
    const issues=detail.map(issue=>{
      const field=Array.isArray(issue.loc)?issue.loc.slice(1).join('.'):''
      return [field,issue.msg].filter(Boolean).join(' · ')
    })
    throw new ApiError(issues.join('\n')||'Dữ liệu gửi lên không hợp lệ.',response.status)
  }
  throw new ApiError(typeof detail==='string'&&detail?detail:'Yêu cầu thất bại (HTTP '+response.status+').',response.status)
}

/** POST raw bytes (a camera frame) with the same sign-in as api(). */
export async function postBytes<T=any>(path:string,body:Blob):Promise<T>{
  const response=await fetch(apiUrl(path),{
    method:'POST',
    credentials:IS_CROSS_ORIGIN?'include':'same-origin',
    headers:authHeaders({'Content-Type':body.type||'application/octet-stream'}),
    body,
  })
  if(!response.ok)return failed(response)
  return response.json()
}

export async function authenticate(username:string,password:string):Promise<{authenticated:boolean;username:string;token?:string}>{
  const response=await fetch(apiUrl('/auth/session'),{
    method:'POST',
    credentials:IS_CROSS_ORIGIN?'include':'same-origin',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username,password}),
  })
  if(!response.ok){
    const error=await response.json().catch(()=>({detail:response.statusText}))
    if(response.status===401)throw new Error('Sai tài khoản hoặc mật khẩu quản trị viên.')
    throw new Error(typeof error.detail==='string'?error.detail:'Đăng nhập thất bại.')
  }
  const data=await response.json()
  if(IS_CROSS_ORIGIN&&typeof data.token==='string')setSessionToken(data.token)
  return data
}

export async function logout():Promise<void>{
  try{
    await fetch(apiUrl('/auth/session'),{
      method:'DELETE',
      credentials:IS_CROSS_ORIGIN?'include':'same-origin',
      headers:authHeaders(),
    })
  }finally{
    clearSessionToken()
  }
}
