export class ApiError extends Error {
  constructor(message:string,public status:number){super(message);this.name='ApiError'}
}
export async function api<T=any>(path:string,method='GET',body?:unknown):Promise<T>{
  const response=await fetch('/api'+path,{method,credentials:'same-origin',headers:body instanceof FormData?{}:{'Content-Type':'application/json'},body:body===undefined?undefined:body instanceof FormData?body:JSON.stringify(body)})
  if(!response.ok){
    if(response.status===401)window.dispatchEvent(new Event('shsms:unauthorized'))
    const error=await response.json().catch(()=>({detail:response.statusText}))
    throw new ApiError(typeof error.detail==='string'?error.detail:JSON.stringify(error.detail),response.status)
  }
  return response.status===204?null as T:response.json()
}
export async function authenticate(token:string){
  const response=await fetch('/api/auth/session',{method:'POST',headers:{Authorization:'Bearer '+token}})
  if(!response.ok)throw new Error('Authentication failed. Check SHSMS_API_TOKEN in backend .env.')
}
