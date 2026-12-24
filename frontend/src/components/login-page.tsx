import React,{useState} from 'react'
import {Eye,EyeOff,Lock,Moon,RefreshCw,ShieldCheck,Sun,User} from 'lucide-react'
import {Button} from './ui/button'
import {IS_CROSS_ORIGIN} from '../services/api'

type LoginPageProps={
  dark:boolean
  onToggleDark:()=>void
  authState:'checking'|'required'|'authenticated'|'offline'
  busy:boolean
  error:string
  onDismissError:()=>void
  onRetryConnection:()=>void
  onSubmit:(username:string,password:string)=>Promise<void>
}

export function LoginPage({
  dark,
  onToggleDark,
  authState,
  busy,
  error,
  onDismissError,
  onRetryConnection,
  onSubmit,
}:LoginPageProps){
  const [username,setUsername]=useState('')
  const [password,setPassword]=useState('')
  const [showPassword,setShowPassword]=useState(false)

  const handleSubmit=async(e:React.FormEvent)=>{
    e.preventDefault()
    await onSubmit(username.trim(),password)
    setPassword('')
  }

  return <div className={dark?'app dark login-shell':'app login-shell'}>
    <button
      type="button"
      className="icon-button login-theme-btn"
      aria-label="Toggle color theme"
      onClick={onToggleDark}
    >
      {dark?<Sun size={19}/>:<Moon size={19}/>}
    </button>

    <div className="login-card panel">
      <div className="login-brand">
        <div className="brand-icon"><ShieldCheck size={30}/></div>
        <div>
          <strong>SHSMS</strong>
          <span>SMART HELMET SAFETY MONITORING SYSTEM</span>
        </div>
      </div>

      <div className="login-heading">
        <div className="eyebrow">ADMIN ACCESS</div>
        <h1>Đăng nhập quản trị</h1>
        <p>
          {authState==='offline'
            ?'Không thể kết nối tới máy chủ backend. Hãy kiểm tra dịch vụ đang chạy trên cổng 8001.'
            :authState==='checking'
              ?'Đang kiểm tra trạng thái phiên đăng nhập...'
              :'Nhập tài khoản và mật khẩu quản trị viên để truy cập bảng điều khiển giám sát.'}
        </p>
      </div>

      {error&&<div className="error" role="alert">
        <span>{error}</span>
        <button type="button" onClick={onDismissError}>Đóng</button>
      </div>}

      <form className="login-form" onSubmit={handleSubmit}>
        <label className="login-field" htmlFor="admin-username">
          <span>Tài khoản</span>
          <div className="input-wrap">
            <User size={17} className="input-icon"/>
            <input
              id="admin-username"
              type="text"
              autoComplete="username"
              placeholder="Admin"
              value={username}
              onChange={e=>setUsername(e.target.value)}
              disabled={busy||authState==='offline'}
              required
              autoFocus
            />
          </div>
        </label>

        <label className="login-field" htmlFor="admin-password">
          <span>Mật khẩu</span>
          <div className="input-wrap">
            <Lock size={17} className="input-icon"/>
            <input
              id="admin-password"
              type={showPassword?'text':'password'}
              autoComplete="current-password"
              placeholder="Nhập mật khẩu"
              value={password}
              onChange={e=>setPassword(e.target.value)}
              disabled={busy||authState==='offline'}
              required
            />
            <button
              type="button"
              className="password-toggle"
              aria-label={showPassword?'Ẩn mật khẩu':'Hiện mật khẩu'}
              onClick={()=>setShowPassword(v=>!v)}
              tabIndex={-1}
            >
              {showPassword?<EyeOff size={17}/>:<Eye size={17}/>}
            </button>
          </div>
        </label>

        <Button
          type="submit"
          className="login-submit"
          disabled={busy||authState==='checking'||authState==='offline'||!username.trim()||!password}
        >
          {busy?'Đang đăng nhập...':authState==='checking'?'Đang kiểm tra...':'Đăng nhập'}
        </Button>

        {authState==='offline'&&<Button
          type="button"
          variant="outline"
          className="login-submit"
          disabled={busy}
          onClick={onRetryConnection}
        >
          <RefreshCw size={16}/>Kiểm tra kết nối lại
        </Button>}
      </form>

      <div className="login-footer">
        <span>{IS_CROSS_ORIGIN?'Phiên bảo mật HTTPS Bearer':'Phiên bảo mật HttpOnly Cookie'}</span>
        <span>SHSMS · v0.1.0</span>
      </div>
    </div>
  </div>
}
