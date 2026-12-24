type SyncSettings={supabase_enabled?:boolean}
export function SupabaseSync({settings,service,disabled,onChange}:{
  settings:SyncSettings;service?:{status?:string;error?:string};disabled:boolean;
  onChange:(patch:Record<string,unknown>)=>Promise<void>
}){
  const configured=service?.status!=='NOT_CONFIGURED'
  return <div className="service-options">
    <h3>Lưu trữ Supabase</h3>
    {!configured&&<p className="warning">Chưa có địa chỉ project và secret key. Trên máy: chạy <code>.\.venv\Scripts\python.exe scripts\setup_supabase.py</code> rồi khởi động lại backend. Trên Render: thêm <code>SUPABASE_URL</code> và <code>SUPABASE_SERVICE_KEY</code> trong Environment.</p>}
    {service?.error&&<p className="warning">{service.error}</p>}
    <label className="check-label"><input type="checkbox" checked={settings.supabase_enabled??false} disabled={disabled||!configured}
      onChange={event=>void onChange({supabase_enabled:event.target.checked})}/>Lưu vi phạm và ảnh bằng chứng lên Supabase</label>
  </div>
}
