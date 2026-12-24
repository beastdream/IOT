type AlertSettings={telegram_enabled?:boolean;external_simulation?:boolean;blur_external?:boolean}
export function TelegramAlerts({settings,service,disabled,onChange}:{
  settings:AlertSettings;service?:{status?:string;error?:string};disabled:boolean;
  onChange:(patch:Record<string,unknown>)=>Promise<void>
}){
  const configured=service?.status!=='NOT_CONFIGURED'
  return <div className="service-options">
    <h3>Cảnh báo Telegram</h3>
    {!configured&&<p className="warning">Chưa có bot token và chat ID. Trên máy: chạy <code>.\.venv\Scripts\python.exe scripts\setup_telegram.py</code> rồi khởi động lại backend. Trên Render: cấu hình <code>TELEGRAM_BOT_TOKEN</code> và <code>TELEGRAM_CHAT_ID</code> trong Environment rồi deploy lại. Trên Modal: thêm các biến này vào Secret <code>shsms-secrets</code> rồi deploy lại.</p>}
    {service?.error&&<p className="warning">{service.error}</p>}
    <label className="check-label"><input type="checkbox" checked={settings.telegram_enabled??false} disabled={disabled||!configured}
      onChange={event=>void onChange({telegram_enabled:event.target.checked})}/>Gửi ảnh và thông tin khi có vi phạm mới</label>
    <label className="check-label"><input type="checkbox" checked={settings.external_simulation??false} disabled={disabled}
      onChange={event=>void onChange({external_simulation:event.target.checked})}/>Gửi cả vi phạm từ video demo (áp dụng cho mọi dịch vụ đang bật)</label>
    <label className="check-label"><input type="checkbox" checked={settings.blur_external??true} disabled={disabled}
      onChange={event=>void onChange({blur_external:event.target.checked})}/>Làm mờ vùng đầu người trong ảnh gửi đi (tắt để thấy rõ mặt)</label>
    {disabled&&<small className="muted">Dừng giám sát trước khi đổi cài đặt.</small>}
  </div>
}
