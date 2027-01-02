type AlertSettings={telegram_enabled?:boolean}
export function TelegramAlerts({settings,service,disabled,onChange}:{
  settings:AlertSettings;service?:{status?:string};disabled:boolean;
  onChange:(patch:Record<string,unknown>)=>Promise<void>
}){
  const configured=service?.status!=='NOT_CONFIGURED'
  return <div className="service-options">
    <h3>Cảnh báo Telegram</h3>
    {!configured&&<p className="warning">Chưa có bot token và chat ID. Trên máy: chạy <code>.\.venv\Scripts\python.exe scripts\setup_telegram.py</code> rồi khởi động lại backend. Trên Modal: thêm <code>TELEGRAM_BOT_TOKEN</code> và <code>TELEGRAM_CHAT_ID</code> vào Secret <code>shsms-secrets</code> rồi deploy lại.</p>}
    <label className="check-label"><input type="checkbox" checked={settings.telegram_enabled??false} disabled={disabled||!configured}
      onChange={event=>void onChange({telegram_enabled:event.target.checked})}/>Gửi ảnh và thông tin khi có vi phạm mới</label>
  </div>
}
