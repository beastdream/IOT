import {sourceHint} from '../services/source-hint'
type ProcessingSettings={model:string;provider:string;show_head_boxes?:boolean;playback_drop_frames?:boolean}
export function LiveProcessingControls({settings,models,disabled,isFile,onChange}:{
  settings:ProcessingSettings|null;models:{name:string}[];disabled:boolean;isFile:boolean;
  onChange:(patch:Record<string,unknown>)=>Promise<void>
}){
  return <>
    <label className="processing-choice">Model
      <select aria-label="Live inference model" value={settings?.model||''} disabled={disabled||!settings}
        onChange={event=>void onChange({model:event.target.value})}>
        {models.map(model=><option key={model.name} value={model.name}>
          {model.name.includes('o2m')?'YOLO26 O2M (NMS)':model.name.includes('o2o')?'YOLO26 O2O (NMS-free)':model.name}
        </option>)}
      </select>
    </label>
    <label className="processing-choice">Compute
      <select aria-label="Live execution provider" value={settings?.provider||'auto'} disabled={disabled||!settings}
        onChange={event=>void onChange({provider:event.target.value})}>
        <option value="auto">Auto · ưu tiên CUDA</option>
        <option value="CUDAExecutionProvider">NVIDIA GPU (CUDA)</option>
        <option value="CPUExecutionProvider">CPU</option>
      </select>
    </label>
    <label className="check-label"><input type="checkbox" checked={settings?.show_head_boxes??true} disabled={disabled||!settings}
      onChange={event=>void onChange({show_head_boxes:event.target.checked})}/>BBox đầu/mũ</label>
    {isFile&&<label className="check-label"><input type="checkbox" checked={!(settings?.playback_drop_frames??false)} disabled={disabled||!settings}
      onChange={event=>void onChange({playback_drop_frames:!event.target.checked})}/>Giữ đủ frame khi playback</label>}
  </>
}

export function MonitoringDiagnostics({monitor}:{monitor:any}){
  if(!monitor?.backend)return null
  const q=monitor.queue||{}
  const t=monitor.tracking||{}
  const providers=monitor.backend.active_providers||[]
  const hint=sourceHint(monitor)
  return <section className="panel monitoring-diagnostics">
    {hint&&<p className="warning" role="status">{hint}</p>}
    <div className="toolbar"><strong>{monitor.backend.model||monitor.backend.backend} · {providers.includes('CUDAExecutionProvider')?'NVIDIA CUDA':providers.join(', ')}</strong>
      <span className="chip">{monitor.lossless?'ALL FRAMES':'LATEST / SAMPLING'}</span>
      {t.reid_enabled!==undefined&&<span className="chip">{t.reid_enabled?'ByteTrack + Re-ID':'ByteTrack only'}</span>}
      <span>Video: {typeof monitor.source_info?.reported_fps==='number'?monitor.source_info.reported_fps.toFixed(2):'N/A'} FPS</span>
    </div>
    <p>AI đã xử lý <strong>{q.processed_frames??0}/{q.received_frames??0}</strong> frame đã đọc · Bỏ do quá tải: <strong>{q.dropped_frames??0}</strong> · Bỏ theo sampling: <strong>{q.skipped_frames??0}</strong> · Đang đợi: {q.queue_backlog??0}</p>
    {t.total_unique_ids!==undefined&&<p>Theo dõi ID: Đang hoạt động <strong>{t.active_tracks??0}</strong> · Bộ nhớ vật cản (Gallery): <strong>{t.gallery_size??0}</strong> · Tổng ID phiên: <strong>{t.total_unique_ids??0}</strong> · ID kế tiếp: <strong>#{t.next_track_id??1}</strong> · Re-ID: <strong className="good">{t.reidentified_count??0}</strong> · Gộp chống spam: <strong className="good">{t.reentry_merges??0}</strong> · Chống đổi ID: <strong>{t.swap_corrections??0}</strong> · Cắt cảnh: <strong>{t.scene_cuts??0}</strong></p>}
    {monitor.backend.warning&&<p className="warning">{monitor.backend.warning}</p>}
    {providers.length===1&&providers[0]==='CPUExecutionProvider'&&<p className="warning">Đang dùng CPU. Chọn Auto hoặc NVIDIA GPU trước khi Start để tận dụng CUDA nếu có.</p>}
    <small className="muted">BBox đầu/mũ là detection của frame hiện tại; trạng thái người được ổn định qua voting. Khi không phát hiện đầu/mũ, hệ thống không vẽ bbox giả.</small>
  </section>
}
