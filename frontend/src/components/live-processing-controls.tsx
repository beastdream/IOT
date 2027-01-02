type ProcessingSettings={model:string;provider:string;show_head_boxes?:boolean;playback_drop_frames?:boolean}
export function LiveProcessingControls({settings,models,disabled,cameras,selected,onSelect,mode,onModeChange,onChange}:{
  settings:ProcessingSettings|null;models:{name:string}[];disabled:boolean
  cameras:{id:string;name:string;kind:string}[];selected:string;onSelect:(id:string)=>void
  mode?:string;onModeChange:(mode:string)=>void
  onChange:(patch:Record<string,unknown>)=>Promise<void>
}){
  const source=cameras.find(camera=>camera.id===selected)
  return <div className="monitor-options">
    <div className="monitor-fields">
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
      <label className="processing-choice">Nguồn
        <select aria-label="Source" value={selected} onChange={e=>onSelect(e.target.value)} disabled={disabled}
          title={source&&source.name+' · '+source.kind}>
          {cameras.map(c=><option key={c.id} value={c.id}>{c.name} · {c.kind}</option>)}
        </select>
      </label>
      {mode&&<label className="processing-choice">Chế độ
        <select aria-label="Scheduler mode" value={mode} onChange={e=>onModeChange(e.target.value)} disabled={disabled}>
          <option value="realtime">Real-time (may drop frames)</option>
          <option value="playback">Video playback (all frames)</option>
          <option value="analysis">Full analysis</option>
        </select>
      </label>}
    </div>
    <div className="monitor-checks">
      <label className="check-label"><input type="checkbox" checked={settings?.show_head_boxes??true} disabled={disabled||!settings}
        onChange={event=>void onChange({show_head_boxes:event.target.checked})}/>BBox đầu/mũ</label>
      {mode==='playback'&&<label className="check-label"><input type="checkbox" checked={!(settings?.playback_drop_frames??false)} disabled={disabled||!settings}
        onChange={event=>void onChange({playback_drop_frames:!event.target.checked})}/>Giữ đủ frame khi playback</label>}
    </div>
  </div>
}
