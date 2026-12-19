import {VideoPicker} from './video-picker'

export function DemoVideoCard({busy,active,onPick}:{busy:boolean;active:boolean;onPick:(file:File)=>Promise<void>}){
  return <section className="panel">
    <div className="panel-heading"><h2>Demo bằng video có sẵn</h2><VideoPicker disabled={busy||active} onPick={onPick}/></div>
    <p>{active?'Dừng phiên hiện tại trước khi chọn video khác.':'Chọn file trong thư mục trên máy. Hỗ trợ MP4, AVI, MKV, MOV, tối đa 1 GiB. Sau khi chọn, nhấn Start tại Live Monitoring.'}</p>
    <span className="chip">SIMULATION · Không gửi cảnh báo ra ngoài theo mặc định</span>
  </section>
}

export function DemoVideoNotice({name,lossless}:{name:string;lossless:boolean}){
  return <section className="panel"><strong>Video demo: {name}</strong>
    <p>{lossless?'Giữ đủ frame và phát theo tốc độ nguồn. Nếu AI xử lý chậm, video sẽ chậm lại thay vì bỏ frame.':'Ưu tiên tốc độ phát: hệ thống có thể bỏ frame khi AI không theo kịp.'} Nhấn Start để chạy, Pause để tạm dừng hoặc Restart để chạy lại.</p>
  </section>
}
