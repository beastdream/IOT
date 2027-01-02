export function DemoVideoNotice({name,lossless}:{name:string;lossless:boolean}){
  return <section className="panel"><strong>Video demo: {name}</strong>
    <p>{lossless?'Giữ đủ frame và phát theo tốc độ nguồn. Nếu AI xử lý chậm, video sẽ chậm lại thay vì bỏ frame.':'Ưu tiên tốc độ phát: hệ thống có thể bỏ frame khi AI không theo kịp.'} Nhấn Start để chạy, Pause để tạm dừng hoặc Restart để chạy lại.</p>
  </section>
}
