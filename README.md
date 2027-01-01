# Smart Helmet Safety Monitoring System (SHSMS)

Ứng dụng giám sát mũ bảo hộ chạy local trên Windows: Python/FastAPI + React/TypeScript, ONNX CPU/CUDA, person-only ByteTrack, temporal voting, lưu bằng chứng và SQLite outbox. Hai mô hình có sẵn được giữ nguyên.

## Chạy trên Windows

Yêu cầu Python 3.11–3.13, Node.js 22.12+ hoặc 24 LTS, npm. Môi trường đã kiểm tra: Python 3.13.11, Node 25.8.2. Dùng `npm.cmd` để tránh ExecutionPolicy chặn `npm.ps1`.

Tại `D:\IOT_HelmetDetection`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

Mở **http://127.0.0.1:8001** và đăng nhập bằng tài khoản quản trị viên (mặc định: tài khoản `Admin`, mật khẩu `Admin@123456`; có thể đổi qua `SHSMS_ADMIN_USERNAME` / `SHSMS_ADMIN_PASSWORD` trong `.env`). Nếu tự cài: copy `.env.example` thành `.env`, cài requirements, chạy `npm.cmd ci` và `npm.cmd run build` trong frontend.

Phát triển frontend riêng:

```powershell
# Terminal 1, tại thư mục gốc
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
# Terminal 2
cd frontend
npm.cmd run dev
```

Vite proxy REST/WebSocket về backend; URL frontend là http://127.0.0.1:5173. Cấu hình cookie HttpOnly cho video và WebSocket; token không được lưu trong localStorage.

Khi chưa đăng nhập, giao diện hiển thị trang đăng nhập quản trị viên và không polling API giám sát. Nhập tài khoản/mật khẩu Admin để đăng nhập. Nếu phiên hết hạn hoặc nhấn Đăng xuất, polling dừng cho đến khi đăng nhập lại. Sau khi cập nhật mã backend, hãy khởi động lại backend và tải lại trang bằng Ctrl+F5.

## Sử dụng

Demo nhanh: tại Overview hoặc Camera Management, nhấn **Chọn video từ máy**, duyệt đến thư mục chứa video rồi chọn file. Ứng dụng tải file lên backend, tự chuyển sang Live Monitoring và chọn chế độ Video playback; nhấn **Start** để chạy. Không cần nhập đường dẫn thủ công. File demo mặc định là SIMULATION. Có thể chọn lại cùng một file để chạy lại; hãy Stop phiên hiện tại trước khi chọn video khác.

1. Camera Management: thêm USB index (0,1,…), RTSP/HTTP URL hoặc đường dẫn video local. Có kiểm tra nguồn và quét webcam. Với camera Yoosee dùng `rtsp://admin:MẬT_KHẨU_NVR@IP:554/onvif1`; nút Test nói rõ lý do nếu camera từ chối. Có thể upload MP4/AVI/MKV/MOV trong Live Monitoring (giới hạn 1 GiB, kiểm tra decoder).
2. Settings: chọn model, CPU/CUDA, cấu hình ROI chuẩn hóa `[x1,y1,x2,y2]`, overlay, FPS, voting, xác nhận, cooldown, retention. Dừng phiên trước khi lưu. Kích thước input đọc từ ONNX thực tế; hai model hiện cố định 640×640, đổi kích thước cần export lại.
3. Live Monitoring: chọn nguồn và chế độ, Start/Pause/Resume/Stop/Restart. Video file mặc định tạo sự kiện **SIMULATION**. Xem lịch sử với filter SIMULATION; LIVE được tách riêng.
4. Performance: số đo thật, phân vị và CSV. Chỉ số chưa đo là N/A. Chưa có timestamp exposure của camera nên camera-to-application latency là N/A.
5. Camera điện thoại/laptop: mở trang web bằng chính thiết bị đó, đăng nhập, vào Live Monitoring, bấm **Bật camera thiết bị** và cho phép trình duyệt dùng camera. Không cần cài app hay biết IP. Trình duyệt chỉ cho dùng camera trên trang **HTTPS** (hoặc localhost); giữ màn hình sáng và tab đang mở. Trình duyệt gửi vài ảnh mỗi giây (cạnh dài tối đa 960 px), nên riêng nguồn này dùng cửa sổ voting rộng hơn (`BROWSER_TIMING` trong `backend/app/workers/runtime.py`). Mỗi lúc chỉ chạy một nguồn. Camera chỉ xem được trong app của hãng: chiếu màn hình điện thoại lên máy tính rồi bấm **Chia sẻ màn hình** và chọn cửa sổ đang chiếu (không thu nhỏ cửa sổ đó).
6. Benchmark: chọn video file, chạy lần lượt O2M/O2O trên cùng provider/cấu hình; kết quả lưu SQLite, export JSON có hash model/video, cấu hình, latency và FPS. Benchmark hỗ trợ tracking/voting on-off, FIFO full analysis, latest playback và adaptive sampling; accuracy cần ground truth.

## Class mapping và annotation scope

`models/classes.json` lưu ánh xạ được người dùng xác nhận: 0 blue, 1 white, 2 yellow, 3 red, 4 none, 5 correct, 6 person, 7 orange, 8 wrong. Không suy ra thứ tự này từ metadata số.

Chỉ class `person` được ByteTrack theo dõi. Matching dùng Hungarian, containment, IoS, center distance chuẩn hóa và confidence; màu và trạng thái được ghép độc lập. Vùng đầu mặc định 55% chiều cao và có thể chỉnh trong JSON, không bị giới hạn 25%. `class_scopes` cho phép mỗi lớp dùng `head` hoặc `person`; metadata `scope_verification` vẫn đánh dấu `correct` và các lớp màu **unverified** theo thông tin người dùng. Đây là giả thuyết matching cấu hình được, chưa phải xác minh annotation gốc.

Không phát hiện mũ không đồng nghĩa NONE; chỉ detection `none` đủ tin cậy mới tạo bằng chứng NONE. Thiếu bằng chứng là UNKNOWN. Voting theo cửa sổ thời gian, tối thiểu nhiều observation; FSM dùng media timestamp cho file, monotonic clock cho live. Gap camera không được tính làm thời gian xác nhận mới.

## CPU / NVIDIA GPU

Mặc định model YOLO dùng **NVIDIA GPU (CUDA)** trên thiết bị CUDA 0. Nếu CUDA không khởi tạo hoặc model không chạy được hoàn toàn trên CUDA, phiên giám sát báo lỗi khi nhấn Start. Có thể chọn **O2M/O2O** và thiết bị tính toán tại Live Monitoring trước khi Start. Chọn **CPU** để chạy CPU hoặc **Auto** để cho phép tự chọn thiết bị.

`scripts/setup.ps1` cài ONNX Runtime GPU cùng thư viện CUDA 12 và cuDNN 9 trong `.venv`. Dừng backend trước khi cập nhật từ bản CPU vì hai gói ONNX Runtime dùng chung module Python. File `.pt` cần PyTorch hỗ trợ CUDA để chạy ở chế độ GPU. Các model ONNX O2M và O2O dùng ONNX Runtime GPU.

Video playback mặc định **giữ đủ frame**, theo FPS nguồn; nếu AI chậm hơn video thì playback chậm lại, không tự bỏ frame. Chọn Real-time để ưu tiên tốc độ và chấp nhận drop/sampling. Live Monitoring hiển thị số frame AI đã xử lý, drop do quá tải và skip do sampling riêng. BBox đầu/mũ bật mặc định và vẽ từ detection thật, kể cả trước khi có Track ID. `preview_max_width` giới hạn độ rộng MJPEG (mặc định 1280); ảnh bằng chứng gốc giữ nguyên độ phân giải.

Môi trường phát triển có RTX 4060 laptop 8 GB; đã chạy thực tế hai ONNX trên CPU và CUDA. Phiên bản export 8.4.223 khác Ultralytics cài đặt 8.4.153; ONNX không cần export lại. `best.pt` không có trong repository. `scripts/export_models.py` kiểm tra flag `end2end` cục bộ, export sang thư mục mới, không ghi đè mô hình hiện có.

```powershell
python scripts\inspect_models.py
python scripts\verify_models.py
python scripts\verify_application.py
python scripts\make_test_video.py
```

`verify_models.py` dùng ảnh/video tổng hợp, **không đánh giá độ chính xác**. Báo cáo tại `benchmarks/model-verification.json`. Không xem số liệu warm-up/synthetic như kết quả vận hành công trường.

## Dịch vụ ngoài

Ứng dụng hoạt động khi chưa cấu hình dịch vụ ngoài. Cấu hình secret trong `.env`, bật từng dịch vụ trong Settings. `.env` và runtime data được gitignore. Không đưa key/token vào React.

- **Supabase:** chạy `migrations/001_initial.sql` bằng SQL editor. Bucket `helmet-evidence` private; backend dùng service-role key. Các bảng bật RLS, không cấp truy cập anon/authenticated chung. Ảnh ngoài được blur vùng đầu người đã track khi bật `blur_external`; đây không phải bảo đảm che mọi khuôn mặt trong cảnh. Cần kiểm tra bằng chứng trước khi bật gửi thực tế.
- **Telegram:** chạy `python scripts\setup_telegram.py` để kiểm tra token, tìm chat ID, lưu vào `.env` và gửi tin thử. Trên Modal: thêm `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID` vào Secret `shsms-secrets` rồi chạy lại `modal deploy modal_app.py`. Sau đó bật gửi cảnh báo trong Settings; cũng tại đây có nút bật/tắt làm mờ ảnh và gửi cả vi phạm từ video demo. Test connection dùng getMe và getChat, không gửi tin; nút test notification gửi một tin thử. Sự kiện gửi sendPhoto kèm chú thích tiếng Việt, giờ Việt Nam. Lỗi hiển thị bằng tiếng Việt, không chứa token. Retry có thể gây trùng nếu API đã nhận nhưng response thất lạc; không hứa exactly-once. Reminders chỉ bật khi `reminders_enabled=true`, dùng event UUID cũ và cooldown.

Simulation không gửi ra ngoài trừ khi người dùng bật `external_simulation`. Bật dịch vụ không tự gửi lại các sự kiện simulation đã tạo trước đó. Benchmark không tạo violation vận hành.

SQLite lưu event và delivery theo từng đích. Worker riêng cho Supabase/Telegram; timeout, exponential backoff, tối đa 8 lần, dead-letter và retry thủ công. PROCESSING còn dang dở được khôi phục RETRYING sau restart. Đừng xóa thư mục data nếu cần giữ event/outbox. Bằng chứng local cũ được xóa theo retention chỉ khi tất cả delivery hoàn tất; dữ liệu chưa gửi được giữ lại.

## Kiểm thử

```powershell
python -m unittest discover -s backend/tests -v
cd frontend
npm.cmd run build
```

Unit/integration tests dùng camera giả, video tổng hợp, backend AI synthetic chỉ trong test và dịch vụ offline giả. `scripts/verify_models.py` chạy thêm ONNX thật. Xem [PROJECT_STATUS.md](PROJECT_STATUS.md) để biết kết quả, phạm vi và giới hạn còn lại.

Đóng gói source, dashboard đã build và hai model hiện có bằng `python scripts/package.py`. ZIP tại `dist/shsms-0.1.0.zip` kèm SHA256 manifest; không chứa `.env`, node_modules hoặc dữ liệu runtime. `.env` local đã tạo không bị ghi đè khi chạy setup lần sau.

## Vận hành và an toàn

Mặc định bind loopback; phiên đăng nhập Admin dùng cookie HttpOnly với quyền quản trị trên máy local. Không triển khai trực tiếp ra Internet với mật khẩu mặc định. Multi-user RBAC/TLS và phân quyền theo tổ chức cần bổ sung nếu triển khai tập trung. Camera URL được lưu backend SQLite để reconnect nhưng được redaction khi trả frontend; bảo vệ ACL thư mục data. Chỉ nhận lệnh Telegram nếu triển khai command polling với allowlist chat; phiên bản hiện tại chỉ gửi thông báo, không nhận lệnh.

Tắt bằng Ctrl+C để shutdown worker và release camera/session. Camera network có timeout mở/đọc; webcam backend phụ thuộc driver Windows. Nếu driver giữ read vô hạn, phiên mới bị chặn thay vì khởi tạo thêm engine. Chưa kiểm thử camera vật lý hoặc video công trường được gán nhãn. Không có nhận diện danh tính.

Ultralytics và hai model ghi license AGPL-3.0; kiểm tra điều khoản phù hợp trước khi phân phối sản phẩm.
