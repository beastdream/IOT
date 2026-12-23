# Smart Helmet Safety Monitoring System (SHSMS)

Ứng dụng giám sát mũ bảo hộ chạy local trên Windows: Python/FastAPI + React/TypeScript, ONNX CPU/CUDA, person-only ByteTrack, temporal voting, lưu bằng chứng và SQLite outbox. Hai mô hình có sẵn được giữ nguyên.

## Chạy trên Windows

Yêu cầu Python 3.11–3.13, Node.js 22.12+ hoặc 24 LTS, npm. Môi trường đã kiểm tra: Python 3.13.11, Node 25.8.2. Dùng `npm.cmd` để tránh ExecutionPolicy chặn `npm.ps1`.

Tại `D:\IOT_HelmetDetection`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

Mở **http://127.0.0.1:8001**. Đọc `SHSMS_API_TOKEN` trong `.env`, nhập vào màn hình kết nối. Setup tự tạo token ngẫu nhiên, không in token ra log. Nếu tự cài: copy `.env.example` thành `.env`, thay token, cài requirements, chạy `npm.cmd ci` và `npm.cmd run build` trong frontend.

Phát triển frontend riêng:

```powershell
# Terminal 1, tại thư mục gốc
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
# Terminal 2
cd frontend
npm.cmd run dev
```

Vite proxy REST/WebSocket về backend; URL frontend là http://127.0.0.1:5173. Cấu hình cookie HttpOnly cho video và WebSocket; token không được lưu trong localStorage.

Khi chưa đăng nhập, giao diện hiển thị SIGN IN REQUIRED và không polling API giám sát. Nhập `SHSMS_API_TOKEN` từ `.env` vào ô Backend API token rồi chọn Sign in. Nếu phiên hết hạn, polling dừng cho đến khi đăng nhập lại. Sau khi cập nhật mã backend, hãy khởi động lại backend và tải lại trang bằng Ctrl+F5.

## Chạy bằng Docker

Cần Docker Desktop và file `.env` (lấy `SHSMS_API_TOKEN` và Telegram từ đây).

```powershell
docker compose up -d --build                                                      # CPU, http://127.0.0.1:8002
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build      # NVIDIA GPU (Docker Desktop + WSL2)
docker compose logs -f                                                            # xem log; docker compose down để dừng
```

Image đã có dashboard. Dữ liệu (lịch sử vi phạm, ảnh bằng chứng, video đã tải lên, settings) nằm trong volume `shsms-data` nên còn sau khi dừng hoặc build lại. Container không thấy webcam USB của Windows; dùng video tải lên, camera RTSP, hoặc camera của thiết bị qua trình duyệt (mở http://localhost:8002, xem mục bên dưới). Cần webcam thì chạy `scripts\run.ps1`. Ứng dụng trong Docker chạy ở cổng 8002 nên có thể chạy song song với bản `run.ps1` ở cổng 8001.

## Đưa lên Render

`render.yaml` là Blueprint. Đẩy code lên GitHub, rồi vào Render: **New → Blueprint**, chọn repo và nhánh, nhập `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID` khi được hỏi (có thể bỏ trống), bấm **Deploy**. Token đăng nhập dashboard do Render tạo: mở service → **Environment** → `SHSMS_API_TOKEN`.

Gói Free chỉ có 0,1 CPU. Image đã được chạy thử với đúng giới hạn 0,1 CPU và 512 MB: RAM cao nhất khoảng 440 MB, không bị tràn, nhưng AI mất khoảng 2,8 giây cho mỗi khung hình, nên video demo 18 giây (444 khung) cần khoảng 20 phút. Gói Free đủ để xem dashboard, lịch sử và thử cảnh báo Telegram với video ngắn. Muốn phân tích nhanh hơn thì chọn gói nhiều CPU hơn (Starter 0,5 CPU: khoảng 0,4 giây/khung) hoặc chạy trên máy có GPU. Trong `render.yaml`, `SHSMS_INFERENCE_THREADS=1` và `SHSMS_CPU_MEM_ARENA=0` được chỉnh cho CPU nhỏ; nếu đổi sang gói có nhiều CPU thì đặt số luồng bằng số CPU. Giải mã video 4K tốn thêm khoảng 170 MB RAM, nên trên Render video lớn hơn 1080p bị từ chối ngay khi tải lên (`SHSMS_MAX_SOURCE_SIDE=1920`), còn khung hình được thu nhỏ còn cạnh dài 1280 px ngay khi đọc (`SHSMS_MAX_FRAME_SIDE=1280`). Khi chạy trên máy, mặc định không có giới hạn nào.

Các giới hạn khác của gói Free: 512 MB RAM, không GPU, ngủ sau 15 phút không có truy cập (lần mở đầu chậm khoảng một phút), và ổ đĩa bị xóa mỗi lần khởi động lại nên lịch sử, video và settings sẽ mất (settings quay về `SHSMS_DEFAULT_SETTINGS`). Server không có camera riêng: dùng video tải lên hoặc camera điện thoại/laptop mở dashboard (mục dưới). Dashboard công khai trên Internet chỉ được bảo vệ bằng `SHSMS_API_TOKEN`; không chia sẻ token này.

## Camera điện thoại hoặc laptop (qua trình duyệt)

Ở Live Monitoring, khung **Camera của thiết bị này** dùng camera của chính máy đang mở dashboard (điện thoại, máy tính bảng hoặc laptop). Nhấn **Bật camera thiết bị** và cho phép trình duyệt dùng camera. Ứng dụng tự tạo nguồn `Camera thiết bị · browser` và bắt đầu một phiên LIVE. Trang gửi ảnh JPEG (cạnh dài tối đa 1280 px) lên `POST /api/browser-camera/frame`, nhanh bằng tốc độ máy chủ xử lý được. Vi phạm được cảnh báo qua Telegram/Supabase như với camera thật, và video có nhận diện hiện ở khung bên dưới.

- Chuyển sang trang khác thì camera vẫn chạy trong một khung nhỏ ở góc màn hình. **Đổi camera** chuyển giữa camera trước và sau. **Tắt camera** hoặc **Stop** kết thúc phiên. Nếu một thiết bị khác bật camera, thiết bị cũ tự dừng.
- Trình duyệt chỉ cho dùng camera trên HTTPS hoặc localhost. Dùng được với `https://<service>.onrender.com`, hoặc `http://localhost:8001` trên chính máy chạy backend. Mở dashboard trên điện thoại qua `http://192.168.x.x:8001` sẽ không bật được camera.
- Giữ màn hình điện thoại sáng (trang đã xin giữ màn hình sáng khi trình duyệt hỗ trợ). Khi khóa màn hình, trình duyệt dừng camera; phiên vẫn chạy và tiếp tục khi có ảnh mới.
- Trên Render Free mỗi ảnh mất khoảng 3–7 giây, quá thưa so với cửa sổ voting mặc định 1 giây. Vì vậy `SHSMS_LIVE_SETTINGS` trong `render.yaml` nới thời gian cho nguồn live: cửa sổ 10 s, tối thiểu 3 lần quan sát, xác nhận sau 3 s, mất dấu sau 20 s. Video tải lên không bị ảnh hưởng. Khi chạy thử với đúng giới hạn 0,1 CPU/512 MB, vi phạm được xác nhận sau khoảng 12 giây, RAM (anon) cao nhất khoảng 380 MB, không bị tràn.

## Sử dụng

Demo nhanh: tại Overview hoặc Camera Management, nhấn **Chọn video từ máy**, duyệt đến thư mục chứa video rồi chọn file. Ứng dụng tải file lên backend, tự chuyển sang Live Monitoring và chọn chế độ Video playback; nhấn **Start** để chạy. Không cần nhập đường dẫn thủ công. File demo mặc định là SIMULATION. Có thể chọn lại cùng một file để chạy lại; hãy Stop phiên hiện tại trước khi chọn video khác.

1. Camera Management: thêm USB index (0,1,…), RTSP/HTTP URL hoặc đường dẫn video local. Có kiểm tra nguồn và quét webcam. Có thể upload MP4/AVI/MKV/MOV trong Live Monitoring (giới hạn 1 GiB, kiểm tra decoder).
2. Settings: chọn model, CPU/CUDA, cấu hình ROI chuẩn hóa `[x1,y1,x2,y2]`, overlay, FPS, voting, xác nhận, cooldown, retention. Dừng phiên trước khi lưu. Kích thước input đọc từ ONNX thực tế; hai model hiện cố định 640×640, đổi kích thước cần export lại.
3. Live Monitoring: chọn nguồn và chế độ, Start/Pause/Resume/Stop/Restart; hoặc **Bật camera thiết bị** để dùng camera của máy đang mở trang. Video file mặc định tạo sự kiện **SIMULATION**. Xem lịch sử với filter SIMULATION; LIVE được tách riêng.
4. Performance: số đo thật, phân vị và CSV. Chỉ số chưa đo là N/A. Chưa có timestamp exposure của camera nên camera-to-application latency là N/A.
5. Benchmark: chọn video file, chạy lần lượt O2M/O2O trên cùng provider/cấu hình; kết quả lưu SQLite, export JSON có hash model/video, cấu hình, latency và FPS. Benchmark hỗ trợ tracking/voting on-off, FIFO full analysis, latest playback và adaptive sampling; accuracy cần ground truth.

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

- **Supabase:** tạo project tại https://supabase.com/dashboard, rồi chạy `.\.venv\Scripts\python.exe scripts\setup_supabase.py`. Script hỏi Project URL (Project Settings → Data API) và secret key `sb_secret_...` (Project Settings → API Keys; khóa `service_role` cũ cũng dùng được). Nếu chưa có bảng, script copy `migrations/001_initial.sql` vào clipboard để dán vào SQL Editor và bấm Run, rồi kiểm tra lại. File SQL tạo các bảng, bật RLS, chặn anon/authenticated và tạo bucket `helmet-evidence` private; chạy lại nhiều lần vẫn an toàn. Backend dùng secret key; không dùng publishable/anon key và không đưa key này vào React. Bật/tắt tại Settings → External services. Project Supabase gói Free tự tạm dừng sau một thời gian không dùng; khi đó Test connection báo lỗi, vào dashboard Supabase bấm Restore. Ảnh ngoài được blur vùng đầu người đã track khi bật `blur_external`; đây không phải bảo đảm che mọi khuôn mặt trong cảnh. Cần kiểm tra bằng chứng trước khi bật gửi thực tế.
- **Telegram:** tạo bot bằng @BotFather (`/newbot`), rồi chạy `.\.venv\Scripts\python.exe scripts\setup_telegram.py`. Script kiểm tra token, tự tìm chat ID (cá nhân hoặc nhóm), ghi vào `.env` và gửi tin thử; sau đó khởi động lại backend. Bật/tắt cảnh báo tại Settings → External services. Cũng tại đó, bỏ chọn "Làm mờ vùng đầu người" (`blur_external`) để ảnh gửi đi thấy rõ mặt. Thay đổi này chỉ áp dụng cho vi phạm mới; bản Render mặc định không làm mờ. Test connection dùng getMe và getChat, không gửi tin. Nút test notification gửi tin rõ ràng. Sự kiện gửi sendPhoto với caption. Retry có thể gây trùng nếu API đã nhận nhưng response thất lạc; không hứa exactly-once. Reminders chỉ bật khi `reminders_enabled=true`, dùng event UUID cũ và cooldown.
- **MQTT:** cài Mosquitto riêng; xem `firmware/mosquitto.conf.example`. `paho-mqtt` tùy chọn, chỉ import khi cần. ESP32 sample ở `firmware/esp32`, copy config.example.h thành config.h, cấu hình chân GPIO. Firmware chưa được compile/flash trên thiết bị thực tế trong môi trường này. ACK có correlation ID chỉ được ghi nhận khi payload xác nhận executed. Lệnh hết hạn, lịch sử cũ không được biến thành cảnh báo vật lý mới. Mất broker hoặc hết TTL chuyển UNKNOWN, không bật xanh.

Simulation không gửi ra ngoài trừ khi người dùng bật `external_simulation`. Bật dịch vụ không tự gửi lại các sự kiện simulation đã tạo trước đó. Benchmark không tạo violation vận hành.

SQLite lưu event và delivery theo từng đích. Worker riêng cho Supabase/Telegram/MQTT; timeout, exponential backoff, tối đa 8 lần, dead-letter và retry thủ công. PROCESSING còn dang dở được khôi phục RETRYING sau restart. Đừng xóa thư mục data nếu cần giữ event/outbox. Bằng chứng local cũ được xóa theo retention chỉ khi tất cả delivery hoàn tất; dữ liệu chưa gửi được giữ lại.

## Kiểm thử

```powershell
python -m unittest discover -s backend/tests -v
cd frontend
npm.cmd run build
```

Unit/integration tests dùng camera giả, video tổng hợp, backend AI synthetic chỉ trong test và dịch vụ offline giả. `scripts/verify_models.py` chạy thêm ONNX thật. Xem [PROJECT_STATUS.md](PROJECT_STATUS.md) để biết kết quả, phạm vi và giới hạn còn lại.

Đóng gói source, dashboard đã build và hai model hiện có bằng `python scripts/package.py`. ZIP tại `dist/shsms-0.1.0.zip` kèm SHA256 manifest; không chứa `.env`, node_modules hoặc dữ liệu runtime. `.env` local đã tạo không bị ghi đè khi chạy setup lần sau.

## Vận hành và an toàn

Mặc định bind loopback; API token cấp quyền admin trên máy local. Không triển khai trực tiếp ra Internet với token dùng chung. Multi-user RBAC/TLS và phân quyền theo tổ chức cần bổ sung nếu triển khai tập trung. Camera URL được lưu backend SQLite để reconnect nhưng được redaction khi trả frontend; bảo vệ ACL thư mục data. Chỉ nhận lệnh Telegram nếu triển khai command polling với allowlist chat; phiên bản hiện tại chỉ gửi thông báo, không nhận lệnh.

Tắt bằng Ctrl+C để shutdown worker và release camera/session. Camera network có timeout mở/đọc; webcam backend phụ thuộc driver Windows. Nếu driver giữ read vô hạn, phiên mới bị chặn thay vì khởi tạo thêm engine. Chưa kiểm thử camera vật lý hoặc video công trường được gán nhãn. Không có nhận diện danh tính.

Ultralytics và hai model ghi license AGPL-3.0; kiểm tra điều khoản phù hợp trước khi phân phối sản phẩm.
