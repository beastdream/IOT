# Ứng dụng phát hiện người đội mũ bảo hộ (SHSMS)

Đồ án môn **IoT và Ứng dụng** tại Học viện Công nghệ Bưu chính Viễn thông, Phân hiệu TP. Hồ Chí Minh.

## Thành viên nhóm

| Họ và tên             | MSSV       |
| --------------------- | ---------- |
| Trương Trần Đình Minh | N23DCCN038 |
| Nguyễn Ngọc Duy       | N23DCCN015 |
| Trần Cao Nguyên       | N23DCCN041 |

## Chức năng

- Nhận diện người đội mũ đúng cách, đội sai cách hoặc không đội mũ từ webcam USB, camera IP (RTSP/HTTP) và video.
- Dùng YOLO26s (O2M/O2O) để phát hiện, ByteTrack để theo dõi từng người và thuật toán Hungarian để ghép vùng đầu với người.
- Xác nhận vi phạm qua nhiều khung hình, lưu sự kiện trong SQLite và lưu ảnh bằng chứng trên máy.
- Hỗ trợ đồng bộ Supabase, gửi cảnh báo qua Telegram và điều khiển thiết bị ESP32 qua MQTT.

Giao diện dùng React và TypeScript. Backend dùng FastAPI, OpenCV và ONNX Runtime.

## Chạy trên Windows

Cài Python 3.11–3.13 và Node.js 22.12+ hoặc 24 LTS. Mở PowerShell tại thư mục gốc của dự án.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

1. Mở [http://127.0.0.1:8001](http://127.0.0.1:8001) và đăng nhập bằng `SHSMS_API_TOKEN` trong `.env`.
2. Nhấn **Chọn video từ máy** để chạy demo hoặc thêm camera trong **Camera Management**.
3. Trong **Live Monitoring**, chọn nguồn, mô hình và thiết bị xử lý (CUDA hoặc CPU), rồi nhấn **Start**.
4. Xem ảnh vi phạm trong **Violations**. Với video demo, chọn bộ lọc **SIMULATION**.

Để bật dịch vụ ngoài, điền thông tin kết nối trong `.env` theo [mẫu cấu hình](.env.example), khởi động lại backend và bật dịch vụ trong **Settings**.

[Hướng dẫn vận hành](docs/OPERATIONS.md) · [Triển khai Docker trên Ubuntu](docs/DEPLOY_EC2.md)
