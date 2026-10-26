# Sprint 01 — Multi-RTSP Foundation: Báo cáo triển khai

**Ngày:** 2026-10-23 | **Nhánh local:** `sprint-01/rtsp-foundation`

## Phạm vi thực hiện

| Task | Trạng thái | Bằng chứng / kết quả | Chưa thể xác nhận |
|---|---|---|---|
| ALPR-001 | **Hoàn thành tại môi trường làm việc** | Git repo + branch local, baseline `5/5` unit tests pass; sau triển khai `21/21` pass | Chưa chạy kiểm thử lại trên máy Windows/Python 3.11 của chủ dự án |
| ALPR-003 | **Hoàn thành biểu mẫu, chờ dữ liệu hiện trường** | `docs/inventory/camera-inventory.csv`, `scripts/export_camera_inventory.py`, `scripts/probe_sources.py` | Nhãn hiệu, channel thật, H.264/H.265, vị trí, ROI, FPS, độ phân giải và IP/NVR thực tế |
| ALPR-101 | **Hoàn thành code + test offline** | Reader có `start/stop`, timeout OpenCV/FFmpeg, reconnect exponential backoff/jitter, `release` trong `finally`; stop trả `False` khi thread bị kẹt | OpenCV native blocking behavior trên NVR thực, khác OS và backend |
| ALPR-102 | **Hoàn thành code + test offline** | `connecting`, `online`, `reconnecting`, `offline`, `disabled`; last_frame_at, reconnects, error | Dashboard thực tế / thời gian trạng thái khi network flap |
| ALPR-103 | **Hoàn thành code + test offline** | Mailbox giữ đúng 1 `FramePacket`, scheduler `collect()` có FPS cap, stale-frame discard, round-robin | End-to-end GPU batching latency |
| ALPR-104 | **Đạt giả lập, chờ kiểm thử NVR thật** | Unit test 4 kênh chung IP + 1 kênh IP khác. 4 reader video thực bằng OpenCV/FFmpeg đều `online` trong smoke test | Bốn RTSP channel lấy từ một NVR thật, giới hạn bitrate/kết nối, vận hành trên LAN |
| ALPR-105 | **Đạt mock, chờ fault injection thực tế** | Sai credentials (isOpened false), read fail/timeout, retry, recovery, decoder read blocking, stop/release tests | Rút dây camera/NVR, credentials sai thực, timeout RTSP socket, shutdown service thực |
| Chuẩn bị YOLO batch | **Đã sẵn sàng interface, chưa có model** | `alpr/scheduler.py`, service dùng batch packets theo camera_id. Test mapping 1:1 với fake detector | Ultralytics CUDA/TensorRT load thực, benchmark batch kích thước 1/4/8 |

## Kiểm thử thực hiện

### Unit/integration tests (offline)

```text
python -m pytest -q
21 passed
```

Các test không cần URL RTSP thật, GPU hay trọng số model. Chúng dùng capture giả và một bài test với decoder FFmpeg mở file AVI thực.

### Smoke test với 4 nguồn file (OpenCV FFmpeg thật)

```bash
python scripts/make_demo_video.py --frames 360
python scripts/rtsp_smoke.py --config config/demo-cameras.yaml --seconds 2.3
```

Kết quả quan sát: cả 4 luồng đều `online`, `reconnects=0`, mỗi luồng đạt `last_seq=20 → 40 → 60` tại ba lần đọc trạng thái liên tiếp (nguồn 20 FPS). Đây **không** phải 4 URL RTSP live và **không** đo hiệu năng YOLO/OCR.

### Kiểm tra metadata nguồn video

```text
python scripts/probe_sources.py --config config/demo-cameras.yaml --output /tmp/demo_probe.csv
4 nguồn: OK, MJPEG, 320x180, 20 FPS
```

## Mã đã thay đổi

- `alpr/reader.py`: vòng đời rõ ràng, trạng thái/retry/safe release, nguồn video mô phỏng có tốc độ phát lại thực.
- `alpr/config.py`: `ReaderPolicy`, validation, disabled camera, cấu hình stale-frame, secrets được thay thế sau khi parse YAML.
- `alpr/store.py`: trạng thái camera và thuộc tính enabled, không lộ URL vào API.
- `alpr/scheduler.py`: shared batch selector giới hạn bộ nhớ, bỏ frame cũ, FPS/camera.
- `alpr/service.py`: sử dụng scheduler và reader policy.
- `config/cameras.yaml`: chính sách RTSP/reconnect/staleness; metadata kênh minh họa.
- `config/demo-cameras.yaml`: 4 kênh file giả lập cho offline smoke test.
- `scripts/{rtsp_smoke,make_demo_video,export_camera_inventory,probe_sources}.py`.
- `tests/test_rtsp_sprint01.py`: 16 bài test mới, ngoài 5 bài ban đầu.

## Môi trường và giới hạn

- Test trong môi trường Linux, Python **3.13.5**, OpenCV **4.13.0**, FFmpeg backend có sẵn.
- Không cài checkpoint YOLO hay Ultralytics trong môi trường này. Không có GPU/NVR/RTSP live; **không thể** xác nhận tốc độ nhận dạng thực tế, độ trễ p95 hay 24/7.
- `CameraReader.stop()` không thể buộc dừng một lệnh OpenCV/FFmpeg bị treo mãi trong native code. Nó báo `False` khi timeout, tránh kết luận sai là đã shutdown. Cần test và tối ưu trên OS/backend mục tiêu.
- Bảng inventory hiện chứa **3 kênh minh họa**, không phải kiểm kê hệ thống thực tế.
- API chưa có xác thực; chỉ bind localhost cho phát triển. Chưa phù hợp mở trực tiếp ra Internet.

## Công việc tiếp theo — trước khi chuyển Phase 2

1. Cung cấp danh sách IP/NVR, channel, mẫu URL (không gửi mật khẩu vào Git) và cập nhật inventory thực tế.
2. Chạy `scripts/probe_sources.py` với credential lưu `.env`, đọc mỗi channel trước, rồi chạy 4 channel cùng lúc.
3. Rút dây / restart NVR khi `rtsp_smoke.py` đang chạy, kiểm tra reconnect và các kênh khác không ảnh hưởng.
4. Cài Python 3.11 trên máy triển khai, GPU runtime, checkpoint fine-tuned, chạy lại unit tests.
5. Sang **ALPR-201/202/203**: xác minh checkpoint detector, YOLO micro-batching thật, mapping / frame age / latency metrics.
