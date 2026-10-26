# Sprint 02 — Step 0: Preflight & Environment Audit

**Ngày kiểm tra:** 2026-10-23  
**Workspace:** `D:\congviec\viettel_logicstic\bien_so_xe`  
**Phạm vi:** audit môi trường và baseline offline. Không mở RTSP, không tải model, không sửa pipeline Sprint 01.

## 1. Tóm tắt kết quả

- Máy có NVIDIA GeForce RTX 4050 Laptop GPU, VRAM 6141 MiB.
- Driver NVIDIA 596.49 hoạt động; `nvidia-smi` báo CUDA driver capability 13.2.
- Python đang chạy là 3.14.6 từ `D:\miniconda3\python.exe`, không phải Python 3.11 mục tiêu.
- PyTorch 2.13.0 là bản CPU (`2.13.0+cpu`); `torch.cuda.is_available()` trả `False`.
- ONNX Runtime 1.28.0 chỉ có CPU/Azure execution provider; `onnxruntime-gpu` chưa cài.
- Ultralytics 8.4.129 import thành công.
- Không tìm thấy checkpoint `.pt`, `.onnx` hoặc `.engine` trong `models/`.
- Baseline unit test: **6 passed**, không dùng camera thật.
- Sprint 01 không bị sửa trong Step 0.

## 2. Hệ điều hành và Python

| Thành phần | Kết quả |
|---|---|
| OS | Windows 11, build `10.0.26200`, 64-bit |
| Python | `3.14.6`, Anaconda, MSC v.1942 64-bit |
| Python executable | `D:\miniconda3\python.exe` |
| Phiên bản project yêu cầu | Python 3.11 |

**Đánh giá:** môi trường hiện tại lệch phiên bản mục tiêu. Python 3.14 có thể chưa nằm trong ma trận hỗ trợ ổn định của toàn bộ CUDA/PyTorch/Ultralytics dùng khi triển khai. Nên tạo virtual environment Python 3.11 riêng trước Step 1.

## 3. GPU và CUDA

| Thuộc tính | Kết quả |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| VRAM | 6141 MiB |
| Compute capability | 8.9 |
| Driver | 596.49 |
| CUDA capability từ driver | 13.2 |
| GPU memory lúc audit | 0 MiB / 6141 MiB |
| PyTorch | 2.13.0+cpu |
| `torch.cuda.is_available()` | `False` |
| CUDA runtime trong PyTorch | Không có (`torch.version.cuda = None`) |
| cuDNN | Không có trong bản PyTorch hiện tại |

**Kết luận:** phần cứng và driver NVIDIA khả dụng, nhưng môi trường Python chưa có CUDA runtime cho inference. Không được coi cấu hình hiện tại là GPU-ready. CPU fallback là đường chạy duy nhất cho đến khi cài bản PyTorch CUDA tương thích trong Python 3.11.

## 4. OpenCV và FFmpeg

| Thành phần | Kết quả |
|---|---|
| OpenCV import | 5.0.0 |
| OpenCV FFmpeg backend | Có, prebuilt binaries |
| FFmpeg CLI | 8.1.2 full build |
| ffprobe CLI | 8.1.2 full build |
| HEVC support | FFmpeg build có HEVC decoder/tooling; Sprint 01 đã xác nhận 6 nguồn HEVC |

OpenCV đang cài qua package `opencv-python==5.0.0.93`. File `requirements.txt` yêu cầu `opencv-python-headless>=4.10,<5`, nên môi trường hiện tại không khớp dependency đã khai báo.

## 5. Dependency audit

| Dependency | Phiên bản/trạng thái | Nhận xét |
|---|---|---|
| Ultralytics | 8.4.129 | Import thành công; chưa được khai báo trong requirements hiện tại |
| PyTorch | 2.13.0+cpu | Import thành công; không có CUDA |
| ONNX Runtime | 1.28.0 | CPU/Azure providers |
| ONNX Runtime GPU | Chưa cài | Chưa thể benchmark CUDA EP |
| OpenCV | 5.0.0.93 | Không khớp `<5`; không phải headless package |
| PyYAML | 6.0.3 | Hoạt động |
| Pydantic | 2.13.4 | Hoạt động |
| pydantic-settings | 2.14.2 | Hoạt động |
| Pytest | 9.1.1 | Test chạy được nhưng không khớp `pytest>=8,<9` |

`pip check` báo ba package đã cài (`fast-alpr`, `fast-plate-ocr`, `open-image-models`) yêu cầu `opencv-python-headless`, hiện không được package manager coi là đã cài. Đây là xung đột metadata dù `cv2` vẫn import được.

`requirements.txt` hiện chỉ mô tả nền tảng Sprint 01. Nó chưa khóa Ultralytics, PyTorch hoặc ONNX Runtime cho Sprint 02. Không thay dependencies trong Step 0.

## 6. Checkpoint audit

Đã tìm đệ quy trong `models/` với các phần mở rộng:

- `*.pt`
- `*.onnx`
- `*.engine`

**Kết quả:** không có checkpoint. `models/` chỉ có `.gitkeep`.

Vì không có checkpoint nên không thể kiểm tra:

- khả năng load bằng Ultralytics;
- class names và số class;
- input shape/dynamic axes;
- SHA-256 của model;
- inference output thực tế.

Không tạo model giả và không tải model mới.

## 7. Project architecture audit

- Project giữ package `app/`; không có package `alpr/`.
- `app/inference/scheduler.py` đã có round-robin selection, per-camera FPS cap, stale-frame discard và mapping qua `Frame.camera_id/frame_id`.
- Chưa có detector, model loader hoặc inference worker sở hữu model.
- `app/services/alpr_service.py` mới khởi tạo stream manager và scheduler; chưa chạy vòng lặp inference.
- `app/streams/` giữ reader độc lập, bounded latest-frame buffer, reconnect/backoff và status.
- Cấu hình có 6 camera, `target_fps` mặc định 5, buffer size 1, max batch 8, batch timeout 30 ms và max frame age 0.7 giây.
- `.env.example` chỉ chứa credentials mẫu; audit không in `.env` thật.

## 8. Baseline tests

Lệnh:

```powershell
python -m pytest -q
```

Kết quả:

```text
6 passed in 0.80s
```

Cảnh báo:

1. Starlette cảnh báo `httpx` API hiện tại đã deprecated.
2. Pytest không tạo được cache tại `data/.pytest_cache` do `WinError 183`.

Các cảnh báo không làm test thất bại. Không có kết nối RTSP trong baseline test.

## 9. Rủi ro trước Sprint 02 Step 1

1. **Chưa có checkpoint detector.** Đây là blocker trực tiếp cho load test và kiểm tra class biển số.
2. **PyTorch chỉ có CPU.** GPU tồn tại nhưng ứng dụng không thể dùng CUDA.
3. **Python sai phiên bản mục tiêu.** Python 3.14.6 tăng rủi ro tương thích binary wheel; project yêu cầu 3.11.
4. **Dependency drift.** OpenCV 5 và Pytest 9 nằm ngoài giới hạn requirements; các package ALPR khác báo thiếu headless OpenCV.
5. **Requirements Sprint 02 chưa được khóa.** Ultralytics, Torch và ONNX Runtime đang đến từ môi trường dùng chung, khó tái lập.
6. **VRAM 6 GiB.** Batch 8 ở image size 960 có thể vượt VRAM tùy checkpoint và overhead. Phải benchmark tăng dần.
7. **Decode HEVC vẫn dùng CPU qua OpenCV trong kiến trúc hiện tại.** Sáu luồng 1080p/25 FPS có thể tạo tải CPU lớn dù inference chỉ lấy 5 FPS/camera.
8. **Không có detector contract/test.** Scheduler đã sẵn sàng nhưng chưa có test load model, batch output mapping thật hoặc failure isolation của inference worker.

## 10. Cấu hình inference khuyến nghị cho benchmark đầu tiên

Chỉ áp dụng sau khi có checkpoint hợp lệ và môi trường Python 3.11/CUDA được thiết lập:

```yaml
device: cuda:0
target_fps: 5
image_size: 960
detection_confidence: 0.25
max_batch_size: 2
batch_timeout_ms: 30
max_frame_age_seconds: 0.7
frame_buffer_size: 1
half: true
```

Lý do bắt đầu với batch 2: RTX 4050 Laptop chỉ có khoảng 6 GiB VRAM. Benchmark lần lượt batch 1, 2, 4; chỉ thử 8 khi không OOM và latency p95 vẫn đạt mục tiêu. Nếu chưa cài CUDA hoặc cần kiểm tra contract trước, dùng `device: cpu`, batch 1, image size 640; kết quả đó chỉ là functional baseline, không phải realtime benchmark.

## 11. Việc cần xử lý trước Step 1

1. Tạo môi trường Python 3.11 riêng, không sửa môi trường Anaconda dùng chung.
2. Chọn và cung cấp checkpoint biển số thật tại `models/plate_detector.pt` hoặc đường dẫn cấu hình rõ ràng.
3. Ghi SHA-256, class names và nguồn/version của checkpoint.
4. Cài PyTorch CUDA tương thích theo matrix chính thức của bản PyTorch được chọn; xác nhận `torch.cuda.is_available() == True`.
5. Chọn một OpenCV distribution duy nhất; tránh cài đồng thời GUI và headless packages.
6. Tách/khóa requirements Sprint 02 sau khi xác minh wheel tương thích Python 3.11.

## 12. Các lệnh audit đã chạy

```powershell
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
python --version
python -c "...platform/sys metadata..."
python -c "...package versions..."
python -c "...torch CUDA status..."
python -c "...onnxruntime providers..."
python -c "...OpenCV build information..."
ffmpeg -version
ffprobe -version
python -m pip check
rg --files models -g "*.pt" -g "*.onnx" -g "*.engine"
python -m pytest -q
```

Không chạy `rtsp_smoke.py`, không mở camera thật, không tải model và không thay dependency.
