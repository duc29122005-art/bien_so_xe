# Sprint 02 — Step 4: GPU Acceleration & Realtime Benchmark

**Ngày:** 2026-10-23  
**Phạm vi:** CUDA, YOLO11m và 6 RTSP thật; không OCR, tracking, database hay frontend mới.

## Kết luận

- **GPU integration: PASS.** RTX 4050 thật, CUDA tensor và checkpoint YOLO11m đều chạy thành công.
- **Realtime performance target: NOT MET.** Profile tốt nhất ổn định đạt 27.155 AI FPS tổng, khoảng 4.50–4.58 FPS/camera, chưa đạt 30 FPS.
- 6/6 RTSP online, inference errors 0, reconnect 0, latest-frame buffer không tăng vô hạn.
- Viewer Step 3 tiếp tục dùng chung một detector và tạo đủ 6 snapshot RTSP trên GPU.

## Môi trường

| Thành phần | Giá trị |
|---|---|
| OS | Windows |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9 |
| VRAM | 6141 MiB |
| Driver | 596.49 |
| `nvidia-smi` CUDA capability | 13.2 |
| Python CPU hiện hữu | 3.14.6, `D:\miniconda3\python.exe` |
| Python GPU riêng | 3.11.15, `.venv-gpu\Scripts\python.exe` |
| PyTorch CPU cũ | 2.13.0+cpu, CUDA unavailable |
| PyTorch GPU | 2.13.0+cu132, `torch.version.cuda=13.2` |
| Ultralytics | 8.4.184 |
| OpenCV được import | 5.0.0 |

GPU venv được tạo riêng; môi trường CPU không bị gỡ hoặc nâng cấp. CUDA tensor matrix multiplication và `torch.cuda.synchronize()` đã thành công. `pip check` báo không có dependency hỏng. Pip hiện cài cả `opencv-python` và `opencv-python-headless`; import `cv2` chọn 5.0.0. Đây là rủi ro đóng gói cần tách dependency GUI/headless ở bước bảo trì, nhưng không gây lỗi benchmark này.

Checkpoint bắt buộc: `models/license-plate-finetune-v1m.pt`, 40,507,749 bytes, SHA-256 `d691f8d5e7709d2065b18a0e2bd75deaf08f6115cc0295cc3de7d0fd2eabcdae`, class `License_Plate`.

## Thay đổi kỹ thuật

- CUDA explicit được kiểm tra sớm; yêu cầu `cuda:0`/`0` sẽ lỗi rõ ràng nếu CUDA không khả dụng, không fallback CPU âm thầm.
- Worker synchronize CUDA trước/sau inference để latency phản ánh GPU hoàn tất công việc.
- Bổ sung p50/p95 inference, frame-age p95 và actual batch-size metrics.
- FP32 là mặc định; FP16 chưa bật vì chưa hoàn tất đánh giá tương đương detection.
- Thêm JSON benchmark, GPU utilization/VRAM sampling và CSV tổng hợp.
- Thêm công cụ so sánh các profile trên cùng pixel của frame RTSP.

## Benchmark 6 RTSP

CPU baseline Step 3: 2.359 AI FPS tổng, batch cuối khoảng 1565 ms.

| Cameras | Profile | Batch config | Total AI FPS | p50/p95 batch | Actual batch | GPU avg | VRAM peak |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 960 / 0.25 | 4 | 8.944 | 51.11 / 78.29 ms | 2.00 | 2% | 575 MiB |
| 4 | 960 / 0.25 | 4 | 18.484 | 51.08 / 56.62 ms | 2.00 | 41% | 575 MiB |
| 6 | 960 / 0.25 | 1 | 27.129 | 21.98 / 27.60 ms | 1.00 | 32% | 377 MiB |
| 6 | 960 / 0.25 | 4 | 23.245 | 62.69 / 102.24 ms | 3.01 | 34.5% | 961 MiB |
| 6 | 960 / 0.25 | 8 | 27.228 | 52.28 / 91.92 ms | 3.01 | 73% | 1123 MiB |
| 6 | 1280 / 0.10 | 4 | 15.900 | 170.77 / 182.40 ms | 4.00 | 42% | 1865 MiB |
| 6 | 1600 / 0.10 | 4 | 11.945 | 263.10 / 274.96 ms | 4.00 | 35% | 2793 MiB |

`batch=8` chỉ gom được trung bình 3.01 frame do frame readiness/công bằng scheduler; nó không tạo batch 8 giả. `viewer_fps=2` không giới hạn AI FPS.

Lượt stability 60 giây, 6 camera, 960/0.25, batch 1:

- tổng 27.155 AI FPS;
- từng camera: 4.495–4.579 FPS;
- p50/p95: 21.91/28.29 ms;
- p95 frame age trước inference: 47 ms;
- GPU trung bình 42.75%, VRAM peak 377 MiB;
- inference errors 0, reconnect 0, stale scheduler drops 0.

Source FPS quan sát gần 25 FPS/camera; `dropped_frames` cao là hành vi mong đợi của latest-frame buffer khi chỉ lấy 5 AI FPS, không phải queue backlog. JPEG viewer vẫn giới hạn 2 FPS riêng.

JSON chi tiết nằm trong `data/benchmarks/`; bảng máy đọc được: `data/benchmarks/s02_gpu_benchmark_summary.csv`.

## Chất lượng detection trên frame RTSP

Đã chụp 12 raw frame thật: 2 thời điểm × 6 camera. Sáu profile 960/1280/1600 × confidence 0.10/0.25 được chạy trên chính các pixel đó. Tổng candidate tương ứng: 27, 21, 39, 32, 42, 31.

- Camera 01 và 05 tiếp tục có candidate; camera 03 có nhiều candidate ở mọi profile.
- Camera 02/04/06 phần lớn không có candidate; điều này không được coi mặc định là model lỗi.
- Ảnh 1600/confidence 0.10 phát hiện thêm candidate nhỏ nhưng giảm throughput rõ rệt và có nguy cơ FP.
- Chưa có ground-truth được người dùng xác nhận, vì vậy manifest đặt `manual_label_status=unreviewed`; không tự khai TP/FP/FN.

Bằng chứng: `data/debug/gpu_quality/manifest.json`, 12 ảnh `*_raw.jpg` và 72 ảnh annotated. Metadata chứa camera ID, frame sequence, `source_type=rtsp`, profile, timestamp và model SHA-256; không chứa RTSP URL/credentials.

Viewer GPU evidence: `data/debug/rtsp_viewer_gpu/manifest.json` và một JPEG cho mỗi camera. Cả sáu frame đã qua detector; detection counts lần lượt 1, 0, 7, 0, 2, 0.

## Tests

- CPU hiện hữu và GPU venv: mỗi môi trường `24 passed`, 2 warning không gây fail.
- CUDA tensor: PASS.
- YOLO checkpoint trên frame `rtsp:camera_01:frame_seq=6`: PASS, 1 detection, device 0.
- Explicit CUDA unavailable test: PASS; không fallback.
- Stability 60 giây: PASS.
- Viewer smoke 6 RTSP GPU: PASS.

Warnings còn lại: Starlette/httpx deprecation và pytest cache access. Không có OOM trong batch 1/4/8; exception/OOM vẫn đi qua error reporting của worker và không đổi camera/frame mapping.

## Profile đề xuất

Khởi đầu bằng **960, confidence 0.25, batch size 1, FP32, target 5 FPS/camera**. Đây là profile latency thấp và gần mục tiêu nhất, nhưng trạng thái vẫn là TARGET NOT MET. Batch 8 có throughput tương đương nhưng p95 cao hơn; 1280/1600 chỉ nên dùng khi review có nhãn chứng minh recall tăng đủ đáng kể.

Để đạt 30 FPS trong bước tối ưu kế tiếp: profile scheduler/decoder kỹ hơn, thử FP16 có kiểm tra quality, giảm chi phí annotation/JPEG trong benchmark thuần, và benchmark power mode của laptop. Không đổi model, TensorRT hay kiến trúc trong Step 4.

## Lệnh chạy GPU

```powershell
.\.venv-gpu\Scripts\Activate.ps1
$env:ALPR_DETECTOR_DEVICE = "0"
$env:ALPR_MAX_BATCH_SIZE = "1"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Mở `http://localhost:8000/viewer`.

## File thay đổi

- `.gitignore`
- `app/core/config.py`
- `app/services/alpr_service.py`
- `app/inference/detector.py`
- `app/inference/worker.py`
- `config/settings.yaml`
- `scripts/detect_rtsp.py`
- `scripts/rtsp_quality_compare.py`
- `tests/test_detector.py`
- `data/benchmarks/s02_gpu_benchmark_summary.csv` và JSON benchmark
- `README.vi.md`

Step 4 dừng tại đây; không bắt đầu OCR, tracking hay Sprint 03.
