# Hệ thống Multi-RTSP ALPR

Đã hoàn thành Phase 1-2: cấu hình multi-NVR có kiểm tra, reader OpenCV/FFmpeg độc lập, buffer giới hạn ưu tiên frame mới, reconnect, shutdown an toàn, API camera/snapshot/metrics và SSE keepalive.

## Chạy local

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env
.venv\Scripts\uvicorn app.main:app --reload
```

Sửa URL camera trong `.env`. Có thể dùng đường dẫn video thay RTSP. Kiểm tra tại `http://localhost:8000/docs`.

Tạo video demo rồi đặt `CAMERA_01_URL=data/demo.mp4`:

```powershell
.venv\Scripts\python scripts/create_demo_video.py
```

```powershell
.venv\Scripts\python -m pytest -q
```

Đã tích hợp shared YOLO detector, CUDA và viewer cho 6 RTSP. Chưa tích hợp tracking, OCR, voting và lưu event; hiệu năng GPU thực tế được ghi trong báo cáo Sprint 02 Step 4.

Kiểm tra 4 decoder file độc lập:

```powershell
$env:ALPR_CAMERA_CONFIG='config/demo-cameras.yaml'
.venv\Scripts\python scripts/rtsp_smoke.py --seconds 10
.venv\Scripts\python scripts/probe_sources.py --config config/demo-cameras.yaml
```

`BatchScheduler` có round-robin, giới hạn FPS và loại frame cũ. Một shared YOLO worker sở hữu model và xử lý batch từ scheduler.

Chạy shared YOLO inference với 6 camera:

```powershell
python scripts/detect_rtsp.py --config config/cameras.yaml --camera-count 6 --profile balanced --duration 30 --batch-size 4 --target-fps 5
```

Các profile nghiên cứu: `notebook` (1600/0.10), `balanced` (1280/0.10), `fast` (960/0.25). Máy CPU-only không được kỳ vọng đạt 5 FPS/camera.

## Viewer 6 camera

Chạy đúng một Uvicorn worker để không nhân bản RTSP readers và YOLO:

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Mở `http://localhost:8000/viewer`. Viewer hiển thị annotated inference frames đồng bộ, không ghép box cũ lên live frame mới. API liên quan:

- `/cameras`
- `/cameras/{camera_id}/snapshot`
- `/cameras/{camera_id}/stream`
- `/metrics`

Kiểm chứng và lưu một annotated snapshot cho từng RTSP camera:

```powershell
python scripts/viewer_smoke.py --config config/cameras.yaml --require-rtsp
```

## Chạy bằng NVIDIA GPU (Sprint 02 Step 4)

Môi trường GPU được tách riêng tại `.venv-gpu` (Python 3.11). Trên máy benchmark RTX 4050:

```powershell
.\.venv-gpu\Scripts\Activate.ps1
$env:ALPR_DETECTOR_DEVICE = "0"
$env:ALPR_MAX_BATCH_SIZE = "1"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Không dùng nhiều Uvicorn worker vì mỗi process sẽ tạo pipeline/model riêng. Nếu cấu hình CUDA explicit nhưng CUDA lỗi, ứng dụng dừng và báo lỗi thay vì fallback CPU âm thầm. Kết quả benchmark và giới hạn hiện tại xem tại `docs/sprint02/S02-04_GPU_BENCHMARK_REPORT.md`.

### Cấu hình cuối Sprint 02

```yaml
max_batch_size: 1
scheduler_poll_ms: 2
detector_device: "0"
detector_image_size: 960
detector_confidence: 0.25
detector_half: false
viewer_fps: 2
```

Stability 5 phút đạt 27.274 AI FPS tổng, tương đương 4.539–4.552 FPS/camera; mục tiêu 5 FPS/camera chưa đạt. Xem `docs/sprint02/S02-05_FINAL_OPTIMIZATION_REPORT.md`.

Gán nhãn 12 frame RTSP trong `data/debug/gpu_quality/ground_truth.json`, sau đó tính precision/recall:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py --image-size 960 --confidence 0.25
```

## Dataset nghiệm thu detection Step 6

Dataset mới có 180 frame RTSP thật, 30 frame/camera, tại `data/debug/rtsp_quality_step6/`. Chỉnh `ground_truth.json`: dùng `status=no_plate` cho frame đã xác nhận không có biển, hoặc `status=labeled` và nhập toàn bộ `plate_boxes`. Giữ `unlabeled` nếu chưa kiểm tra.

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --image-size 960 --confidence 0.25
```

Scheduler deadline Step 6 đạt 29.997 FPS tổng ở target 5, nhưng metric thấp nhất vẫn là 4.998 FPS nên trạng thái nghiêm ngặt là `PERFORMANCE TARGET NOT MET`. Quality vẫn `PENDING` đến khi ground truth được người dùng xác nhận. Xem `docs/sprint02/S02-06_DETECTION_QUALITY_REPORT.md`.

## Gán nhãn ground truth bằng web UI

```powershell
.\.venv-gpu\Scripts\Activate.ps1
python scripts/annotate_ground_truth.py --host 127.0.0.1 --port 8765
```

Mở `http://127.0.0.1:8765/`. Kéo chuột để tạo box, kéo box để di chuyển, kéo góc để resize, và dùng nút `Không có biển` cho frame đã xác nhận không có biển. Prediction mặc định tắt.

Sau khi gán nhãn, đánh giá cả ba profile:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --all-profiles --output data/debug/rtsp_quality_step6/quality_metrics.json
```

Chi tiết: `docs/sprint02/S02-07_GROUND_TRUTH_REPORT.md`.



### Step 7: CLI, backup v? ki?m th?

Ch?y t? th? m?c project; kh?ng c?n kh?i ??ng RTSP ho?c YOLO:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/annotate_ground_truth.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --host 127.0.0.1 --port 8765
```

M? http://127.0.0.1:8765/. Box xanh l? nh?n th? c?ng; prediction v?ng ch? hi?n th? khi b?t t?y ch?n.
T?a ?? chu?t ???c ??i theo k?ch th??c ?nh g?c, k? c? khi canvas thu nh?.
Ti?n ?? hi?n th? t?ng v? t?ng camera. Nh?n L?u ho?c Ctrl+S tr??c khi chuy?n ?nh.
UI c?nh b?o khi r?i ?nh ho?c reload trang c? thay ??i ch?a l?u.
Kh?ng t? chuy?n ?nh ch?a g?n th?nh kh?ng c? bi?n; d?ng n?t Kh?ng c? bi?n ?? x?c nh?n r? r?ng.

M?i l?n l?u t?o backup phi?n b?n li?n tr??c t?i ???ng d?n ground truth v?i ?u?i
`.json.bak`, r?i thay file ch?nh atomically. L?i ghi gi? nh?n ?? l?u v? b?o l?i ?? th? l?i.
Ch? ch?y m?t annotation server v? m?t tab ch?nh s?a; kh?ng s?a JSON ??ng th?i.
?? ph?c h?i backup, d?ng server, sao ch?p file ch?nh ra ch? kh?c r?i ch?p n?i dung
backup v? ???ng d?n ground truth v? m? l?i server. Backup ch? gi? m?t phi?n b?n.
Kh?ng c?n backup khi ch? m?/xem ?nh; vi?c xem kh?ng ghi nh?n.

```powershell
.\.venv-gpu\Scripts\python.exe -B -m pytest -q
node tests/annotation_ui_check.cjs
```

Chi tiết cập nhật: `docs/sprint02/S02-07_ANNOTATION_TOOL_REPORT.md`.

## Cấu hình nghiệm thu cuối Sprint 02

Người dùng xác nhận kiểm tra trực quan đủ 180 ảnh: **Visual Detection Quality
Acceptance: PASS — User Verified (180 frames)**. **Quantitative Precision/Recall:
NOT MEASURED** trên đủ 180 ảnh. Không cần nhập GT boxes để công nhận nghiệm thu trực quan.

Cấu hình cuối: batch 1, CUDA explicit `0`, YOLO11m 960/0.25, FP32, viewer 2 FPS.
Camera FPS cap là **6 FPS/camera** để có dư địa đo thực tế ≥5; không đổi model/confidence.
Benchmark lịch sử 29.997 FPS tổng, minimum 4.998 tại cap 5 vẫn là NOT MET.

Chạy từ thư mục project, một worker:

```powershell
.\.venv-gpu\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Biến môi trường `ALPR_...` có thể ghi đè YAML; không đặt override khác cấu hình
nghiệm thu nếu muốn tái lập cùng kết quả. Mở `/viewer` trên cổng 8000.

Tái lập kiểm tra trên chính `ALPRService` và cấu hình YAML đang chạy:

```powershell
.\.venv-gpu\Scripts\python.exe -B scripts/final_acceptance_check.py --duration 300
```

Không chạy benchmark đồng thời với server realtime khác vì sẽ nhân đôi readers/model.
Artifact: `data/benchmarks/s02_final_stability300.json`. Kiểm tra chỉ thành công khi
mọi camera đạt ≥5 AI FPS, stability và HTTP/shutdown đạt.

`test.py` không còn username/password hard-code. Cung cấp `RTSP_HOST`,
`RTSP_USERNAME`, `RTSP_PASSWORD` qua môi trường hoặc nhập khi được hỏi;
password nhập tương tác được che bằng `getpass`. Không ghi secret vào source.

Báo cáo quyết định cuối: `docs/sprint02/SPRINT02_FINAL_ACCEPTANCE.md`.
