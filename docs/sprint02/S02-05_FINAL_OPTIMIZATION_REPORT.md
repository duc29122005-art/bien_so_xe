# Sprint 02 — Step 5: Final Optimization & Acceptance

**Ngày:** 2026-10-23  
**Phạm vi:** YOLO11m detection trên 6 RTSP; không OCR, tracking, database, TensorRT hoặc DeepStream.

## Trạng thái acceptance

- 6/6 RTSP online đồng thời: **PASS**.
- YOLO11m checkpoint thật trên CUDA: **PASS**.
- Một shared YOLO instance, mapping camera/frame, bounded latest-frame: **PASS**.
- Viewer dùng shared worker và đúng annotated inference frame: **PASS**.
- Inference errors/reconnect trong stability 5 phút: **0/0**.
- Regression tests: **25 passed** trên cả CPU và GPU environment.
- 5 AI FPS cho từng camera: **NOT MET**; thực tế 4.539–4.552 FPS/camera.
- Detection quality có ground truth: **PENDING**; template đã tạo nhưng chưa được người dùng gán nhãn.

Vì hai điều cuối chưa đạt, Sprint 02 đạt chức năng nhưng **chưa đạt toàn bộ acceptance hiệu năng/chất lượng**.

## Bottleneck đo được

Lượt instrumented trước tối ưu, 960/0.25, FP32, batch 1:

| Công đoạn | Số đo |
|---|---:|
| RTSP reader | 14.45–24.56 FPS tùy camera trong lượt ngắn |
| Scheduler collect | 0.048 ms trung bình |
| CUDA + YOLO preprocess/postprocess | 29.01 ms trung bình; p95 36.90 ms |
| Render/resize/JPEG | 19.28 ms trung bình; p95 23.01 ms |
| End-to-end p95 | 109 ms |
| Total AI FPS | 20.590 |

Scheduler lock/collect không phải bottleneck. Nút thắt là CUDA/YOLO và việc encode JPEG đồng bộ sau mỗi inference. Viewer chỉ phát 2 FPS nhưng worker trước đó encode gần 5 FPS/camera.

Sau khi throttle JPEG, 503 lượt encode không cần thiết bị bỏ trong 30 giây và throughput tăng lên 25.959 FPS. Tách polling 2 ms giảm độ trễ chờ nhưng tác động nhỏ/không ổn định vì worker phần lớn bận inference. FP16 đạt 26.725 FPS, không nhanh hơn FP32 ổn định và API `half` bị Ultralytics cảnh báo deprecated; không chọn FP16.

## Thay đổi source code

- `SharedInferenceWorker` đo scheduler, CUDA inference, annotation/JPEG, frame age và end-to-end latency.
- Cache annotation giới hạn theo `viewer_fps`; detection result vẫn cập nhật tới 5 FPS/camera.
- Annotation luôn dùng chính frame đã inference; không ghép box cũ với live frame mới.
- Lookup reader chuyển sang dictionary, tránh scan tuyến tính.
- Tách `scheduler_poll_ms=2` khỏi `batch_timeout_ms=30`.
- Thêm detection counter từng camera và reset đúng measurement epoch.
- Thêm regression test cho reset epoch.
- Thêm công cụ tạo ground truth và tính precision/recall theo IoU.

## Benchmark trước/sau

| Cấu hình | Total AI FPS | p50/p95 inference | E2E p95 |
|---|---:|---:|---:|
| Instrumented trước tối ưu | 20.590 | 28.39 / 36.90 ms | 109 ms |
| JPEG throttle | 25.959 | 27.50 / 37.26 ms | 94 ms |
| Poll 2 ms | 26.265 | — / 36.87 ms | — |
| FP16 trial | 26.725 | — / 37.38 ms | — |
| FP32 stability 300 giây | **27.274** | **26.19 / 34.91 ms** | **94 ms** |

So với best Step 4 là 27.155 FPS, cấu hình cuối tăng nhẹ lên 27.274 FPS và giảm chi phí JPEG trong pipeline viewer. Biến thiên GPU/laptop khiến benchmark ngắn không phù hợp để tuyên bố mức tăng lớn.

## Stability 5 phút

Chỉ reset metrics sau khi cả sáu camera online. File nguồn: `data/benchmarks/s02_step5_stability300_valid.json`.

| Camera | Reader FPS | AI FPS | Processed | Detections | Stale | Reconnect |
|---|---:|---:|---:|---:|---:|---:|
| camera_01 | 24.91 | 4.546 | 1364 | 2561 | 0 | 0 |
| camera_02 | 24.68 | 4.552 | 1366 | 0 | 0 | 0 |
| camera_03 | 23.41 | 4.546 | 1364 | 10414 | 0 | 0 |
| camera_04 | 24.33 | 4.546 | 1364 | 0 | 0 | 0 |
| camera_05 | 23.64 | 4.546 | 1364 | 2721 | 0 | 0 |
| camera_06 | 23.95 | 4.539 | 1362 | 1 | 0 | 0 |

Tổng AI FPS 27.274; inference p50/p95 26.19/34.91 ms; frame age p95 47 ms; E2E p95 94 ms. GPU utilization trung bình 44%, VRAM peak 377 MiB, CPU cuối kỳ 33.2%. Inference errors 0. Reconnect 0. Average actual batch 1.0.

Reader `dropped_frames` bằng khoảng tổng frame nhận trừ frame cuối do `LatestFrameBuffer(capacity=1)` chủ động thay frame cũ. Đây là bounded drop để tránh latency, không phải queue tăng vô hạn.

## Chất lượng detection

Bộ 12 frame RTSP thật tại `data/debug/gpu_quality/` đã được xem xét về phạm vi cảnh:

- camera 01/05: nhiều ô tô, biển nhỏ và một số góc nghiêng;
- camera 03: rất nhiều xe máy/biển nhỏ, giải thích số candidate cao;
- camera 02/06: vùng quan sát gần như không có biển rõ trong snapshot;
- camera 04: nhiều xe máy nhưng nhiều biển quay khuất/xa.

Hai profile 960/0.25 và 1280/0.10 đã chạy trên cùng pixel. Không tuyên bố profile nào chính xác hơn vì chưa có box ground truth. File `data/debug/gpu_quality/ground_truth.json` chứa 12 mục `reviewed=false`; người dùng điền `scene_tags`, `plate_boxes`, đổi `reviewed=true`, rồi chạy:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py --image-size 960 --confidence 0.25
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py --image-size 1280 --confidence 0.10
```

Script tính TP/FP/FN, precision và recall tại IoU 0.5. Hiện trạng: `quality_evaluation=PENDING reviewed_frames=0`.

## Viewer và regression

Viewer smoke sau tối ưu: 6/6 nguồn `rtsp`, device CUDA 0, snapshot mỗi camera, counts 2/0/8/0/2/0. Không dùng ảnh `input/`. Graceful shutdown hoàn tất sau benchmark.

CPU environment: 25 passed. GPU environment: 25 passed. Hai warning cũ không gây fail: Starlette/httpx deprecation và pytest cache permission.

## Cấu hình triển khai đề xuất

```yaml
max_batch_size: 1
batch_timeout_ms: 30
scheduler_poll_ms: 2
detector_device: "0"
detector_image_size: 960
detector_confidence: 0.25
detector_iou: 0.40
detector_half: false
viewer_fps: 2
viewer_max_width: 1280
```

Chỉ chạy một Uvicorn worker. Mục tiêu 30 FPS chưa đạt; bottleneck còn lại là YOLO/pre/postprocess cùng chi phí annotation định kỳ, không phải queue, mapping hay RTSP acquisition. Không thay model/kiến trúc trong Step 5.

## Artifacts

- `data/benchmarks/s02_step5_before_after.csv`
- `data/benchmarks/s02_step5_before.json`
- `data/benchmarks/s02_step5_after_jpeg_throttle.json`
- `data/benchmarks/s02_step5_after_poll.json`
- `data/benchmarks/s02_step5_fp16.json`
- `data/benchmarks/s02_step5_stability300_valid.json`
- `data/debug/gpu_quality/ground_truth.json`
- `data/debug/rtsp_viewer_step5/manifest.json`

Step 5 kết thúc tại đây; không bắt đầu sprint tiếp theo.
