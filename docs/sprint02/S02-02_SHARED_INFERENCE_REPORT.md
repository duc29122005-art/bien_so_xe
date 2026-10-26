# Sprint 02 — Step 2: Shared YOLO Inference Report

**Ngày:** 2026-10-23  
**Phạm vi:** shared YOLO inference cho 6 RTSP camera. Không triển khai OCR, tracking, database hoặc video overlay.

## Kết quả

Step 2 đạt yêu cầu chức năng:

- Một worker thread duy nhất tạo và sở hữu một `YOLODetector`.
- Worker lấy batch trực tiếp từ `BatchScheduler`; không có inference queue tăng vô hạn.
- Ultralytics nhận batch ảnh NumPy BGR thật.
- Kết quả được ánh xạ theo đúng vị trí input sang `camera_id` và `frame_seq`.
- Result store chỉ giữ kết quả mới nhất và từ chối frame sequence cũ hơn.
- RTSP reader không chạy inference và không bị worker chặn.
- Lỗi load/inference được ghi vào state/metrics; không tạo detection giả.
- Startup và shutdown có trạng thái rõ ràng.
- Cả 6 RTSP camera online trong integration test.

## Kiến trúc

```text
6 RTSP readers
  -> bounded latest-frame buffers (capacity 1)
  -> fair BatchScheduler
  -> one SharedInferenceWorker thread
  -> one YOLODetector / YOLO11m instance
  -> latest DetectionResult per camera
```

Worker không có hàng đợi frame riêng. Khi CPU không theo kịp 25 FPS nguồn, reader ghi đè frame cũ trong buffer và scheduler lấy frame mới nhất. Camera offline có buffer rỗng và không chặn camera online.

## Model và device

| Thuộc tính | Giá trị |
|---|---|
| Checkpoint | `models/license-plate-finetune-v1m.pt` |
| SHA-256 | `d691f8d5e7709d2065b18a0e2bd75deaf08f6115cc0295cc3de7d0fd2eabcdae` |
| Model | YOLO11m fine-tuned |
| Class | `{0: 'License_Plate'}` |
| Device integration test | CPU |
| PyTorch | 2.13.0+cpu |
| CUDA available | No |

Không nhân bản model theo camera. Không tự cài lại PyTorch hoặc CUDA.

## Detection profiles

| Profile | Image size | Confidence | IoU |
|---|---:|---:|---:|
| notebook | 1600 | 0.10 | 0.40 |
| balanced | 1280 | 0.10 | 0.40 |
| fast | 960 | 0.25 | 0.40 |

Các profile là cấu hình nghiên cứu, chưa phải cấu hình tối ưu. Integration benchmark dùng `fast` để giới hạn thời gian CPU. Tiled detection không được bật.

## Metadata và result mapping

Mỗi `DetectionResult` chứa:

- `camera_id`;
- `frame_seq`;
- UTC receive timestamp;
- monotonic arrival timestamp;
- frame width/height;
- tuple detections;
- batch inference latency.

Detector bắt buộc trả số result bằng số frame. Mismatch tạo lỗi và batch không được ánh xạ một phần. `DetectionResultStore.publish()` không cho kết quả frame cũ ghi đè frame mới.

## Tests

Test mới bao phủ:

1. Detector factory chỉ được gọi một lần.
2. Batch nhiều camera.
3. Mapping `camera_id/frame_seq`.
4. Empty detections.
5. Camera offline không chặn camera khác.
6. Stale frame discard.
7. Bounded latest-frame buffer.
8. Inference exception không làm worker chết.
9. Graceful shutdown.
10. CPU fallback khi device là `auto`.
11. Model load failure có state `failed` và error rõ ràng.

Kết quả toàn bộ Sprint 01, Step 1 và Step 2:

```text
16 passed in 2.51s
```

Còn hai warning không làm test thất bại: Starlette/httpx deprecation và pytest cache `WinError 183`.

## Integration test thật

Điều kiện:

- 6 RTSP H.265, 1920×1080, 25 FPS;
- checkpoint YOLO11m thật và frame batch trực tiếp từ RTSP;
- profile `fast`, image size 960, confidence 0.25;
- target 5 FPS/camera;
- batch tối đa 4;
- cửa sổ đo 8 giây sau giai đoạn camera startup;
- CPU-only.

| Camera count | Online | Total AI FPS | Batch latency avg | Batch latency p95 | Errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.375 | 415.84 ms | 601.07 ms | 0 |
| 2 | 2 | 3.125 | 596.22 ms | 681.67 ms | 0 |
| 4 | 4 | 2.875 | 1301.49 ms | 1394.84 ms | 0 |
| 6 | 6 | 2.000 | 1519.03 ms | 1533.80 ms | 0 |

Lượt 6 camera cuối cùng:

```text
camera_01 submitted=3 processed=2 ai_fps=0.250
camera_02 submitted=3 processed=2 ai_fps=0.250
camera_03 submitted=4 processed=3 ai_fps=0.375
camera_04 submitted=4 processed=3 ai_fps=0.375
camera_05 submitted=3 processed=3 ai_fps=0.375
camera_06 submitted=3 processed=3 ai_fps=0.375
worker total_ai_fps=2.000 batch_size=4
latency_avg_ms=1519.03 latency_p95_ms=1533.80 errors=0
```

`submitted > processed` tại thời điểm chụp metrics nghĩa là một batch còn đang inference khi cửa sổ đo kết thúc. Không có queue tồn đọng. Buffer capacity 1 ghi đè frame cũ liên tục; số dropped lớn là hành vi low-latency dự kiến, không phải memory growth.

Các số trên xác minh inference trên frame RTSP thật, nhưng CLI Step 2 chưa lưu ảnh bounding box. Chúng là functional CPU measurements trong cửa sổ ngắn, không phải benchmark production. CPU không đạt target 5 FPS/camera.

## Bằng chứng ảnh RTSP riêng biệt

Sau khi phát hiện nhầm lẫn tên nguồn giữa dữ liệu offline và RTSP, `scripts/detect_debug.py` được mở rộng với `--camera-id`. Script lấy frame trực tiếp từ reader cấu hình, nhưng chỉ in `camera_id/frame_seq`, không in URL hoặc credentials.

Kiểm tra trực tiếp `camera_01`, frame sequence 8, profile notebook 1600/0.10:

```text
source=rtsp:camera_01:frame_seq=8 device=cpu detections=2
detection=1 bbox=(656.9, 661.6, 723.6, 719.6) confidence=0.6369 class_id=0
detection=2 bbox=(845.2, 160.8, 868.2, 181.4) confidence=0.6058 class_id=0
```

Cả hai bounding box nằm trên biển số xe trong frame RTSP. Ảnh được lưu tại `data/debug/camera_01_rtsp_yolo.jpg`. File `case_1_yolo_notebook_profile.jpg` vẫn chỉ là kết quả dữ liệu thử nghiệm offline và không được dùng làm bằng chứng RTSP.

## Metrics console

CLI in định kỳ:

- camera state;
- frames received;
- frames submitted/processed;
- buffer overwrites và stale frames;
- actual AI FPS theo camera;
- total inference FPS;
- batch size;
- batch latency cuối, trung bình và p95;
- inference error count.

Không in RTSP URL hoặc credentials.

## Module đã thay đổi

- `app/inference/worker.py`: shared worker, result store và metrics.
- `app/services/alpr_service.py`: nối stream, scheduler và worker vào lifecycle.
- `app/core/config.py`: batch mặc định 4.
- `config/settings.yaml`: batch mặc định 4.
- `scripts/detect_rtsp.py`: CLI realtime.
- `tests/test_inference_worker.py`: concurrency/mapping/lifecycle tests.
- `tests/test_detector.py`: CPU fallback test.
- `README.vi.md`: lệnh CLI và profiles.

RTSP reader không bị viết lại.

## Lệnh chạy 6 camera

```powershell
python scripts/detect_rtsp.py `
  --config config/cameras.yaml `
  --model models/license-plate-finetune-v1m.pt `
  --device auto `
  --profile balanced `
  --camera-count 6 `
  --duration 30 `
  --batch-size 4 `
  --target-fps 5
```

Để functional test nhanh trên CPU:

```powershell
python scripts/detect_rtsp.py --camera-count 6 --profile fast --duration 30 --batch-size 4 --target-fps 5
```

## Vấn đề trước tối ưu GPU

1. Cài môi trường Python 3.11 riêng.
2. Cài PyTorch CUDA tương thích driver; xác nhận `torch.cuda.is_available() == True`.
3. Benchmark lại batch 1, 2 và 4 trên RTX 4050 6 GiB.
4. Đo latency p50/p95 trong thời gian dài hơn, gồm thời gian frame chờ trước inference.
5. So sánh recall của `balanced` và `notebook`; profile `fast` đã bỏ sót biển nhỏ trong Step 1.
6. Cân nhắc ROI trước tiled detection để giảm false positive overlay và chi phí tính toán.

Step 2 dừng tại shared detection pipeline. Chưa hiển thị video bounding box; đó là Step 3.
