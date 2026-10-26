# Sprint 02 — Step 3: Realtime 6-Camera Detection Viewer

**Ngày:** 2026-10-23  
**Phạm vi:** viewer debug cho annotated YOLO frames. Không triển khai OCR, tracking hoặc database.

## Kết quả chức năng

- `/viewer` cung cấp lưới responsive 3 cột × 2 hàng cho 6 camera.
- Mỗi ô hiển thị camera ID, connection state, source type, AI FPS, detection count, frame sequence, latency và update time.
- Snapshot/MJPEG chỉ dùng annotated frame đã inference, không dùng raw live frame với detection cũ.
- Một `SharedInferenceWorker` và một YOLO instance phục vụ mọi API/client.
- Viewer không mở RTSP connection và không chạy inference.
- JPEG được encode một lần sau mỗi inference rồi cache; nhiều client dùng cùng bytes.
- Cache giữ tối đa một annotated frame cho mỗi camera.
- Camera offline hoặc annotated frame stale không được trả qua snapshot; JavaScript ẩn ảnh cũ.
- Production config được kiểm tra có đúng 6 nguồn `rtsp`.

## Kiến trúc annotated frame

```text
RTSP reader latest Frame
  -> BatchScheduler
  -> SharedInferenceWorker / YOLO
  -> DetectionResult for exact frame_seq
  -> copy + draw bounding boxes on that same frame
  -> resize to viewer_max_width
  -> encode JPEG once
  -> one AnnotatedFrame per camera
  -> snapshot / MJPEG / viewer clients
```

`render_detections()` tạo copy trước khi vẽ. Reader frame không bị thay đổi. Bounding box được vẽ trước khi resize, nên tọa độ luôn thuộc ảnh inference gốc.

## Source provenance

Hệ thống phân loại nguồn:

- `rtsp`;
- `video_file`;
- `offline_image`;
- `mock`.

Status, annotated cache, snapshot header và evidence manifest đều chứa `source_type`. Không trả URL nguồn qua API và không log credentials.

Integration test chạy `config/cameras.yaml` với `--require-rtsp`. Không dùng `input/`, demo video hoặc mock.

## API

| Endpoint | Mục đích |
|---|---|
| `GET /viewer` | Trang lưới 6 camera |
| `GET /cameras` | Connection + AI status |
| `GET /cameras/{camera_id}/snapshot` | Latest fresh annotated JPEG |
| `GET /cameras/{camera_id}/stream` | MJPEG annotated inference frames |
| `GET /metrics` | Reader, AI FPS, latency và error metrics |

Snapshot trả các header `X-Camera-ID`, `X-Frame-Seq`, `X-Source-Type`. MJPEG giới hạn bằng `viewer_fps`; client chậm chỉ đọc cache mới nhất, không tạo queue.

## Cấu hình viewer

```yaml
viewer_max_width: 1280
viewer_fps: 2
viewer_jpeg_quality: 80
viewer_stale_seconds: 5
```

Viewer là công cụ debug, không phải transcoding service. Chỉ chạy một Uvicorn process worker.

## Unit và API tests

Test mới bao phủ:

1. Renderer vẽ bounding box trên bản sao.
2. Empty detection không thay pixel.
3. Camera/frame sequence mapping.
4. Frame cũ không ghi đè frame mới.
5. Một record trên mỗi camera.
6. Source provenance bốn loại.
7. Snapshot annotated JPEG và metadata headers.
8. Offline camera trả snapshot 503.
9. Camera status chứa inference metadata.
10. Nhiều request viewer vẫn dùng cùng pipeline.
11. Production config có 6 nguồn RTSP, không phải `input/`.

Toàn bộ test Sprint 01–02:

```text
22 passed in 2.67s
```

Hai warning cũ còn tồn tại: Starlette/httpx deprecation và pytest cache `WinError 183`.

## Integration test 6 RTSP thật

Lệnh:

```powershell
python scripts/viewer_smoke.py --config config/cameras.yaml --timeout 75 --output data/debug/rtsp_viewer --require-rtsp
```

Kết quả:

```text
result=OK cameras=6 device=cpu total_ai_fps=2.359
```

| Camera | Source | Frame seq | Detections | Batch latency |
|---|---|---:|---:|---:|
| camera_01 | rtsp | 545 | 1 | 1564.63 ms |
| camera_02 | rtsp | 451 | 0 | 1564.63 ms |
| camera_03 | rtsp | 41 | 9 | 1564.63 ms |
| camera_04 | rtsp | 338 | 0 | 1564.63 ms |
| camera_05 | rtsp | 77 | 1 | 1568.62 ms |
| camera_06 | rtsp | 178 | 0 | 1568.62 ms |

Mỗi camera có annotated JPEG và SHA-256 riêng trong `data/debug/rtsp_viewer/manifest.json`. Detection count bằng 0 được giữ nguyên; hệ thống không tạo bounding box giả. Camera 03 có nhiều candidate với profile 960/0.25; cần đánh giá false positive/ROI ở bước tối ưu, không được coi cả chín box là biển số đúng.

## Bằng chứng snapshot

- `data/debug/rtsp_viewer/camera_01_frame_545.jpg`
- `data/debug/rtsp_viewer/camera_02_frame_451.jpg`
- `data/debug/rtsp_viewer/camera_03_frame_41.jpg`
- `data/debug/rtsp_viewer/camera_04_frame_338.jpg`
- `data/debug/rtsp_viewer/camera_05_frame_77.jpg`
- `data/debug/rtsp_viewer/camera_06_frame_178.jpg`
- `data/debug/rtsp_viewer/manifest.json`

Các file là frame trực tiếp từ 6 RTSP camera. Đây không phải ảnh `input/case_*.jpg`.

## Hiệu năng

- Device: CPU (`torch 2.13.0+cpu`).
- Total AI FPS quan sát: 2.359.
- Batch cuối: 4 frame.
- Average batch latency trong toàn thời gian startup/test: 892.56 ms.
- Batch latency cuối: 1564.63 ms.
- Inference errors: 0.

FPS từng camera khác nhau trong smoke test ngắn vì sáu decoder online lệch thời điểm và scheduler bắt đầu xử lý ngay khi từng camera có frame. Không tuyên bố đạt 5 FPS/camera.

## File thay đổi

- `app/inference/annotated_store.py`
- `app/inference/worker.py`
- `app/core/config.py`
- `app/streams/rtsp_reader.py`
- `app/services/alpr_service.py`
- `app/api/routes_cameras.py`
- `app/api/routes_metrics.py`
- `app/api/routes_viewer.py`
- `app/main.py`
- `app/schemas/camera.py`
- `config/settings.yaml`
- `tests/test_viewer.py`
- `tests/test_inference_worker.py`
- `scripts/viewer_smoke.py`
- `README.vi.md`

## Khởi động

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Mở `http://localhost:8000/viewer`.

## Vấn đề còn tồn tại

1. PyTorch đang CPU-only; viewer chỉ cập nhật khoảng tổng 2 FPS trên 6 camera.
2. Profile 960/0.25 từng bỏ sót biển nhỏ và có thể tạo false positive tùy góc camera.
3. Cần Python 3.11 + PyTorch CUDA rồi benchmark lại batch/profile trên RTX 4050.
4. Viewer không có authentication; chỉ dùng trong mạng phát triển tin cậy.
5. MJPEG phù hợp debug, không phù hợp phân phối video quy mô lớn.

Step 3 hoàn tất về chức năng và dừng trước Step 4.
