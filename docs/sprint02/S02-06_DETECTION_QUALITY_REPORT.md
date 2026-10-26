# Sprint 02 — Step 6: Real RTSP Detection Quality & Final Acceptance

**Ngày:** 2026-10-23  
**Trạng thái:** Công cụ đánh giá hoàn thành; **QUALITY PENDING**; **PERFORMANCE TARGET NOT MET** theo ngưỡng nghiêm ngặt.

## Kết quả chính

- Thu 180 frame RTSP thật: 30 frame/camera, cách nhau 2 giây.
- Chạy ba profile trên cùng pixel: 540 evaluation và 540 ảnh annotated.
- Ground truth đã xác nhận: 0/180. Không tính precision, recall hoặc F1 khi chưa có nhãn.
- Scheduler deadline được sửa để không cộng dồn drift.
- Target 5, cửa sổ 120 giây: 29.997 FPS tổng; 4.998 FPS ở năm camera, 5.006 FPS ở camera 06.
- 6/6 camera online, reconnect 0, stale 0, inference errors 0.
- CPU và GPU regression: 26 passed.

## Dataset RTSP

Thư mục: `data/debug/rtsp_quality_step6/`.

| Camera | Raw frames | Profile evaluations |
|---|---:|---:|
| camera_01 | 30 | 90 |
| camera_02 | 30 | 90 |
| camera_03 | 30 | 90 |
| camera_04 | 30 | 90 |
| camera_05 | 30 | 90 |
| camera_06 | 30 | 90 |
| **Tổng** | **180** | **540** |

Tổng cộng 720 JPEG, khoảng 596 MB. Manifest chứa camera ID, frame sequence, `source_type=rtsp`, timestamp, 1920×1080 dimensions, raw/annotated filename, profile, confidence, detections và model SHA-256. Không chứa URL hoặc credentials. Không dùng thư mục `input/`.

Các frame lấy cách nhau 2 giây để giảm trùng lặp. Quan sát tập raw cho thấy có cảnh không có biển rõ, nhiều ô tô, nhiều xe máy, biển nhỏ, biển nghiêng/khuất và nhiều phương tiện. Scene tags vẫn cần người dùng xác nhận trong ground truth.

## Workflow ground truth

File cần chỉnh sửa: `data/debug/rtsp_quality_step6/ground_truth.json`.

Mỗi frame có ba trạng thái:

- `unlabeled`: chưa được xem xét, không đưa vào metrics;
- `no_plate`: người dùng xác nhận không có biển thật;
- `labeled`: người dùng đã nhập tất cả `plate_boxes` theo `[x1, y1, x2, y2]`.

Ví dụ:

```json
{
  "raw_image": "camera_03_r1_f10_raw.jpg",
  "camera_id": "camera_03",
  "frame_seq": 10,
  "status": "labeled",
  "scene_tags": ["motorcycle", "small_plate", "multiple_vehicles"],
  "plate_boxes": [[100, 200, 150, 230]]
}
```

Không dùng prediction làm ground truth. Sau khi gán nhãn, chạy cùng dataset:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --image-size 960 --confidence 0.25 `
  --output data/debug/rtsp_quality_step6/metrics_960_025.json
```

Đổi tham số thành `1280/0.10` và `1600/0.10` để so sánh profile. Công cụ tính TP/FP/FN tại IoU 0.5, precision, recall, F1 và breakdown từng camera. Hiện tại trả `quality_evaluation=PENDING reviewed_frames=0`.

## So sánh profile chưa có ground truth

| Profile | Candidate boxes / 180 frames | Evaluation-run latency/frame* | Realtime throughput tham khảo |
|---|---:|---:|---:|
| A — 960 / 0.25 | 325 | 50.52 ms | 29.997 FPS sau scheduler fix |
| B — 1280 / 0.10 | 545 | 51.55 ms | 15.900 FPS từ Step 4 |
| C — 1600 / 0.10 | 555 | 76.15 ms | 11.945 FPS từ Step 4 |

`*` Evaluation-run gồm đọc JPEG theo batch từ disk nên không thay cho realtime latency.

Candidate count không phải TP. Profile B/C tạo nhiều candidate hơn nhưng chưa thể kết luận tăng recall hay false positive. Không chọn profile theo accuracy khi chưa có nhãn.

Candidate theo camera:

| Camera | A 960/.25 | B 1280/.10 | C 1600/.10 |
|---|---:|---:|---:|
| camera_01 | 58 | 70 | 61 |
| camera_02 | 0 | 0 | 0 |
| camera_03 | 207 | 415 | 340 |
| camera_04 | 0 | 0 | 30 |
| camera_05 | 60 | 60 | 120 |
| camera_06 | 0 | 0 | 4 |

Camera 03 cần review FP/FN ưu tiên vì có nhiều xe máy và biển nhỏ. Camera 02/04/06 cần xác nhận `no_plate` hoặc missed detections theo từng frame; không mặc định detection count 0 là lỗi.

## FPS gap và scheduler

Trước sửa, scheduler dùng thời điểm submit thực làm mốc mới. Với sáu camera tuần tự, sai số trễ mỗi vòng được cộng vào deadline, tạo khoảng 4.54 FPS/camera dù GPU còn dư.

Sau sửa, deadline tăng theo chu kỳ lý tưởng; khi một lượt đến muộn, deadline kế tiếp không trượt theo thời điểm submit. Regression test mới xác minh ba lượt trễ không tích lũy drift.

Controlled target 7, 60 giây:

- 34.571 FPS tổng;
- 5.717–5.800 FPS/camera;
- p95 inference 28.91 ms;
- errors 0.

Điều này chứng minh giới hạn cũ là FPS cap/scheduler, không phải GPU throughput.

Target 5, 120 giây:

| Camera | Submitted | Processed | AI FPS | Reader FPS |
|---|---:|---:|---:|---:|
| camera_01 | 600 | 600 | 4.998 | 24.66 |
| camera_02 | 600 | 600 | 4.998 | 23.94 |
| camera_03 | 600 | 600 | 4.998 | 21.08 |
| camera_04 | 600 | 600 | 4.998 | 23.16 |
| camera_05 | 601 | 600 | 4.998 | 21.62 |
| camera_06 | 601 | 601 | 5.006 | 22.30 |

Tổng 29.997 FPS; p50/p95 22.75/29.30 ms; frame age p95 47 ms; E2E p95 78 ms; GPU 45%, VRAM 377 MiB, CPU 24%. Stale/reconnect/error đều 0. Viewer vẫn 2 FPS độc lập.

Theo tiêu chí tuyệt đối, năm camera có metric 4.998 < 5 nên ghi **PERFORMANCE TARGET NOT MET**. Khoảng thiếu là 0.002 FPS/camera và scheduler đã submit đúng 600 frame trong 120 giây; không nâng target ngầm trong cấu hình production.

## Regression và viewer

- CPU environment: 26 passed.
- GPU environment: 26 passed.
- Viewer smoke sau sửa: 6/6 RTSP, một shared CUDA detector, snapshot counts 1/0/7/0/2/0.
- Buffer vẫn capacity 1, không queue tăng vô hạn.
- Mapping camera/frame và source provenance tiếp tục được test.
- Graceful shutdown thành công.

Hai warning không gây fail: Starlette/httpx deprecation và pytest cache permission.

## Cấu hình đề xuất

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
```

Profile A vẫn là đề xuất tạm thời vì đạt gần 30 FPS. Quyết định quality cuối chỉ thực hiện sau khi người dùng gán nhãn 180 frame và so sánh precision/recall/F1 của A/B/C.

## Acceptance cuối

| Tiêu chí | Trạng thái |
|---|---|
| Dataset thật đủ 6 camera | PASS |
| 30 frame/camera | PASS |
| Workflow `unlabeled`/`no_plate`/`labeled` | PASS |
| So sánh cùng pixel ba profile | PASS |
| Regression tests | PASS |
| Realtime architecture không đổi | PASS |
| 5.000 FPS thực đo ở mọi camera | NOT MET (4.998 minimum) |
| Ground truth được người dùng xác nhận | PENDING |
| Precision/recall/F1 | PENDING |

Step 6 hoàn thành về công cụ và dữ liệu. Dừng tại bước cần người dùng xác nhận ground truth; không bắt đầu OCR, tracking hoặc Sprint 03.
