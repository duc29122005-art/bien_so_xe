# Sprint 02 — Step 7: Ground Truth Annotation & Quality Evaluation

**Ngày:** 2026-10-23  
**Trạng thái:** Annotation tool hoàn thành; **QUALITY PENDING**.

## Kết quả

- Web UI local gán nhãn bằng chuột cho 180 frame RTSP.
- Hỗ trợ nhiều box, chọn/kéo, resize bốn góc và xóa box.
- Lọc camera, ảnh trước/sau, quay lại sửa nhãn đã lưu.
- Phân biệt `unlabeled`, `no_plate`, `labeled`.
- Prediction overlay mặc định tắt; người dùng chủ động bật và chọn profile.
- Tiến độ toàn bộ dataset và từng camera được cung cấp qua API.
- Lưu JSON atomically bằng file tạm và `os.replace`.
- Không khởi tạo RTSP reader, YOLO model hoặc realtime service.
- CPU và GPU regression: 30 passed.

Hiện có 0/180 frame được người dùng xác nhận, vì vậy không tính precision/recall/F1 và không tuyên bố quality đạt.

## Khởi động

```powershell
.\.venv-gpu\Scripts\Activate.ps1
python scripts/annotation_server.py
```

Mở `http://127.0.0.1:8010/`. Server chỉ bind localhost và chạy một worker.

## Thao tác UI

1. Chọn camera hoặc xem toàn bộ dataset.
2. Kéo trên ảnh để tạo box.
3. Click box rồi kéo để di chuyển; kéo ô vuông ở góc để resize.
4. Nhấn `Delete` hoặc nút đỏ để xóa box đang chọn.
5. Chọn `Đã gán box`, `Không có biển`, hoặc giữ `Chưa gán`.
6. `Ctrl+S` lưu box hiện tại. Có thể quay lại bất kỳ frame nào để sửa.
7. Chỉ bật `Prediction` sau khi đã tự xem ảnh nếu cần review model.

Nút `Không có biển` xóa box và lưu `no_plate`. `labeled` bắt buộc có ít nhất một box. `unlabeled` không được tính trong quality metrics.

## API

| Endpoint | Chức năng |
|---|---|
| `GET /` | Annotation UI |
| `GET /api/frames?camera_id=...` | Danh sách frame/nhãn |
| `GET /api/images/{raw_image}` | Ảnh RTSP gốc |
| `GET /api/predictions/{raw_image}` | Prediction overlay theo profile |
| `GET /api/progress` | Tiến độ tổng và từng camera |
| `PUT /api/annotations/{raw_image}` | Validate và lưu nhãn |

API không phục vụ path ngoài dataset. Box phải nằm trong 1920×1080, có chiều rộng/cao tối thiểu 2 pixel. Trạng thái và box phải nhất quán.

## Lưu trữ và tiếp tục công việc

File duy nhất được cập nhật là `data/debug/rtsp_quality_step6/ground_truth.json`. Mỗi lần lưu tạo `ground_truth.json.tmp`, flush nội dung rồi atomically replace file chính. Khi mở lại server, UI đọc trạng thái từ file này nên tiến độ không mất.

Tiến độ hiện tại:

| Camera | Hoàn thành | Tổng |
|---|---:|---:|
| camera_01 | 0 | 30 |
| camera_02 | 0 | 30 |
| camera_03 | 0 | 30 |
| camera_04 | 0 | 30 |
| camera_05 | 0 | 30 |
| camera_06 | 0 | 30 |
| **Tổng** | **0** | **180** |

## Đánh giá ba profile

Sau khi gán nhãn, chạy:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/evaluate_detection_quality.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --all-profiles `
  --output data/debug/rtsp_quality_step6/quality_metrics.json
```

Công cụ loại toàn bộ frame `unlabeled`, match one-to-one tại IoU ≥ 0.5, rồi trả TP/FP/FN, precision, recall, F1 và breakdown camera cho 960/.25, 1280/.10, 1600/.10.

Để review FP/FN, mở ảnh raw và bật overlay từng profile. Ưu tiên camera 03, cảnh nhiều xe máy/biển nhỏ, camera ít candidate, và trường hợp profile 960 không có box nhưng 1280/1600 có box. Overlay không làm thay đổi ground truth.

## Tests

Các test mới bao phủ:

- parse schema JSON;
- box trong/ngoài kích thước ảnh;
- nhiều box;
- `no_plate` và `labeled` rỗng;
- atomic save/reload;
- progress tracking;
- API/UI và prediction lookup;
- IoU;
- one-to-one TP/FP/FN;
- loại frame unlabeled;
- so sánh ba profile.

Kết quả:

```text
CPU: 30 passed
GPU: 30 passed
```

Hai warning cũ không gây fail: Starlette/httpx deprecation và pytest cache permission.

## File thay đổi

- `app/annotation/__init__.py`
- `app/annotation/store.py`
- `app/annotation/main.py`
- `scripts/annotation_server.py`
- `scripts/evaluate_detection_quality.py`
- `tests/test_annotation.py`
- `README.vi.md`
- `docs/sprint02/S02-07_GROUND_TRUTH_REPORT.md`

Không thay đổi RTSP reader, shared inference worker, detector hoặc viewer. Dừng tại đây để người dùng tiến hành gán nhãn; không triển khai OCR, tracking, database hoặc Sprint 03.
