# Sprint 02 — Step 1: YOLO Model Integration Report

**Ngày:** 2026-10-23  
**Phạm vi:** tích hợp detector biển số. Không triển khai OCR, tracking, database hoặc dashboard.

## Notebook đã đọc

Notebook: `notebook/testcase1-bsxe (1).ipynb`.

Notebook dùng:

- repository: `morsetechlab/yolov11-license-plate-detection`;
- checkpoint: `license-plate-finetune-v1m.pt`;
- Ultralytics YOLO;
- confidence 0.10;
- full-image inference tại `imgsz=1600`;
- bốn tile 60% chiều rộng/chiều cao tại `imgsz=1280`;
- NMS IoU 0.40 sau khi đổi tọa độ tile về ảnh gốc;
- geometry filter: box lớn hơn 5 px, aspect ratio 0.45–8.0, chiều rộng và chiều cao tương đối tối thiểu 0.5%.

Notebook xử lý ảnh tĩnh, xóa output và chứa cả PaddleOCR. Step này chỉ chuyển detector YOLO và geometry filter. Không sao chép pipeline Kaggle, tiled detection hoặc OCR vào realtime loop.

## Checkpoint thực tế

| Thuộc tính | Giá trị |
|---|---|
| File | `models/license-plate-finetune-v1m.pt` |
| Nguồn | Hugging Face repository nêu trên |
| Kích thước | 40,507,749 bytes |
| SHA-256 | `d691f8d5e7709d2065b18a0e2bd75deaf08f6115cc0295cc3de7d0fd2eabcdae` |
| Ultralytics task | `detect` |
| YOLO scale | `m` |
| Classes | 1 |
| Class names | `{0: 'License_Plate'}` |
| Strides | 8, 16, 32 |

Checkpoint load thành công bằng Ultralytics 8.4.129. `.gitignore` loại `*.pt`, `*.onnx` và `*.engine`; weight không được đưa vào Git.

## Môi trường inference

- GPU vật lý: NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB VRAM.
- Driver: 596.49.
- PyTorch: 2.13.0+cpu.
- `torch.cuda.is_available()`: `False`.
- Device thực tế của lần kiểm tra: `cpu`.

Không tuyên bố GPU inference hoạt động. `device: auto` tự chọn `cpu` trong môi trường hiện tại.

## Tích hợp detector

`app/inference/detector.py` cung cấp:

- một `YOLODetector` sở hữu một instance Ultralytics YOLO;
- batch input là danh sách ảnh NumPy BGR;
- output giữ thứ tự 1:1 với batch input;
- `Detection` gồm bounding box trên ảnh gốc, confidence và class ID;
- empty detection hợp lệ;
- clipping bounding box theo kích thước ảnh;
- weak geometry filter tương thích notebook;
- cấu hình device, confidence, image size, IoU và max detections;
- lỗi backend được bọc bằng `RuntimeError` có loại lỗi, không đưa dữ liệu ảnh/URL vào thông báo.

Realtime profile ban đầu:

```yaml
detector_image_size: 960
detector_confidence: 0.25
detector_iou: 0.40
detector_device: auto
```

Notebook comparison profile vẫn được cấu hình:

```yaml
notebook_confidence: 0.10
notebook_full_image_size: 1600
notebook_tile_image_size: 1280
```

Tiled detection chưa được đưa vào realtime MVP vì mỗi frame sẽ cần năm lượt inference trước batching.

## Inference thực tế

Ảnh kiểm tra: `input/case_1.jpg`, **dữ liệu thử nghiệm offline**, không phải frame lấy trực tiếp từ 6 RTSP camera cấu hình.

Kết quả realtime profile 960 / 0.25:

```text
device=cpu detections=0
```

Kết quả notebook full-image profile 1600 / 0.10:

```text
device=cpu detections=2
detection=1 bbox=(987.7, 873.5, 1090.3, 949.5) confidence=0.5997 class_id=0
detection=2 bbox=(167.9, 1129.7, 216.3, 1176.9) confidence=0.4805 class_id=0
```

Detection thứ nhất bao đúng biển số. Detection thứ hai là false positive trên biểu tượng giao diện video. Điều này cho thấy profile 960/0.25 bỏ sót biển nhỏ trong ảnh 2208×1242, còn profile notebook tăng recall nhưng cần ROI hoặc hậu xử lý để loại overlay.

Ảnh debug thành công: `data/debug/case_1_yolo_notebook_profile.jpg`.

Lần kiểm tra Step 1 này chỉ xác minh checkpoint trên dữ liệu offline. Nó không phải bằng chứng detection trực tiếp trên RTSP. URL và credentials không xuất hiện trong log.

## Unit tests

Đã thêm test cho:

- checkpoint không tồn tại;
- model chỉ load một lần;
- batch mapping;
- empty detections;
- multiple detections;
- bounding-box clipping;
- detector exception.

Kết quả toàn bộ Sprint 01 + Sprint 02:

```text
11 passed in 2.31s
```

Hai warning còn tồn tại: Starlette/httpx deprecation và lỗi tạo pytest cache `WinError 183`. Không test nào thất bại.

## File đã thay đổi

- `app/inference/detector.py`
- `app/core/config.py`
- `config/settings.yaml`
- `scripts/detect_debug.py`
- `tests/test_detector.py`
- `requirements.txt`
- `.gitignore`
- `docs/sprint02/S02-01_MODEL_REPORT.md`

Checkpoint mới nằm tại `models/license-plate-finetune-v1m.pt` nhưng được Git bỏ qua.

## Vấn đề còn tồn tại trước Step 2

1. PyTorch hiện là CPU-only; chưa benchmark realtime trên RTX 4050.
2. Profile realtime 960/0.25 bỏ sót biển nhỏ trong ảnh kiểm tra.
3. Profile 1600/0.10 phát hiện đúng biển nhưng có false positive từ video overlay.
4. Detector chưa được nối vào inference worker chạy cùng `BatchScheduler`; Step 1 chỉ hoàn thiện adapter và kiểm chứng model.
5. Chưa benchmark batch 1/2/4, latency p50/p95, RAM/VRAM hoặc tải đồng thời 6 camera.
6. Tiled detection chưa tích hợp; chỉ nên thêm nếu benchmark full-frame/ROI không đạt recall.

## Lệnh kiểm chứng chính

```powershell
python -c "from ultralytics import YOLO; YOLO('models/license-plate-finetune-v1m.pt')"
certutil -hashfile models/license-plate-finetune-v1m.pt SHA256
python scripts/detect_debug.py --input input/case_1.jpg --output data/debug/case_1_yolo.jpg
python scripts/detect_debug.py --input input/case_1.jpg --output data/debug/case_1_yolo_notebook_profile.jpg --confidence 0.10 --image-size 1600
python -m pytest -q
```
