# Sprint 02 — Final Acceptance

Ngày: 2026-10-26 (Asia/Bangkok).

## Quyết định nghiệm thu

**Đề xuất đóng Sprint 02 cho mục tiêu detection hiện tại.** Các blocker kỹ thuật
cuối đã xử lý và kiểm tra trên cấu hình cuối. Không bắt đầu Sprint 03.

| Hạng mục | Kết quả |
|---|---|
| Functional Acceptance | PASS |
| Visual Detection Quality Acceptance | **PASS — User Verified (180 frames)** |
| Quantitative Precision/Recall | **NOT MEASURED** |
| Realtime Performance Acceptance | PASS — minimum 5.086667 AI FPS/camera |
| Stability Acceptance | PASS — 300 giây trên cấu hình cuối |
| Credentials hard-code trong `test.py` | Đã loại bỏ |
| Regression tests | PASS — 33 passed |

## Detection Quality Acceptance

Người dùng xác nhận đã trực tiếp kiểm tra bằng mắt **toàn bộ 180 ảnh RTSP** trong
bộ dữ liệu đánh giá và chấp nhận kết quả phát hiện/khoanh vùng biển số YOLO11m
cho mục tiêu hiện tại.

**Visual Detection Quality Acceptance: PASS — User Verified (180 frames).**

Không tiếp tục yêu cầu gán nhãn thủ công 180 ảnh để nghiệm thu trực quan.
Xác nhận mới thay thế phạm vi `gpu_quality` hẹp hơn được ghi trong báo cáo cũ.
Không sửa ground truth, tạo nhãn giả hoặc lấy predictions làm GT.

**Quantitative Precision/Recall: NOT MEASURED** trên đủ 180 ảnh; F1 toàn dataset
cũng chưa đo. Không tuyên bố 100%. Metrics cục bộ Step 8 không đại diện toàn tập.

Khi bắt đầu lượt cuối: 1 `labeled`, 1 `no_plate`, 178 `unlabeled`.
SHA-256 ground truth trước/sau lượt kiểm tra không đổi:
`528233980e096ee8852cb95787617648db2726c96e236124ce1befb13c0c47da`.
File đã thay đổi trước lượt này so với snapshot Step 8; agent không ghi vào ground truth.

## Blocker credentials

Đã bỏ literal username/password và host khỏi `test.py`.
Script nhận `RTSP_HOST`, `RTSP_USERNAME`, `RTSP_PASSWORD` qua môi trường hoặc hỏi nhập;
password nhập tương tác dùng `getpass`. Kiểm tra AST không còn literal gán cho
`USERNAME`/`PASSWORD`. Quét mẫu URL có userinfo trong source/config/docs/tests/notebook
không thấy candidate. Không chép giá trị secret vào báo cáo.

Phạm vi xử lý là source hiện tại. Không có `.git` tại workspace, không chứng nhận
lịch sử/bản sao đã từng chia sẻ sạch secret; chưa thay credential trên thiết bị ngoài.

## Cấu hình runtime và benchmark

Đã đồng bộ `config/settings.yaml`, `config/cameras.yaml` và kiểm tra cấu hình hiệu lực:

| Tham số | Giá trị |
|---|---|
| Model | YOLO11m fine-tuned, `models/license-plate-finetune-v1m.pt` |
| Class | License_Plate |
| GPU device | CUDA `0` explicit, RTX 4050 Laptop |
| Image size / confidence | 960 / 0.25 |
| NMS IoU | 0.40 |
| Precision | FP32, half=false |
| Batch | 1 |
| Scheduler poll | 2 ms |
| Camera FPS cap | **6 FPS/camera**, cả sáu camera |
| Latest-frame buffer | Capacity 1 |
| Viewer | 2 FPS |

Batch chuyển 4 thành 1, device `auto` thành `0` theo cấu hình benchmark GPU.
Cap chuyển 5 thành 6 để có dư địa cho yêu cầu **AI FPS thực tế ≥5/camera**.
Không hạ tiêu chí nghiệm thu, không thay model/confidence hoặc thuật toán pipeline.
Checkpoint SHA-256 trong artifact cuối khớp checkpoint đã duyệt:
`d691f8d5e7709d2065b18a0e2bd75deaf08f6115cc0295cc3de7d0fd2eabcdae`.

## Realtime Performance Acceptance

Script mới `scripts/final_acceptance_check.py` chạy chính `ALPRService(load_settings())`,
không tạo cấu hình riêng nhanh hơn ứng dụng. Chờ đủ sáu RTSP online/annotated fresh,
reset metrics, đo 300 giây. Không chạy tests tranh GPU trong cửa sổ đo.

Artifact: `data/benchmarks/s02_final_stability300.json`.
Progress: `data/benchmarks/s02_final_stability300.progress.log`.
Kết quả script: exit 0, strict_performance_pass/stability_pass/shutdown_pass đều true.

| Camera | Processed / 300 giây | AI FPS |
|---|---:|---:|
| camera_01 | 1526 | 5.086667 |
| camera_02 | 1539 | 5.130000 |
| camera_03 | 1537 | 5.123333 |
| camera_04 | 1537 | 5.123333 |
| camera_05 | 1540 | 5.133333 |
| camera_06 | 1539 | 5.130000 |
| **Tổng** | **9218** | **30.726667** |

Minimum chính xác: **5.086666666666667 ≥5**, không dựa vào làm tròn.
**PASS** cho FPS trung bình từng camera trong cửa sổ 300 giây;
không cam kết mỗi cửa sổ một giây hoặc mọi điều kiện tải tương lai.

| Metric | Giá trị |
|---|---:|
| Inference p50 / p95 | 23.902 / 35.006 ms |
| Frame age p95 | 78 ms |
| End-to-end p95 | 110 ms |
| Annotation p95 | 22.378 ms |
| Average actual batch | 1.0 |

Latency lấy từ snapshot cuối, deque worker giữ tối đa 1000 mẫu gần nhất;
không phải latency toàn bộ 9218 frames. FPS/counts tính toàn cửa sổ.
Không tự đặt ngưỡng latency chưa được thống nhất.

**Benchmark lịch sử giữ nguyên:** `s02_step6_target5_deadline120.json`, cap 5,
120 giây: **29.997 AI FPS tổng**, minimum **4.998 <5**, trạng thái **NOT MET**.
Không sửa artifact cũ hoặc làm tròn thành PASS. Lượt cuối là kết quả riêng trên cap 6.

## Functional và Stability Acceptance

- Cả 30 mẫu cách nhau khoảng 10 giây: đủ sáu camera online và annotated fresh.
- Buffer length tối đa 1, capacity 1; không tích lũy backlog.
- Reconnect delta trong cửa sổ=0, inference errors=0, scheduler stale drops=0.
- Một shared worker/model trên CUDA; regression tiếp tục kiểm tra batch ordering,
  camera/frame mapping, older-frame rejection và renderer dùng đúng ảnh inference.
- `/viewer`, `/metrics`, `/cameras` và cả sáu snapshot trả HTTP 200 trên service live.
- Graceful shutdown PASS: worker stopped và mọi reader thread đã dừng.

**Functional PASS; Stability PASS 300 giây trên cấu hình cuối.**
Online/fresh lấy mẫu 10 giây, không phải telemetry liên tục; counters reconnect/error
bao phủ cửa sổ. Không suy rộng 5 phút thành soak dài hạn.
HTTP dùng TestClient gắn trực tiếp service thật, chưa chạy browser E2E/load nhiều client.
Cache annotation viewer 2 FPS hoạt động trong benchmark; không có browser tải MJPEG đồng thời.

## Regression và kiểm tra bảo toàn

Chạy sau stability:

```powershell
.\.venv-gpu\Scripts\python.exe -B -m pytest -q
node tests/annotation_ui_check.cjs
```

- **33 passed**, một Starlette/httpx deprecation warning; không có test fail.
- JavaScript check PASS: tọa độ ảnh thu nhỏ, nhiều box, move/resize/delete, overlay mặc định tắt.
- Syntax/security check `test.py` và script acceptance: PASS.
- Assert cấu hình batch=1/device=0/960/0.25/FP32, sáu cap=6: PASS.
- Ground truth hash trước/sau không đổi. Model hash khớp.

## Khởi động và tái lập

Từ thư mục project, chỉ một Uvicorn worker:

```powershell
.\.venv-gpu\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Mở http://127.0.0.1:8000/viewer. Để đo lại, dừng server trước rồi chạy:

```powershell
.\.venv-gpu\Scripts\python.exe -B scripts/final_acceptance_check.py --duration 300
```

Không chạy nhiều pipeline/model đồng thời. Biến môi trường `ALPR_...` có thể ghi đè YAML;
artifact lưu cấu hình hiệu lực để kiểm tra. README.vi.md đã cập nhật cấu hình và lệnh chạy.
Service benchmark đã được dừng sau kiểm tra.

## Bàn giao

Các blocker được yêu cầu đã hoàn tất: credentials hard-code trong `test.py`, đồng bộ
cấu hình runtime/benchmark, ≥5 FPS/camera, stability 300 giây và regression.
Nghiệm thu trực quan đủ 180 frame được ghi nhận theo xác nhận người dùng.
Quantitative Precision/Recall vẫn **NOT MEASURED**, không phải blocker của nghiệm thu trực quan.

**Đề xuất đóng Sprint 02 theo phạm vi hiện tại. Dừng, không mở Sprint 03.**
