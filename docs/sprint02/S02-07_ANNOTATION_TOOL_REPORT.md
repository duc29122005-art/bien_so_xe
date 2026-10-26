# Sprint 02 — Step 7: Annotation Tool

Ngày kiểm tra: 2026-10-26. Trạng thái: tool sẵn sàng; ground truth và quality vẫn PENDING.

## Phạm vi

Tái sử dụng `app/annotation/main.py`, `app/annotation/store.py` và tests hiện có.
Thêm entry point `scripts/annotate_ground_truth.py`; không tạo pipeline mới.
Không thay RTSP readers, scheduler, shared inference, detector, model hoặc viewer.
Không OCR, tracking, database hoặc tự gán nhãn.

## Khởi động PowerShell

Chạy từ `D:\congviec\viettel_logicstic\bien_so_xe`:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/annotate_ground_truth.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --host 127.0.0.1 --port 8765
```

Mở http://127.0.0.1:8765/. CLI hỗ trợ cả bốn tham số trên; đây cũng là giá trị mặc định.
Đường dẫn tương đối được tính từ thư mục chạy lệnh. Ảnh raw nằm cạnh manifest.
Không cần khởi động realtime service. Dùng một server và một tab chỉnh sửa.

## Giao diện

- Xem ảnh RTSP gốc; chọn một trong sáu camera hoặc tất cả; chuyển trước/sau.
- Kéo chuột để tạo nhiều box; chọn box để di chuyển, kéo góc để resize; Delete để xóa.
- Box được lưu theo tọa độ pixel ảnh gốc. Canvas thu nhỏ dùng tỷ lệ kích thước gốc/kích thước hiển thị.
- Giới hạn chuột trong ảnh; backend từ chối box ngoài ảnh, đảo tọa độ hoặc nhỏ hơn 2 pixel.
- Lưu bằng nút Lưu/Ctrl+S; tải lại nhãn từ JSON khi mở lại server/trang.
- Cảnh báo khi rời frame hoặc reload trang có nhãn chưa lưu. Lỗi lưu giữ nội dung chỉnh sửa để thử lại.
- Tiến độ tổng và từng camera hiển thị trên trang.
- Prediction màu vàng mặc định tắt, chọn được ba profile. Prediction không được nhập vào nhãn.

## Schema và lưu an toàn

Giữ object `instructions`, `frames`. Mỗi frame giữ `raw_image`, `camera_id`,
`frame_seq`, `status`, `scene_tags`, `plate_boxes` theo `[x1,y1,x2,y2]`.

- `unlabeled`: chưa xác nhận; không có box.
- `no_plate`: người dùng bấm xác nhận không có biển; không có box.
- `labeled`: người dùng xác nhận có biển; cần ít nhất một box.

Không tự đổi `unlabeled` thành `no_plate`. Lưu lại frame `no_plate` giữ nguyên trạng thái.
Kiểm tra mapping camera/frame giữa manifest và ground truth, tên trùng, đủ frame,
status, kích thước box, NaN/Infinity và trường request ngoài schema.

Mỗi lần lưu ghi file tạm, flush/fsync, tạo backup bản liền trước tại `<ground-truth>.bak`
(mặc định `ground_truth.json.bak`), rồi `os.replace` file chính.
Lỗi ghi trả HTTP 500 và khôi phục trạng thái bộ nhớ; file chính trước đó được giữ lại.
Backup giữ một phiên bản. Để phục hồi: dừng server, sao chép file chính ra chỗ khác,
chép backup về đường dẫn ground truth rồi mở lại server.
Không hỗ trợ chỉnh sửa đồng thời từ nhiều process/tab hoặc sửa JSON bên ngoài khi server đang chạy.

## Kiểm chứng

```powershell
.\.venv-gpu\Scripts\python.exe -B -m pytest -q
node tests/annotation_ui_check.cjs
```

- Regression trong `.venv-gpu`: **33 passed**, một warning Starlette/httpx deprecation.
- Tests Python bao phủ nhiều box, tọa độ gốc, biên ảnh, status, no-plate,
  save/reload, backup, lỗi commit, progress, mapping camera/frame, đường dẫn tùy chọn,
  input không hợp lệ và evaluator ba profile.
- Check JavaScript bằng Node, không thêm dependency: canvas hiển thị 960×540 cho ảnh
  1920×1080, tọa độ chuột đổi đúng; tạo nhiều box, move/resize/delete đạt;
  prediction mặc định tắt. Đây là kiểm tra handler với DOM giả lập, chưa phải browser E2E.
- Smoke process CLI thật tại `127.0.0.1:8765`: trang chính và progress HTTP 200,
  total 180, completed 0. Process smoke đã dừng sau kiểm tra.
- Hash ground truth trước/sau smoke giống nhau. Không ghi nhãn lên dataset thật.

## Bàn giao

180 frame vẫn `unlabeled`, 30 frame/camera. Người dùng gán toàn bộ biển nhìn thấy
hoặc xác nhận `no_plate` cho từng frame, sau đó mới chạy evaluator để nghiệm thu
Precision/Recall/F1. Step này dừng tại tool; chưa tuyên bố chất lượng detection đạt.
