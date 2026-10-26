# Sprint 02 — Step 8: Detection Quality Results

Ngày: 2026-10-26. **PARTIAL — chưa đủ ground truth để nghiệm thu 180 frame / 6 camera.**

## Ground truth thực tế

File `data/debug/rtsp_quality_step6/ground_truth.json` chứa 180 frame nhưng chỉ
**1 frame đã xác nhận (0.56%)**, với 2 plate boxes. Còn 179 frame `unlabeled`,
không có frame `no_plate`. Vì vậy kết quả dưới đây chỉ áp dụng cho tập đã xác nhận,
không phải độ chính xác trên toàn bộ 180 frame.

Kiểm tra schema, trạng thái/box, tọa độ hữu hạn, kích thước ảnh, biên box,
tên ảnh duy nhất và mapping camera/frame bằng `AnnotationStore`: PASS.
SHA-256 ground truth tại thời điểm đánh giá:
`064b7c05ff7f94646084e1fac285d26bdbf61d342b3ea3781b60de08776cd099`.
Không sửa ground truth hoặc tự tạo nhãn.

| Camera | Tổng frame | Đã xác nhận | Unlabeled | GT boxes |
|---|---:|---:|---:|---:|
| camera_01 | 30 | 1 | 29 | 2 |
| camera_02 | 30 | 0 | 30 | 0 |
| camera_03 | 30 | 0 | 30 | 0 |
| camera_04 | 30 | 0 | 30 | 0 |
| camera_05 | 30 | 0 | 30 | 0 |
| camera_06 | 30 | 0 | 30 | 0 |
| Tổng | 180 | 1 | 179 | 2 |

## Phương pháp và khả năng tái lập

Tái sử dụng `scripts/evaluate_detection_quality.py`, bổ sung Precision/Recall/F1
vào breakdown camera bằng cùng công thức tổng hợp. Không thay logic matching.

Manifest có 540 bản ghi ảnh/profile, mỗi profile đủ cùng 180 raw images,
không trùng cặp ảnh/profile. Ba profile được đánh giá trên cùng frame đã xác nhận:
`camera_01_r14_f1178_raw.jpg`, camera_01, frame_seq 1178, ảnh gốc 1920×1080.
Đây là đánh giá predictions đã lưu, không chạy lại inference hoặc benchmark.

Matching greedy một-một theo thứ tự detections trong manifest, chọn GT chưa ghép
có IoU cao nhất; IoU ≥ 0.5 là TP. Detection không ghép là FP; GT không ghép là FN.
Mỗi GT chỉ được ghép một lần. Frame `unlabeled` bị loại hoàn toàn.
Với frame `no_plate`, mọi detection là FP; dataset được xác nhận hiện chưa có frame loại này.
IoU 0.5 để đánh giá khác IoU NMS 0.4 được lưu trong profile.

Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R).
Evaluator trả 0 khi mẫu số bằng 0. Camera không có frame được đánh giá ghi N/A,
không dùng 0% để biểu diễn dữ liệu chưa có.

```powershell
.\.venv-gpu\Scripts\python.exe -B scripts/evaluate_detection_quality.py `
  --manifest data/debug/rtsp_quality_step6/manifest.json `
  --ground-truth data/debug/rtsp_quality_step6/ground_truth.json `
  --all-profiles --iou 0.5 `
  --output data/debug/rtsp_quality_step6/quality_metrics_step8.json
```

## Kết quả theo profile — chỉ 1 frame đã xác nhận

| Profile | Frame đánh giá | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 960 / 0.25 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |
| 1280 / 0.10 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |
| 1600 / 0.10 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |

Không cộng TP qua ba profile: cùng hai GT được đánh giá ba lần riêng biệt.
100% trên một frame không đủ để tuyên bố model đạt chất lượng hoặc so sánh tổng quát.

## Kết quả từng camera

| Camera | Profile | Frame đánh giá | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| camera_01 | 960 / 0.25 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |
| camera_01 | 1280 / 0.10 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |
| camera_01 | 1600 / 0.10 | 1 | 2 | 0 | 0 | 100% | 100% | 100% |
| camera_02 | Cả ba | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| camera_03 | Cả ba | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| camera_04 | Cả ba | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| camera_05 | Cả ba | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| camera_06 | Cả ba | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

## Phân tích lỗi và biển nhỏ

Trên frame được xác nhận, cả ba profile có FP=0 và FN=0.
Không có trường hợp đã xác nhận model bỏ sót biển, hoặc frame có biển nhưng không
có detection. Không thể suy luận FP/FN trên 179 frame chưa gán nhãn,
kể cả khi prediction count bằng 0. Chưa có mẫu `no_plate` để đo false positives
trên cảnh âm tính. Chưa đủ dữ liệu so sánh chất lượng giữa sáu camera.

Hai box GT có kích thước khoảng 60.55×54.17 và 25.49×27.09 pixel trên ảnh gốc.
Box thứ hai là ví dụ biển kích thước nhỏ; nếu thu tỷ lệ 960/1920, kích thước tương ứng
khoảng 12.75×13.54 pixel trước các chi tiết letterbox/stride của model.
Không suy rộng thành kết quả cho toàn bộ nhóm biển nhỏ vì chỉ có một ví dụ như vậy.

| Profile | IoU box GT thứ nhất | IoU box GT thứ hai |
|---|---:|---:|
| 960 / 0.25 | 0.683635 | 0.646762 |
| 1280 / 0.10 | 0.749334 | 0.670926 |
| 1600 / 0.10 | 0.803217 | 0.613535 |

Cả hai box đều vượt ngưỡng 0.5 ở cả ba profile. Profile 1600 cải thiện IoU box đầu,
nhưng IoU box nhỏ thấp hơn hai profile còn lại. Không có bằng chứng tăng recall/F1
trong tập xác nhận hiện tại. Confidence tăng không đồng nghĩa chất lượng toàn tập tăng.

## Accuracy và throughput

Throughput tham chiếu từ báo cáo Step 6, không đo lại ở Step 8:

| Profile | F1 trên 1 frame | AI FPS tổng đã benchmark | Nguồn |
|---|---:|---:|---|
| 960 / 0.25 | 100% | 29.997 | Step 6, sau scheduler fix |
| 1280 / 0.10 | 100% | 15.900 | Step 4, được dẫn trong Step 6 |
| 1600 / 0.10 | 100% | 11.945 | Step 4, được dẫn trong Step 6 |

Các benchmark khác thời điểm/cấu hình thử; không coi là so sánh throughput có kiểm soát
được thực hiện lại trong lượt này. Ở profile 960, FPS camera thấp nhất 4.998,
vẫn **PERFORMANCE TARGET NOT MET** theo yêu cầu nghiêm ngặt ≥5 FPS/camera.

Khuyến nghị tạm thời giữ lựa chọn 960/0.25 vì throughput gần 30 FPS và chưa có
bằng chứng quality đủ mạnh để chuyển sang profile nặng hơn. Đây không phải nghiệm thu
accuracy hoặc đề nghị tự động đổi cấu hình. Production profile và các settings giữ nguyên.
Chỉ cân nhắc 1280/1600 khi nhãn đầy đủ chứng minh lợi ích recall/F1, đặc biệt trên biển nhỏ,
và người dùng chấp nhận đánh đổi throughput rồi xác nhận thay đổi.

## Tests và phần còn thiếu

```powershell
.\.venv-gpu\Scripts\python.exe -B -m pytest -q
node tests/annotation_ui_check.cjs
```

Regression: **33 passed**, một warning Starlette/httpx deprecation.
Tests evaluator kiểm tra Precision/Recall/F1 camera, one-to-one với duplicate detections,
FN khi không có detection, FP trên `no_plate`, loại `unlabeled` và ba profile.
JavaScript annotation check: PASS.

Để nghiệm thu toàn bộ dataset, người dùng cần xác nhận 179 frame còn lại,
sau đó chạy lại đúng lệnh trên. Chưa thể phân tích đáng tin cậy missed detections,
FP, biển nhỏ hoặc chênh lệch camera trên toàn tập. Không OCR, tracking, database,
fine-tuning hoặc thay model.
