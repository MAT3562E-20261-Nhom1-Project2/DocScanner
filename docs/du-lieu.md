# Bộ dữ liệu

Dự án dùng hai bộ dữ liệu:

- **Bộ tự chụp** (mục chính của tài liệu này): ảnh tài liệu do nhóm tự chụp bằng điện thoại, nhãn 4 góc gán tay.
- **SmartDoc 2015 - Challenge 1** (mục cuối): bộ dữ liệu công khai, dùng để mở rộng tập đánh giá và thử độ bền.

Ảnh, nhãn và cách chia tập nằm chung một bộ dữ liệu trên Hugging Face Hub (https://huggingface.co/datasets/Prj2-DocScanner/DocScanner), giấy phép CC BY-NC 4.0. Lệnh `python scripts/download_data.py` tải bộ dữ liệu rồi dựng `data/raw/`, `data/annotations/` và `data/split.json` như mô tả dưới đây; repo không chứa dữ liệu.

Trên Hub, mỗi tập có một thư mục (`dev/`, `test/`) gồm ảnh và `metadata.jsonl`, mỗi dòng là một ảnh kèm nhãn. Trường `level` trên Hub tương ứng với `group` trong file nhãn ở `data/annotations/`, `file_name` tương ứng với `image`; các trường còn lại giữ nguyên tên.

## Nội dung

- **Quy mô:** 160 ảnh của 40 tờ tài liệu.
- **Ảnh:** JPEG, cạnh dài 1280 px (phần lớn 960×1280 hoặc 1280×960).
- **Nhóm tài liệu:** 4 nhóm, mỗi nhóm 10 tờ:
  - `handwritten`: viết tay, D01–D10.
  - `receipts`: hoá đơn, D11–D20.
  - `textbook_pages`: trang sách, D21–D30.
  - `printed_a4`: A4 in, D31–D40.
- **Mức khó:** mỗi tờ chụp ở 4 mức, khó dần. Mỗi mức khó theo một kiểu khác nhau:

| mức | điều kiện chụp |
|---|---|
| S1 | gần, thẳng |
| S2 | xoay nghiêng mạnh |
| S3 | chụp xa, tờ giấy nhỏ trong khung |
| S4 | điều kiện xấu: bóng đổ, thiếu sáng, nền có vật khác |

## Nhãn

Sau khi tải, mỗi ảnh có một file json cùng tên trong `data/annotations/`. Các trường:

- `group` là mức khó, `S1` đến `S4`.
- `doc` là mã tờ, ví dụ `D11`.
- `model_size` chỉ có ở nhóm `printed_a4` (A4, `[2100, 2970]`, đơn vị 0.1 mm). Các nhóm khác không biết kích thước thật nên để `null`.
- `corners` là 4 góc theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái, đánh số theo vị trí trong ảnh (không theo chiều đọc của chữ). Toạ độ tính theo ảnh gốc, gốc ở góc trên trái, `x` sang phải, `y` xuống dưới.
- Nếu góc nằm ngoài khung (ảnh chụp bị khuất góc) vẫn gán nhãn thủ công góc đó theo dự đoán cá nhân. Có 25 trên 160 nhãn như vậy.
- Với trang sách, nhãn chỉ tính trang trên cùng, không tính xấp trang phía gáy.

Cả 160 nhãn đều gán tay (`"source": "manual"`) và có chất lượng `ok`.

## Chia tập

Chia theo tài liệu, seed 67, trong `data/split.json`:

- **dev:** 28 tờ, 112 ảnh.
- **test:** 12 tờ, 48 ảnh, mỗi nhóm 3 tờ.

Không chỉnh tham số theo điểm test. Tập test đã chạy hai lần, xem `docs/detect.md`, mục "Kết quả trên tập test".

## Kết quả trên tập dev

Bộ dò `src/detect.py` đạt 93.8% (IoU >= 0.90), IoU trung bình 0.969, trung vị 0.979.

| mức | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| đạt | 92.9% | 96.4% | 96.4% | 89.3% |

Theo nhóm tài liệu:

| nhóm | đạt |
|---|---|
| receipts | 100.0% |
| handwritten | 96.4% |
| printed_a4 | 96.4% |
| textbook_pages | 82.1% |

Mức khó mô tả điều kiện chụp, không phải một đại lượng đo được: S3 của tờ D31 chiếm 66% khung hình
trong khi S4 của nó chỉ chiếm 15%. Kết quả theo diện tích và độ nghiêng đo từ nhãn, cùng khoảng tin
cậy theo tờ, ở `docs/detect.md`. Mỗi góc do một người gán nên chưa biết độ bất định của nhãn.

Tham số của bộ dò được chọn trên tập dev. So sánh với các cách khác trong `docs/detect.md`.

```bash
python scripts/compare_detectors.py --data selfcap --split dev
```

## Nhãn thêm của nhóm (`labels/`)

Hai file nhãn nằm trong repo, chỉ cho tập dev của bộ tự chụp:

- `labels/orientation_selfcap.json`: chiều đọc của 112 ảnh dev, là góc (0, 90, 180, 270) cần
  xoay ảnh đã nắn từ góc nhãn theo chiều kim đồng hồ để chữ đứng thẳng. Có 87 ảnh 0 độ, 17 ảnh
  90 độ, 8 ảnh 270 độ. Gán bằng mắt trên ảnh nắn, soát lại ở độ phân giải đầy đủ. Dùng cho
  `scripts/orient_eval.py` và `scripts/ocr_eval.py`. `scripts/annotate.py` có phím `o` để gán
  chiều đọc cùng lúc với 4 góc (trường `orientation` trong file nhãn).
- `labels/ocr_reference.json`: văn bản chuẩn để đo OCR, gõ và soát tay cho 9 tờ dev (6 tờ A4
  in tiếng Việt, 3 hoá đơn tiếng Anh), xem `docs/enhance.md`.

## SmartDoc 2015 - Challenge 1

J.-C. Burie et al., *ICDAR 2015 Competition on Smartphone Document Capture and OCR (SmartDoc)*,
ICDAR 2015. Giấy phép CC BY 4.0. Nguồn: https://github.com/jchazalon/smartdoc15-ch1-dataset (bản v2.0.0).

```bash
python scripts/download_smartdoc.py          # tải 2 archive (khoảng 1.4 GB), kiểm tra sha256, dựng data/smartdoc/
```

Script chỉ xoá và dựng lại `data/smartdoc/` khi thư mục đó do chính nó tạo; gặp file lạ thì dừng và liệt
kê, thêm `--force` mới xoá.

- **Nội dung:** 30 tờ A4 in thuộc 6 loại (datasheet, letter, magazine, paper, patent, tax),
  mỗi loại 5 tờ. Mỗi tờ được quay một đoạn video ngắn bằng máy tính bảng cầm tay, khung hình
  1920 x 1080, trên 5 nền. Nhãn 4 góc có sẵn cho từng khung hình.
- **Nền** (trường `group`): `background01` đến `background03` là nền trơn khác màu giấy;
  `background04` là giấy trắng trên nền trắng; `background05` là bàn làm việc bừa bộn (chuột,
  dây cáp, bút, cốc, tạp chí), tờ giấy hay bị vật đè lên.
- **Lấy mẫu:** khung hình liền nhau gần như giống hệt, nên chỉ lấy 1 trong 10 khung: 2555 ảnh.
- **Nhãn:** cùng định dạng với bộ tự chụp, thêm `model_size` = A4 và `orientation` = 0. Khác
  bộ tự chụp, góc của SmartDoc đánh số theo tờ giấy (góc trên-trái của nội dung) chứ không theo
  vị trí trong ảnh, nên ảnh nắn từ nhãn luôn đứng thẳng.
- **Ảnh gốc của tài liệu** (`data/smartdoc/models/<loại>/<tờ>.png`): bản in gốc, dùng làm ảnh
  tham chiếu khi đo chất lượng nắn (`scripts/warp_quality.py`) và khi huấn luyện bộ xoay chiều
  đọc (`scripts/train_orient.py`).
- **Chia tập** (`data/smartdoc/split.json`): theo tài liệu, mỗi loại giữ 1 tờ làm test (chọn
  ngẫu nhiên, seed 67): dev 24 tờ, 2042 ảnh; test 6 tờ, 513 ảnh. Danh sách tờ test cố định
  trong `scripts/download_smartdoc.py`.
- **Thước đo thêm:** ngoài IoU trong ảnh, `scripts/compare_detectors.py` tính chỉ số Jaccard
  (JI) theo cách chấm của cuộc thi: nắn cả tứ giác dự đoán và nhãn về khung tờ A4 bằng phép
  chiếu tính từ nhãn, rồi lấy IoU trong khung đó.
