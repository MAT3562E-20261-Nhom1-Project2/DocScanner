# Bộ dữ liệu

Ảnh tài liệu do nhóm tự chụp bằng điện thoại, nhãn 4 góc gán tay.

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

Tập test chỉ chạy một lần ở lần đo cuối, không chỉnh tham số theo điểm test.

## Kết quả trên tập dev

Bộ dò `src/detect.py` đạt 92.9% (IoU >= 0.90), IoU trung bình 0.966, trung vị 0.981.

| mức | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| đạt | 92.9% | 96.4% | 96.4% | 85.7% |

Theo nhóm tài liệu:

| nhóm | đạt |
|---|---|
| receipts | 100.0% |
| handwritten | 96.4% |
| printed_a4 | 92.9% |
| textbook_pages | 82.1% |

Tham số của bộ dò được chọn trên tập dev.

```bash
python scripts/run_all.py --detector src.detect:detect --out outputs/preds/detect
python scripts/eval.py outputs/preds/detect --split dev
```
