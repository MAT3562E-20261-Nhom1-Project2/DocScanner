# Làm sạch ảnh tài liệu

Code: `src/enhance.py`, công cụ so sánh: `scripts/enhance_all.py`.
Ảnh được nắn từ góc nhãn bằng `src.warp.warp`, để tách lỗi làm sạch khỏi lỗi dò góc.
Chỉ dùng ảnh dev, không đọc ảnh hoặc nhãn của tập test.

## Giao ước và cách dùng

```python
from src.warp import warp
from src.enhance import enhance

flat = warp(bgr, corners)
clean = enhance(flat)                       # normalize, giữ màu/kích thước
binary = enhance(flat, method="adaptive")  # uint8 (H, W), chỉ 0 và 255
```

Đầu vào là `np.ndarray` `uint8`, BGR `(H, W, 3)` hoặc xám `(H, W)`, không rỗng.
Hàm trả về mảng mới, không sửa ảnh đầu vào. `normalize` giữ nguyên shape;
`adaptive` trả về một kênh. Kiểu ảnh hoặc tên phương pháp không hợp lệ gây `ValueError`.
Chỉ dùng các thư viện trong `requirements.txt`. `src/scan.py` ghép ba bước
detect → warp → enhance, giao diện web gọi hàm đó.

## Hai cách làm sạch

1. **`normalize` (mặc định)**: thu nhỏ bản dùng để ước lượng nền về cạnh dài tối đa
   1000px; phép đóng lấp các nét tối nhỏ, lọc Gauss làm mượt nền. Chia từng kênh ảnh
   gốc cho nền tương ứng để giảm bóng/ám màu, rồi tăng tương phản 1.4 lần quanh điểm
   trắng. Kích thước ảnh kết quả vẫn là kích thước đầu vào. Mẫu số có sàn bằng 55%
   phân vị 90 của nền từng kênh để hạn chế làm trắng mất các mảng hình in lớn; sàn tối
   thiểu 1 tránh chia cho 0. Không ngưỡng hoá nên giữ được sắc độ chữ mờ và mực màu.
2. **`adaptive` (đối chứng)**: đổi ảnh nắn gốc sang xám rồi ngưỡng Gaussian cục bộ
   (`cv2.adaptiveThreshold`, C=7). Cửa sổ lẻ theo cạnh ngắn ảnh, trong khoảng 31–91px.
   Hai cách dùng chung ảnh đầu vào đã nắn; đối chứng không đi qua `normalize`.

Các tham số dùng chung cho cả bốn nhóm, không tự suy đoán loại giấy từ tên tệp.

## Quan sát trên 16 ảnh mẫu

Mỗi nhóm lấy bốn tài liệu dev khác nhau, lần lượt ở S1–S4 (`scripts/enhance_all.py` chọn):

- viết tay: D01_S1, D03_S2, D04_S3, D05_S4;
- A4 in: D31_S1, D32_S2, D33_S3, D34_S4;
- hoá đơn: D11_S1, D12_S2, D13_S3, D14_S4;
- trang sách: D21_S1, D22_S2, D23_S3, D26_S4.

Đây là đánh giá bằng mắt, so ảnh đã nắn với kết quả của hai cách. Đánh giá định lượng bằng OCR
ở mục "Đo bằng OCR" bên dưới.

| Loại giấy | Lựa chọn | Quan sát và ví dụ |
|---|---|---|
| `handwritten` | `normalize` để giữ mực và nét mảnh | D05_S4 giảm bóng điện thoại rõ, vẫn giữ mực xanh. `adaptive` tạo bản đọc đen trắng rõ hơn ở một số ảnh nhưng mất sắc độ, đứt nét mờ và kéo nhiễu/in hằn mặt sau lên. Dòng kẻ cũng có thể bị ngưỡng như nét chữ. |
| `printed_a4` | `adaptive` khi chỉ cần văn bản đen trắng; `normalize` khi cần sắc độ | Nền A4 sạch ở D31_S1, D32_S2. D33_S3 và D34_S4 có chữ nhòe, ngưỡng làm chữ dày/dính; dùng `normalize` để giữ chuyển sắc thay vì kỳ vọng phục hồi độ nét. |
| `receipts` | Ưu tiên `normalize`, xem bản đen trắng trước khi dùng | D11_S1 sáng nền và rõ chữ hơn; D12_S2 vẫn giữ các nét nhạt. `adaptive` làm mất một số nét nhạt ở D12_S2. D13_S3 vốn nhòe nên cả hai cách không khôi phục được chi tiết đã mất. D14_S4 có bóng đổ chéo: `normalize` làm nền đều, `adaptive` còn một vệt đen dọc mép bóng. |
| `textbook_pages` | `normalize` với trang có hình | D21_S1/D22_S2 còn sắc độ hình người, đàn, cây; `adaptive` làm hình thành viền và mảng đen trắng. Trang chỉ có chữ/bảng như D23_S3 có thể dùng `adaptive`. |

Thời gian trên đủ 112 ảnh dev, trung vị: `normalize` 81 ms, `adaptive` 8 ms (Google Colab, 2 luồng CPU). Ảnh đã nắn có
trung vị 0.63 MP (nhỏ nhất 0.09 MP, lớn nhất 1.29 MP), ảnh lớn hơn thì chậm hơn. Thời gian
không gồm đọc/ghi ảnh hoặc nắn phẳng, và thay đổi theo tải máy.

Kết luận: `normalize` là mặc định an toàn. `adaptive` chỉ hợp với trang chữ thuần, đủ nét, khi cần bản đen trắng.

## Các cách làm sạch khác

Ngoài hai cách trên, `enhance` có thêm các cách để so sánh:

| cách | ảnh ra | mô tả |
|---|---|---|
| `gray` | xám | chỉ đổi sang ảnh xám |
| `normalize_gray` | xám | `normalize` trên ảnh xám |
| `clahe` | màu | cân bằng histogram thích nghi có giới hạn (CLAHE, clip 2, lưới 8 x 8) trên kênh L của Lab, giữ a, b |
| `otsu` | đen trắng | ngưỡng Otsu toàn cục |
| `sauvola` | đen trắng | ngưỡng cục bộ Sauvola: T = m (1 + k (s / R − 1)), k = 0.2, R = 128; trung bình m và độ lệch chuẩn s trên cửa sổ tính bằng ảnh tích phân |
| `clahe_otsu` | đen trắng | CLAHE rồi Otsu |
| `normalize_otsu`, `normalize_sauvola` | đen trắng | chuẩn hoá nền trên ảnh xám rồi ngưỡng |
| `auto` | màu hoặc xám | `normalize` nếu trang có mực màu (colorfulness) hoặc mảng tối lớn (hình in), không thì `normalize_gray` |

`clean=True` xoá đốm đen nhỏ trên ảnh đen trắng: bỏ các thành phần liên thông có diện tích
dưới một ngưỡng tỉ lệ với kích thước ảnh.

## Đo bằng OCR

`scripts/ocr_eval.py` đưa ảnh vào Tesseract 5.3 (bộ nhận dạng mặc định, dữ liệu `vie` và `eng`) rồi so với văn bản chuẩn,
tính tỉ lệ lỗi ký tự CER và lỗi từ WER (khoảng cách Levenshtein chia độ dài văn bản chuẩn).
Văn bản chuẩn ở `labels/ocr_reference.json`, gõ và soát tay cho 9 tờ dev: 6 tờ A4 in tiếng
Việt (D31, D32, D33, D34, D36, D40) và 3 hoá đơn tiếng Anh (D11, D15, D16), mỗi tờ 4 mức S1-S4,
tổng 36 ảnh. Không dùng trang sách vì phông chữ của sách thiếu nhi (chữ "a" một tầng) làm
Tesseract đọc sai ngay cả trên ảnh sạch, và không dùng viết tay. Trước khi so, cả hai văn bản
được chuẩn hoá Unicode NFC, bỏ các dãy gạch hoặc chấm kẻ dòng, gộp khoảng trắng.

Mọi ảnh được phóng 2 lần (nội suy bậc ba) trước khi đưa vào Tesseract vì chữ trong ảnh 1280 px
chỉ cao khoảng 8-10 px. Ảnh chụp gốc dùng `--psm 1` (Tesseract tự nhận hướng trang và bố cục),
ảnh đã quét dùng `--psm 3`.

Góc nhãn (chỉ đo bước làm sạch; xoay chiều đọc theo nhãn), 36 ảnh, CER và WER trung bình,
các cột S1-S4 và nhóm là CER:

```bash
python scripts/ocr_eval.py                     # góc nhãn
python scripts/ocr_eval.py --corners detect    # góc bộ dò, tự xoay chiều đọc: cả pipeline
```

| cách | CER | WER | S1 | S2 | S3 | S4 | A4 in | hoá đơn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ảnh chụp gốc, chưa nắn | 55.9% | 62.5% | 10.8% | 76.1% | 49.4% | 87.4% | 49.9% | 68.0% |
| đã nắn, chưa làm sạch | 31.0% | 44.1% | 9.1% | 9.8% | 48.1% | 56.8% | 25.8% | 41.3% |
| `gray` | 28.9% | 42.6% | 4.5% | 9.0% | 46.3% | 55.7% | 23.6% | 39.3% |
| `normalize` | 12.4% | 27.8% | 6.0% | 7.8% | 14.9% | 20.9% | 9.9% | 17.5% |
| **`normalize_gray`** | 11.3% | 26.1% | 3.0% | 7.7% | 14.6% | 19.7% | 10.0% | 13.8% |
| `clahe` | 33.2% | 47.4% | 8.5% | 10.8% | 55.4% | 58.2% | 31.2% | 37.2% |
| `otsu` | 37.3% | 56.7% | 11.9% | 12.4% | 56.0% | 68.9% | 33.3% | 45.4% |
| `adaptive` | 24.2% | 49.0% | 9.3% | 18.5% | 28.9% | 40.3% | 22.2% | 28.3% |
| `sauvola` | 24.5% | 43.9% | 8.6% | 12.9% | 26.0% | 50.6% | 24.0% | 25.5% |
| `clahe_otsu` | 37.1% | 55.5% | 11.4% | 14.1% | 61.3% | 61.7% | 36.8% | 37.9% |
| `normalize_otsu` | 18.2% | 40.3% | 6.7% | 13.9% | 19.3% | 33.1% | 17.3% | 20.2% |
| `normalize_sauvola` | 20.6% | 42.9% | 7.8% | 12.2% | 23.5% | 38.8% | 19.4% | 23.0% |
| `adaptive+clean` | 21.0% | 44.7% | 7.5% | 14.4% | 27.0% | 35.1% | 19.1% | 24.8% |
| `sauvola+clean` | 25.0% | 46.2% | 8.7% | 14.7% | 26.1% | 50.6% | 24.5% | 26.1% |
| `normalize_otsu+clean` | 18.9% | 42.6% | 7.8% | 14.4% | 20.6% | 32.6% | 17.7% | 21.3% |
| **`auto`** | 11.3% | 26.1% | 3.0% | 7.7% | 14.6% | 19.7% | 10.0% | 13.8% |

- Chỉ nắn thôi đã giảm CER từ 55.9% xuống 31.0%: Tesseract đọc ảnh chụp gốc rất kém khi giấy
  nghiêng (S2: 76.1%) hoặc nhỏ trong khung (S3).
- Chuẩn hoá nền giảm tiếp CER xuống 11-12%, rõ nhất ở ảnh có bóng và thiếu sáng (S4: 56.8% xuống
  19.7%). Ảnh xám đã chuẩn hoá nền (`normalize_gray`) tốt nhất.
- Mọi cách nhị phân hoá đều kém hơn ảnh xám đã chuẩn hoá nền. Nhị phân hoá thẳng trên ảnh chưa
  khử bóng (Otsu, CLAHE + Otsu) còn kém hơn cả ảnh chưa làm sạch, vì bóng đổ bị ngưỡng thành
  mảng đen. Chuẩn hoá nền trước khi ngưỡng (`normalize_otsu`, `normalize_sauvola`) đỡ hơn nhiều.
  Sauvola tốt hơn Otsu toàn cục ở ảnh chưa khử bóng (24.5% so với 37.3%).
- CLAHE làm OCR kém đi (33.2%) vì khuếch đại cả nhiễu và vân giấy.
- Xoá đốm (`clean=True`) giúp `adaptive` (24.2% xuống 21.0%) nhưng không có ích với Sauvola và `normalize_otsu`.

Cả pipeline (góc bộ dò, tinh chỉnh không bật, tự xoay chiều đọc bằng `src/orient.py`):

| cách | CER | WER | S1 | S2 | S3 | S4 | A4 in | hoá đơn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ảnh chụp gốc, chưa nắn | 55.9% | 62.5% | 10.8% | 76.1% | 49.4% | 87.4% | 49.9% | 68.0% |
| đã nắn, chưa làm sạch | 36.9% | 50.6% | 14.3% | 18.9% | 56.6% | 57.7% | 25.6% | 59.6% |
| `normalize` | 20.8% | 35.9% | 14.4% | 15.2% | 23.8% | 29.7% | 9.1% | 44.2% |
| `normalize_gray` | 20.5% | 36.0% | 13.7% | 15.5% | 23.2% | 29.7% | 9.2% | 43.1% |
| `adaptive` | 32.3% | 58.1% | 18.7% | 28.7% | 33.0% | 48.9% | 21.3% | 54.3% |
| `sauvola` | 32.8% | 51.4% | 18.2% | 22.9% | 34.9% | 55.3% | 24.5% | 49.4% |
| `normalize_otsu` | 26.1% | 47.8% | 15.6% | 18.3% | 29.6% | 41.0% | 16.0% | 46.4% |
| `auto` | 20.5% | 36.1% | 13.8% | 15.5% | 23.2% | 29.7% | 9.3% | 43.1% |

- Với A4 in, cả pipeline đạt CER 9.3%, ngang góc nhãn (10.0%).
- Hoá đơn kém đi nhiều (13.8% lên 43.1%) gần như chỉ vì một tờ: hoá đơn D15 in toàn chữ hoa và
  chữ số, không có nét lên/xuống để phân biệt xuôi ngược, lại có các dòng gạch dưới (`$____`)
  nằm dưới chữ, nên cả hai cách xoay đều đoán ngược 180 độ ở cả 4 ảnh và Tesseract đọc hỏng gần
  hết trang (CER 95-98%). Bộ dò vẫn đúng ở cả 4 ảnh (IoU >= 0.97).

## Đo trên ảnh tổng hợp có đáp án

OCR chỉ cho biết chữ có đọc được không. `scripts/enhance_quality.py` đo trực tiếp: lấy 24 ảnh gốc của
SmartDoc dev, nhân với trường sáng có bóng đổ mép mềm (chỗ tối nhất còn 75%, 55% hoặc 38% độ sáng),
nhân màu đèn (trắng hoặc vàng), làm mờ nhẹ, thêm nhiễu Gauss σ = 4, rồi làm sạch và so với ảnh gốc.

```bash
python scripts/enhance_quality.py
```

- *nền*: độ lệch chuẩn mức xám của vùng nền (càng nhỏ càng đều);
- *tương phản* giữa nét và nền; *giữ nét* và *nét đúng*: recall và precision của điểm mực sau khi
  ngưỡng Otsu; *F* là trung bình điều hoà của hai số đó, ba cột cuối tách theo mức bóng.

| cách | nền | tương phản | giữ nét | nét đúng | F | F bóng nhẹ | F bóng vừa | F bóng nặng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| không làm sạch | 42.4 | 0.46 | 99.4% | 45.3% | 55.7% | 82.4% | 43.6% | 41.2% |
| `normalize` | 21.6 | 0.79 | 98.5% | 81.7% | 84.8% | 99.1% | 99.1% | 56.3% |
| chia chung một nền (độ sáng) | 20.6 | 0.78 | 98.4% | 82.3% | 85.2% | 99.0% | 99.0% | 57.6% |
| `normalize_gray` | 21.7 | 0.80 | 98.4% | 81.8% | 84.7% | 99.0% | 99.0% | 56.2% |
| `clahe` | 37.8 | 0.50 | 99.6% | 51.7% | 62.0% | 89.8% | 52.6% | 43.6% |
| `otsu` | 91.7 | 0.63 | 99.4% | 45.3% | 55.7% | 82.4% | 43.6% | 41.2% |
| `adaptive` | 17.4 | 0.95 | 95.1% | 94.3% | 94.4% | 94.6% | 94.3% | 94.5% |
| `sauvola` | 0.0 | 0.96 | 96.0% | 99.1% | 97.3% | 97.3% | 97.3% | 97.3% |
| `clahe_otsu` | 83.2 | 0.71 | 99.5% | 53.4% | 63.2% | 91.8% | 54.3% | 43.7% |
| `normalize_otsu` | 29.5 | 0.88 | 98.4% | 81.8% | 84.7% | 99.0% | 99.0% | 56.2% |
| `normalize_sauvola` | 1.3 | 0.97 | 97.4% | 98.2% | 97.7% | 97.7% | 97.9% | 97.5% |

- Chuẩn hoá nền đạt F 99% khi bóng nhẹ và vừa, nhưng còn 56% khi bóng nặng: chỗ tối nhất nằm dưới
  sàn 55% của mẫu số nên bóng không được khử hết và bị ngưỡng thành mực.
- Các cách ngưỡng cục bộ (Sauvola, adaptive) ít phụ thuộc mức bóng (F 94-98%), nhưng OCR trên ảnh
  thật lại kém hơn vì ảnh thật có nét mờ mà nhị phân hoá làm đứt.

Độ giữ màu, Delta E CIE76 trung bình ở các điểm có màu của 4 ảnh gốc có màu (càng nhỏ càng giống):

| cách | đèn trắng | đèn vàng |
|---|---:|---:|
| không làm sạch | 16.4 | 18.7 |
| `normalize` | 28.2 | 28.4 |
| chia chung một nền (độ sáng) | 30.8 | 36.1 |
| `clahe` | 15.5 | 16.6 |

`normalize` làm lệch màu hình in nhiều hơn cả khi không làm sạch (28.2 so với 16.4), vì mảng màu lớn
bị coi là nền và bị chia cho chính nó, và vì bước tăng tương phản. Chia riêng từng kênh khử được ám
vàng (28.4 so với 36.1 khi chia chung một nền). Trang cần giữ đúng màu hình in thì nên dùng ảnh đã nắn.

## Chế độ `auto`

Ảnh nhị phân hoá trước (Otsu, adaptive, Sauvola) đều cho CER cao hơn ảnh xám đã chuẩn hoá nền:
Tesseract tự nhị phân hoá, và làm trước thì mất thông tin ở nét mờ. Vì vậy `auto` chọn giữa
giữ màu (`normalize`) và ảnh xám (`normalize_gray`), không chọn đen trắng. `adaptive` vẫn là
lựa chọn khi cần ảnh đen trắng nhẹ để in hoặc lưu.

## Tái lập

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/enhance_all.py             # 16 ảnh mẫu, đủ 4 nhóm x S1–S4
python scripts/enhance_all.py --all-dev --csv outputs/enhance_times.csv   # đủ 112 ảnh dev
```

Chạy từ thư mục repository. Script đọc danh sách `dev` trước, chỉ mở ảnh và nhãn theo danh sách đó. Không cần chạy `warp_all.py` trước. Kết quả:

- `outputs/enhanced/{normalize,adaptive}/<nhóm>/<ảnh>.png`: ảnh sạch đầy đủ kích thước.
- Thời gian trung vị của từng cách, in theo nhóm, mức khó và trên cả tập.
- File `--csv` (nếu có): thời gian từng cách trên từng ảnh, kèm nhóm, mức khó và kích thước ảnh.

`outputs/` nằm trong `.gitignore`, không commit.

Kiểm thử chạy trên ảnh tổng hợp nên không cần dữ liệu. Các kiểm thử kiểm tra:

- giảm được nền vàng và bóng;
- giữ được nét mờ, mực xanh, hình in tối;
- chạy đúng với ảnh rất nhỏ, ảnh đen, đầu vào chỉ đọc, đầu vào không liên tục;
- chỉ chọn mẫu từ dev và phủ đủ nhóm x mức khó.

## Giới hạn

- Chỉ giảm **bóng** và ám màu. Không xoá vật đè lên giấy (tay, bút), không phục dựng chữ bị che.
- Chữ nhoè, cháy sáng hay quá mờ không tự có lại thông tin. Ở độ phân giải thấp, `adaptive` còn làm mất nét.
- Nếp gấp, vân giấy và chữ hằn mặt sau có thể bị tăng tương phản cùng với chữ thật.
- Chia nền làm đổi sắc độ hình in (số đo ở mục "Đo trên ảnh tổng hợp có đáp án"). Sàn mẫu số chỉ hạn chế được, và cũng làm bóng rất đậm không được khử hết.
- Không sửa độ cong giấy. Xoay chiều đọc là bước riêng (`src/orient.py`, xem `docs/warp.md`).
- Văn bản chuẩn cho OCR chỉ có ở tập dev; tập test chưa có nên chưa đo CER trên test.
