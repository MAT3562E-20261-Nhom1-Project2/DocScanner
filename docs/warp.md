# Nắn phẳng tờ giấy: cách tính kích thước ảnh ra

Code: `src/warp.py`. Chạy cả tập dev: `python scripts/warp_all.py`. Test: `python -m pytest tests/test_warp.py`.

## Vấn đề

Có 4 góc thì nắn bằng `cv2.getPerspectiveTransform` là xong, phần khó là chọn chiều rộng
và chiều cao của ảnh ra. Cách dễ nhất là lấy trung bình hai cạnh đối diện (gọi là `naive`).
Nhưng khi chụp nghiêng, cạnh xa máy ngắn lại, nên chiều bị ngả ra sau bị đo hụt và chữ bị
bè ra hoặc kéo dài. Trên tập dev, giấy A4 chụp nghiêng (S2) bị cách naive làm sai tỉ lệ trung
bình 13.7%, tức ra khoảng 1.6 thay vì 1.414.

## Cách chọn: tỉ lệ thật theo Zhang & He (2007)

Z. Zhang, L. He, *Whiteboard scanning and image enhancement*, Digital Signal Processing 17(2), 2007.

Ý tưởng: 4 góc ảnh là hình chiếu của một hình chữ nhật thật qua camera lỗ kim. Giả sử điểm
chính nằm ở tâm ảnh và pixel vuông, đặt 4 góc là m1 (trên-trái), m2 (trên-phải), m3
(dưới-trái), m4 (dưới-phải) ở toạ độ thuần nhất:

```
k2 = ((m1 × m4) · m3) / ((m2 × m4) · m3)
k3 = ((m1 × m4) · m2) / ((m3 × m4) · m2)
n2 = k2·m2 − m1          (tỉ lệ với chiều rộng thật · trục ngang tờ giấy)
n3 = k3·m3 − m1          (tỉ lệ với chiều cao thật · trục dọc tờ giấy)

A = [[f,0,0],[0,f,0],[0,0,1]]       (toạ độ đã dời về tâm ảnh)
rộng / cao = ‖A⁻¹ n2‖ / ‖A⁻¹ n3‖
```

Vì hai trục của tờ giấy vuông góc nhau, bài báo còn suy ra được tiêu cự:
`f² = −(n2x·n3x + n2y·n3y) / (n2z·n3z)`.

Kích thước ảnh ra: lấy cạnh dài nhất theo mỗi chiều của tứ giác, rồi kéo dài chiều còn hụt
cho đúng tỉ lệ. Như vậy không chiều nào bị thu nhỏ, phía gần máy giữ đủ chi tiết. Ảnh ra bị
chặn ở 1.5 lần cạnh dài ảnh gốc.

### Tiêu cự f

Ảnh trong bộ dữ liệu không có EXIF nên không biết f thật. Code dùng `PRIOR_F = 0.75` lần cạnh
dài ảnh. Đây là tiêu cự của camera chính điện thoại: tương đương 26 mm, cảm biến 4:3 có cạnh
dài tương đương 34.6 mm, 26 / 34.6 = 0.75. Code cũng có chế độ ước lượng f từ 4 góc như bài
báo: `aspect_ratio(..., focal="auto")`. Nếu f ước lượng nằm ngoài khoảng 0.60–1.10 thì
chế độ này quay về `PRIOR_F`.

Mặc định dùng f cố định thay vì f ước lượng, vì ước lượng f từ 4 góc không ổn định. Đo trên góc
nhãn của 112 ảnh dev:

- Khi tờ giấy chỉ ngả ra sau, hai cạnh ngang song song và phương trình không còn chứa f.
  Khi chụp gần thẳng thì gần như vậy, nên sai vài pixel ở góc cũng đẩy f đi rất xa.
  26/112 ảnh không giải được f. Ở S1, f ước lượng có trung vị 2.38 lần cạnh dài, phi thực tế.
- Ở các ảnh nghiêng mạnh (S2), f giải được ở cả 28 ảnh và gần 0.75 hơn: trung vị 0.80, khoảng tứ phân vị 0.77–1.35.

Sai số tỉ lệ A4 theo f, tính bằng `aspect_ratio(corners, shape, focal=f)` trên góc nhãn của 28 ảnh dev nhóm printed_a4:

| f | 0.60 | 0.70 | **0.75** (đang dùng) | 0.80 | 0.90 | 1.00 | auto |
|---|---|---|---|---|---|---|---|
| sai số trung bình | 1.79% | 0.95% | **0.70%** | 0.89% | 1.76% | 2.75% | 1.07% |

Khi chụp gần thẳng thì f gần như không ảnh hưởng tỉ lệ. Giá trị f chỉ quan trọng ở ảnh nghiêng,
và với ảnh tự chụp, f từ 0.70 đến 0.80 đều cho sai số trung bình dưới 1%. Các bảng ở mục dưới do `scripts/warp_all.py`
đo, lấy tỉ lệ từ kích thước ảnh ra (đã làm tròn pixel), nên có thể chênh bảng này khoảng 0.01 điểm
phần trăm.

### Khi camera khác tiêu cự mặc định

```bash
python scripts/focal_eval.py
```

Dựng 4 góc của một tờ A4 chụp bằng camera có tiêu cự thật 0.75, rồi tính tỉ lệ với f sai:

| độ nghiêng | f = 0.60 | 0.70 | **0.75** | 0.80 | 0.85 | 0.90 | 1.00 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0° | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 15° | 1.21% | 0.43% | 0.00% | 0.46% | 0.95% | 1.46% | 2.57% |
| 30° | 4.61% | 1.62% | 0.00% | 1.71% | 3.49% | 5.36% | 9.29% |
| 45° | 9.45% | 3.28% | 0.00% | 3.39% | 6.87% | 10.45% | 17.85% |
| 60° | 14.56% | 4.96% | 0.00% | 5.04% | 10.15% | 15.33% | 25.83% |

Trên ảnh thật, tiêu cự tốt nhất của hai bộ dữ liệu khác nhau: khoảng 0.75 với ảnh tự chụp, 0.85 với
khung hình video SmartDoc. Dùng 0.75 cho SmartDoc thì sai số tỉ lệ là 2.39%, dùng 0.85 còn 0.77%:

| ảnh (góc nhãn) | f = 0.60 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 1.00 | riêng từng ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tự chụp, 28 ảnh A4 | 1.79% | 0.95% | 0.70% | 0.89% | 1.29% | 1.76% | 2.75% | 1.07% |
| SmartDoc, 2042 ảnh A4 | 5.54% | 3.48% | 2.39% | 1.33% | 0.77% | 1.49% | 3.94% | 2.02% |

### Tiêu cự chung gộp từ nhiều ảnh cùng máy

Ước lượng f từ một ảnh không ổn định, nhưng các ảnh chụp cùng một máy có chung f. `pooled_focal`
tính f của từng ảnh theo công thức trên, rồi lấy trung vị có trọng số `sqrt(|n2z·n3z|)`: ảnh chụp
gần thẳng có n2z, n3z gần 0 nên gần như không đóng góp. Đánh giá: lấy ngẫu nhiên n ảnh để ước lượng
f, đo sai số tỉ lệ A4 trên các tờ khác, lặp 200 lần.

| bộ dữ liệu | góc | số ảnh gộp | f trung vị | f 5-95% | sai số tỉ lệ | sai số, mức 95% | f = 0.75 |
|---|---|---:|---:|---:|---:|---:|---:|
| tự chụp | nhãn | 5 | 0.80 | 0.64-1.10 | 1.43% | 3.84% | 0.70% |
| tự chụp | nhãn | 10 | 0.79 | 0.65-1.10 | 1.20% | 3.69% | 0.70% |
| tự chụp | nhãn | 20 | 0.80 | 0.76-0.82 | 0.87% | 1.14% | 0.70% |
| tự chụp | nhãn | 50 | 0.79 | 0.77-0.80 | 0.86% | 1.14% | 0.70% |
| tự chụp | bộ dò | 5 | 0.77 | 0.60-1.10 | 0.81% | 1.29% | 0.76% |
| tự chụp | bộ dò | 10 | 0.76 | 0.60-0.96 | 0.71% | 1.15% | 0.76% |
| tự chụp | bộ dò | 20 | 0.77 | 0.69-0.82 | 0.62% | 0.92% | 0.76% |
| tự chụp | bộ dò | 50 | 0.76 | 0.73-0.79 | 0.68% | 1.67% | 0.76% |
| SmartDoc | nhãn | 5 | 0.84 | 0.78-0.91 | 1.13% | 2.10% | 2.39% |
| SmartDoc | nhãn | 10 | 0.85 | 0.80-0.89 | 0.95% | 1.51% | 2.39% |
| SmartDoc | nhãn | 20 | 0.85 | 0.82-0.87 | 0.85% | 1.08% | 2.39% |
| SmartDoc | nhãn | 50 | 0.85 | 0.83-0.86 | 0.79% | 1.02% | 2.39% |
| SmartDoc | bộ dò | 5 | 0.84 | 0.65-0.91 | 1.56% | 4.89% | 2.46% |
| SmartDoc | bộ dò | 10 | 0.85 | 0.75-0.90 | 1.22% | 2.48% | 2.46% |
| SmartDoc | bộ dò | 20 | 0.85 | 0.80-0.87 | 0.94% | 1.52% | 2.46% |
| SmartDoc | bộ dò | 50 | 0.85 | 0.82-0.86 | 0.83% | 1.30% | 2.46% |

- SmartDoc: gộp 20 ảnh giảm sai số từ 2.46% xuống 0.94% (góc bộ dò).
- Ảnh tự chụp: giá trị mặc định đã gần đúng nên gộp không cải thiện rõ; với 5-10 ảnh, kết quả còn
  dao động và có thể kém hơn mặc định.
- Vì vậy mặc định vẫn là 0.75. `scan_folder.py --shared-focal` gộp f từ cả thư mục khi có ít nhất 20
  ảnh dùng được; `scan(..., focal=f)` và `warp(..., focal=f)` nhận giá trị f cho trước.

## Kết quả trên tập dev (112 ảnh)

Không có nhãn tỉ lệ thật cho mọi tờ, nên đo bằng hai cách:

1. **Sai số tỉ lệ A4**: nhóm printed_a4 có tỉ lệ thật √2 = 1.414 (nhãn ghi `model_size`), đo sai số trực tiếp.
2. **CV trong tài liệu**: 4 ảnh của cùng một tờ giấy phải ra cùng một tỉ lệ. CV là hệ số biến thiên của tỉ lệ đó, đo cho mọi nhóm.

Góc lấy từ nhãn, để đo riêng phần nắn:

| cách tính | sai số A4 tb | trung vị | S1 | S2 | S3 | S4 | CV trong tài liệu |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive (trung bình cạnh) | 4.31% | 1.15% | 0.4% | 13.7% | 1.7% | 1.4% | 5.17% |
| **Zhang, f = 0.75** | **0.69%** | **0.71%** | 0.5% | 0.7% | 1.0% | 0.6% | **2.11%** |

CV trong tài liệu theo nhóm, góc nhãn:

| cách tính | handwritten | printed_a4 | receipts | textbook_pages | chung |
|---|---:|---:|---:|---:|---:|
| naive | 3.43% | 5.76% | 6.35% | 5.15% | 5.17% |
| **Zhang, f = 0.75** | **0.78%** | **0.64%** | 5.85% | **1.16%** | **2.11%** |

Góc lấy từ bộ dò, tức pipeline thật:

| cách tính | sai số A4 tb | trung vị | S1 | S2 | S3 | S4 | CV trong tài liệu |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive | 4.59% | 1.10% | 2.0% | 13.7% | 1.1% | 1.6% | 5.61% |
| Zhang, f = 0.75 | 1.01% | 0.53% | 2.0% | 1.0% | 0.6% | 0.4% | 3.16% |

Với góc bộ dò, trung vị là 0.53%. Trung bình bị kéo lên bởi vài tứ giác sai, như D32_S1 (xem
`docs/detect.md`), vì nắn đúng một tứ giác sai thì tỉ lệ vẫn sai.

Chạy lại:

```bash
python scripts/warp_all.py                                     # góc nhãn
python scripts/warp_all.py --corners outputs/compare/selfcap_dev/detect --out outputs/scans_det   # góc bộ dò
```

## Giới hạn đã biết

- **Hoá đơn**: CV vẫn 5.9% vì bản thân tờ giấy thay đổi giữa các lần chụp: giấy mỏng, bị gập và nhăn. Lỗi này nằm ở tờ giấy, không phải ở cách tính.
- **Xoay chiều đọc là bước riêng** (`src/orient.py`, mục dưới). `warp` vẫn đánh số góc theo vị trí trong ảnh, nên tự nó chưa xoay.
- **Tiêu cự theo camera**, xem mục trên. Nếu biết tiêu cự (EXIF) thì truyền `focal` vào; có nhiều ảnh cùng máy thì dùng `pooled_focal`.
- **Giấy cong**: nắn từ 4 góc chỉ đúng với mặt phẳng. Trang sách cong ở gáy vẫn còn cong sau khi nắn.
- **Góc ngoài khung**: phần ngoài ảnh gốc thành mảng đen, đúng như mong đợi.

## Xoay về chiều đọc (`src/orient.py`)

```python
from src.orient import orientation, rotate
deg = orientation(flat)        # 0, 90, 180 hoặc 270: góc cần xoay theo chiều kim đồng hồ
upright = rotate(flat, deg)
```

Hai bước, đều trên ảnh mực: ảnh đã nắn được khử nền (`normalize`), ngưỡng Otsu, bỏ các thành
phần liên thông quá lớn (hình in, mảng tối).

1. **Dòng chữ nằm ngang hay dọc.** Chiếu ảnh mực lên trục dọc (tổng theo hàng) và trục ngang
   (tổng theo cột). Dòng chữ nằm ngang làm hồ sơ theo hàng dao động mạnh, vì dòng chữ xen với
   khoảng trắng giữa dòng, còn hồ sơ theo cột thì phẳng hơn. So năng lượng sai phân của hai hồ
   sơ; dọc thì xoay 90 độ.
2. **Xuôi hay ngược 180 độ.** So hai cách:
   - *hồ sơ chiếu*: trong mỗi dòng chữ, phần mực nằm trên dải chữ thường (nét lên của b, d, h,
     chữ hoa, dấu tiếng Việt) nhiều hơn phần nằm dưới (nét xuống của g, p, y);
   - *HOG + SVM tuyến tính*: cắt các mảnh 32 x 64 dọc theo từng dòng chữ (dòng được co về
     cao 32 px), tính HOG (ô 8 x 8, khối 2 x 2 ô, 9 hướng, chuẩn hoá L2-Hys, viết bằng NumPy),
     lấy trung bình giá trị quyết định của SVM trên các mảnh. HOG không bất biến khi xoay nên
     phân biệt được chữ xuôi và chữ ngược. SVM huấn luyện bằng `scripts/train_orient.py` chỉ
     trên tập dev của SmartDoc (ảnh gốc của 24 tài liệu và ảnh nắn từ nhãn, mảnh xuôi là mẫu
     dương, chính mảnh đó xoay 180 độ là mẫu âm), trọng số ở `src/orient_hog.npz`. Ở mức từng
     mảnh, độ chính xác kiểm chéo theo tài liệu chỉ 0.61, nhưng gộp hàng trăm mảnh của một
     trang thì đủ tin cậy.

Đánh giá (`scripts/orient_eval.py`) trên 112 ảnh dev tự chụp, nắn từ góc nhãn. Chiều đọc
đúng của từng ảnh được gán tay trong `labels/orientation_selfcap.json`. Mỗi ảnh được xoay thêm
0/90/180/270 độ để đủ 4 hướng, tổng 448 lần thử. Ảnh tự chụp không dùng để huấn luyện.

| | hồ sơ chiếu | HOG + SVM | Tesseract OSD |
|---|---:|---:|---:|
| ngang/dọc đúng | 99.1% | 99.1% | |
| xuôi/ngược đúng (đã biết ngang/dọc) | 91.1% | 95.1% | |
| **đúng cả 4 hướng** | 90.2% | **94.2%** | 59.2% |
| viết tay | 82.1% | 98.2% | 37.5% |
| A4 in | 100.0% | 100.0% | 67.9% |
| hoá đơn | 83.9% | 91.1% | 50.9% |
| trang sách | 94.6% | 87.5% | 80.4% |

Tesseract OSD (`--psm 0`) thường từ chối trả lời khi trang có ít chữ hoặc chữ viết tay, nên
kém nhất. HOG + SVM là mặc định của `orientation`.

Trường hợp sai điển hình: hoá đơn in toàn chữ hoa và chữ số (D15). Chữ hoa và chữ số cao bằng
nhau, không có nét lên hay nét xuống, còn các dòng gạch dưới (`$____`) lại nằm dưới chữ, nên cả
hai cách đều đoán ngược 180 độ. Trang sách nhiều hình thì ít dòng chữ để lấy mẫu.

## Nhận họ khổ giấy (`src/papersize.py`)

Một ảnh không cho biết kích thước tuyệt đối (A3, A4, A5 cùng tỉ lệ √2), chỉ cho biết tỉ lệ.
`snap_ratio(r)` khớp tỉ lệ đo được về họ khổ giấy gần nhất (A: √2, Letter: 11/8.5, Legal:
14/8.5) nếu lệch dưới 2%; không thì giữ tỉ lệ đo được. Sau khi khớp, `warp(..., ratio=r)`
nắn theo tỉ lệ chuẩn và `scan(..., paper="A4", dpi=300)` cho ảnh ra đúng 2480 x 3508 px.

Ngưỡng chọn trên tập dev (`scripts/papersize_eval.py`): A4 phải khớp đúng, còn hoá đơn và các
nhóm khác (không biết khổ) càng ít bị khớp càng tốt.

| nguồn góc, ngưỡng | A4 khớp đúng | sai số tỉ lệ A4 trước / sau | hoá đơn bị khớp |
|---|---:|---:|---:|
| tự chụp, góc nhãn, 2% | 100.0% | 0.70% / 0.00% | 7.1% |
| tự chụp, góc bộ dò, 2% | 92.9% | 1.01% / 0.52% | 0.0% |
| tự chụp, góc bộ dò, 3% | 96.4% | 1.01% / 0.41% | 32.1% |
| SmartDoc, góc nhãn, 2% | 42.6% | 2.39% / 1.91% | |
| SmartDoc, góc bộ dò, 2% | 39.1% | 6.24% / 5.81% | |

Ở ảnh tự chụp, ngưỡng 2% khớp đúng mọi tờ A4 từ góc nhãn mà chỉ khớp nhầm 2/28 hoá đơn. Ở
SmartDoc, tỉ lệ đo được lệch √2 trung bình 2.4% ngay cả với góc nhãn. Đó là vì khung hình video
1920 x 1080 có tiêu cự khác tiêu cự mặc định `PRIOR_F` (camera điện thoại chụp ảnh), nên phần
lớn tờ không được khớp. Khi không khớp được thì giữ tỉ lệ đo được, nên không sai thêm.

## Đo chất lượng ảnh nắn bằng ghép điểm đặc trưng (`scripts/warp_quality.py`)

Nếu nắn hoàn hảo thì ảnh nắn chỉ khác ảnh phẳng tham chiếu bởi một phép co giãn (và xoay bội
90 độ). Ghép điểm đặc trưng giữa hai ảnh (phép thử tỉ số của Lowe 0.75), ước lượng phép chiếu
H bằng RANSAC (ngưỡng 3 px), đưa 4 góc ảnh nắn qua H rồi đo khoảng cách tới 4 góc ảnh tham
chiếu, tính theo phần trăm cạnh ngắn. Cách này không dùng nhãn góc của ảnh đang đo, nên đo được
cả lỗi dò góc, lỗi tỉ lệ cạnh và độ cong của giấy.

- SmartDoc: tham chiếu là ảnh gốc của tài liệu.
- Ảnh tự chụp: không có ảnh gốc, nên tham chiếu là ảnh nắn từ góc nhãn của tư thế S1, và đo
  các tư thế S2-S4 của cùng tờ. Sai số gộp cả lỗi của ảnh S1.

So ORB (mô tả nhị phân, khoảng cách Hamming) với SIFT (khoảng cách Euclid), ảnh co về cạnh dài
1200 px, ghép coi là thành công khi có ít nhất 20 cặp khớp RANSAC.

```bash
python scripts/warp_quality.py                  # ảnh tự chụp dev và 1/5 khung hình SmartDoc dev
```

Sai số góc tính theo phần trăm cạnh ngắn của ảnh tham chiếu; tv là trung vị, tb là trung bình;
"< 1%", "< 2%" là tỉ lệ trong số ảnh ghép được.

| bộ dữ liệu | góc từ | đặc trưng | ghép được | sai số tv | sai số tb | < 1% | < 2% | ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tự chụp (84 ảnh) | nhãn | ORB | 100.0% | 1.29% | 2.30% | 27.4% | 84.5% | 387 |
|  | nhãn | SIFT | 97.6% | 1.22% | 1.54% | 31.7% | 84.1% | 1358 |
|  | bộ dò | ORB | 100.0% | 1.38% | 7.29% | 19.0% | 72.6% | 390 |
|  | bộ dò | SIFT | 98.8% | 1.39% | 3.75% | 18.1% | 72.3% | 1326 |
| SmartDoc (409 ảnh) | nhãn | ORB | 93.6% | 1.46% | 1.55% | 13.3% | 85.4% | 409 |
|  | nhãn | SIFT | 85.1% | 1.42% | 1.73% | 11.5% | 92.8% | 1380 |
|  | bộ dò | ORB | 90.0% | 1.18% | 2.72% | 34.0% | 81.2% | 408 |
|  | bộ dò | SIFT | 82.6% | 1.12% | 3.08% | 37.0% | 84.9% | 1377 |

- **ORB hay SIFT:** độ chính xác của H gần như nhau (trung vị chênh dưới 0.1 điểm), nhưng ORB
  ghép được nhiều ảnh hơn (SmartDoc: 93.6% so với 85.1%) và nhanh hơn khoảng 3.5 lần. Trung bình
  trên ảnh tự chụp (góc bộ dò) bị kéo lên bởi vài lần RANSAC chọn nhầm phép chiếu, nên trung vị đáng tin hơn.
- **Sai số nền của cách đo** khoảng 1.2-1.5% cạnh ngắn, kể cả khi nắn từ góc nhãn: giấy không
  phẳng hẳn, nhãn có sai số, và nội dung in ra không trùng tuyệt đối với ảnh gốc. Vì vậy số tuyệt
  đối chỉ dùng để so giữa các cách, không phải độ méo thật.
- **Góc bộ dò so với góc nhãn:** trung vị gần như bằng nhau, trên SmartDoc góc bộ dò còn thấp
  hơn (1.18% so với 1.46%). Phần lớn ảnh nắn từ góc bộ dò tốt ngang ảnh nắn từ góc nhãn; trung
  bình cao hơn là do các ảnh bộ dò bắt sai hẳn (nền 5).

## Độ lệch bên trong trang (`scripts/page_distortion.py`)

Bốn góc đúng chưa bảo đảm nội dung bên trong nằm đúng chỗ. Với các cặp điểm ORB ở trên, đặt ảnh nắn
chồng lên ảnh tham chiếu chỉ bằng phép co giãn theo hai chiều rồi đo khoảng cách từng cặp điểm, tính
theo phần trăm bề rộng trang. *Phần dư* là khoảng cách còn lại khi cho phép thêm một phép chiếu tốt
nhất, tức là phần do giấy cong, méo ống kính và sai số định vị điểm. *Giữa trang* là các điểm cách
mép từ 20% trở lên.

| ảnh | góc từ | số ảnh | lệch trung vị | lệch, mức 95% | giữa trang | rìa trang | phần dư trung vị |
|---|---|---:|---:|---:|---:|---:|---:|
| tự chụp, tất cả | nhãn | 84 | 0.82% | 1.36% | 0.78% | 0.77% | 0.14% |
| tự chụp, tất cả | bộ dò | 84 | 0.99% | 1.48% | 0.97% | 1.03% | 0.15% |
| tự chụp, viết tay | bộ dò | 21 | 1.25% | 1.64% | 1.26% | 1.21% | 0.16% |
| tự chụp, A4 in | bộ dò | 21 | 0.82% | 1.21% | 0.83% | 0.78% | 0.12% |
| tự chụp, hoá đơn | bộ dò | 21 | 0.94% | 1.37% | 0.92% | 0.95% | 0.13% |
| tự chụp, trang sách | bộ dò | 21 | 1.87% | 3.42% | 1.73% | 2.21% | 0.16% |
| SmartDoc, tất cả | nhãn | 205 | 0.96% | 1.43% | 0.89% | 1.02% | 0.20% |
| SmartDoc, tất cả | bộ dò | 205 | 0.84% | 1.32% | 0.76% | 0.96% | 0.20% |

- Điểm bên trong trang lệch trung vị khoảng 1% bề rộng trang (khoảng 2 mm trên giấy A4).
- Trang sách lệch nhiều nhất (1.87%, mức 95% là 3.42%), do trang cong ở gáy và lỗi góc của bộ dò.

## Chọn phép nội suy (`scripts/interp_eval.py`)

Chiếu 24 ảnh gốc của SmartDoc dev thành ảnh chụp nghiêng 0, 25, 45 độ rồi nắn lại, so với ảnh gốc.
Độ nét là phương sai Laplacian chia cho giá trị của ảnh gốc. CER đo trên 36 ảnh tự chụp dev có văn
bản chuẩn, góc nhãn, chuẩn hoá nền trên ảnh xám.

| nội suy | PSNR 0° | PSNR 25° | PSNR 45° | độ nét 0° | 25° | 45° | CER | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| láng giềng gần nhất | 18.61 | 18.29 | 17.80 | 1.39 | 1.06 | 0.81 | 16.6% | 3.3 |
| song tuyến | 20.48 | 19.90 | 19.15 | 0.47 | 0.31 | 0.20 | 11.3% | 3.6 |
| **bậc ba** (đang dùng) | 20.00 | 19.55 | 18.89 | 0.75 | 0.50 | 0.31 | 11.3% | 13.3 |
| Lanczos | 19.85 | 19.44 | 18.79 | 0.85 | 0.56 | 0.35 | 10.6% | 56.5 |

Song tuyến có PSNR cao nhất vì làm trơn nhiễu, nhưng làm mất nét nhiều nhất.
Láng giềng gần nhất tạo răng cưa nên độ nét vượt ảnh gốc khi nhìn thẳng và OCR kém nhất. Song tuyến
và bậc ba có cùng CER, nhưng bậc ba giữ nét hơn 1.6 lần. Lanczos cho CER thấp hơn bậc ba 0.7 điểm nhưng
chậm hơn khoảng 4 lần; bậc ba là mức giữa.
`warp(..., interp=cv2.INTER_LANCZOS4)` đổi phép nội suy.
