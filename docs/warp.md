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
và f từ 0.70 đến 0.80 đều cho sai số trung bình dưới 1%. Các bảng ở mục dưới do `scripts/warp_all.py`
đo, lấy tỉ lệ từ kích thước ảnh ra (đã làm tròn pixel), nên có thể chênh bảng này khoảng 0.01 điểm
phần trăm.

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
| naive | 4.58% | 1.10% | 2.0% | 13.6% | 1.1% | 1.6% | 5.60% |
| Zhang, f = 0.75 | 0.97% | 0.41% | 2.0% | 1.1% | 0.5% | 0.3% | 3.15% |

Với góc bộ dò, trung vị còn 0.41%. Trung bình bị kéo lên bởi vài tứ giác sai, như D32_S1 (xem
`docs/detect.md`), vì nắn đúng một tứ giác sai thì tỉ lệ vẫn sai.

Chạy lại:

```bash
python scripts/warp_all.py                                     # góc nhãn
python scripts/warp_all.py --corners outputs/compare/selfcap_dev/detect --out outputs/scans_det   # góc bộ dò
```

## Giới hạn đã biết

- **Hoá đơn**: CV vẫn 5.9% vì bản thân tờ giấy thay đổi giữa các lần chụp: giấy mỏng, bị gập và nhăn. Lỗi này nằm ở tờ giấy, không phải ở cách tính.
- **Xoay chiều đọc là bước riêng** (`src/orient.py`, mục dưới). `warp` vẫn đánh số góc theo vị trí trong ảnh, nên tự nó chưa xoay.
- **Tiêu cự theo camera**, xem mục trên. Nếu ảnh có EXIF thì truyền `focal` thật vào.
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
| tự chụp, góc bộ dò, 2% | 92.9% | 1.00% / 0.51% | 7.1% |
| tự chụp, góc bộ dò, 3% | 92.9% | 1.00% / 0.51% | 32.1% |
| SmartDoc, góc nhãn, 2% | 42.6% | 2.39% / 1.91% | |
| SmartDoc, góc bộ dò, 2% | 37.2% | 6.14% / 5.73% | |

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
| tự chụp (84 ảnh) | nhãn | ORB | 100.0% | 1.33% | 2.69% | 31.0% | 78.6% | 418 |
| | nhãn | SIFT | 98.8% | 1.28% | 12.08% | 32.5% | 83.1% | 1110 |
| | bộ dò | ORB | 100.0% | 1.38% | 2.91% | 14.3% | 73.8% | 426 |
| | bộ dò | SIFT | 98.8% | 1.39% | 4.09% | 18.1% | 73.5% | 1073 |
| SmartDoc (409 ảnh) | nhãn | ORB | 93.6% | 1.46% | 1.62% | 10.7% | 84.1% | 451 |
| | nhãn | SIFT | 84.6% | 1.42% | 1.74% | 11.6% | 90.8% | 1095 |
| | bộ dò | ORB | 89.5% | 1.22% | 3.12% | 30.6% | 79.0% | 457 |
| | bộ dò | SIFT | 81.7% | 1.17% | 3.69% | 33.2% | 84.1% | 1092 |

- **ORB hay SIFT:** độ chính xác của H gần như nhau (trung vị chênh dưới 0.1 điểm), nhưng ORB
  ghép được nhiều ảnh hơn (SmartDoc: 93.6% so với 84.6%) và nhanh hơn khoảng 2.5 lần. Trung bình
  của SIFT trên ảnh tự chụp bị kéo lên 12% bởi một vài lần RANSAC chọn nhầm phép chiếu.
- **Sai số nền của cách đo** khoảng 1.2-1.5% cạnh ngắn, kể cả khi nắn từ góc nhãn: giấy không
  phẳng hẳn, nhãn có sai số, và nội dung in ra không trùng tuyệt đối với ảnh gốc. Vì vậy số tuyệt
  đối chỉ dùng để so giữa các cách, không phải độ méo thật.
- **Góc bộ dò so với góc nhãn:** trung vị gần như bằng nhau, trên SmartDoc góc bộ dò còn thấp
  hơn (1.22% so với 1.46%). Phần lớn ảnh nắn từ góc bộ dò tốt ngang ảnh nắn từ góc nhãn; trung
  bình cao hơn là do các ảnh bộ dò bắt sai hẳn (nền 5).
