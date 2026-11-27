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
| naive | 5.50% | 1.10% | 2.0% | 13.6% | 1.1% | 5.3% | 5.86% |
| Zhang, f = 0.75 | 1.95% | 0.49% | 2.0% | 1.1% | 0.5% | 4.3% | 3.39% |

Với góc bộ dò, trung vị còn 0.49%. Trung bình bị kéo lên bởi vài tứ giác sai, như D32_S4 (xem
`docs/detect.md`), vì nắn đúng một tứ giác sai thì tỉ lệ vẫn sai.

Chạy lại:

```bash
python scripts/warp_all.py                                     # góc nhãn
python scripts/warp_all.py --corners outputs/preds/<ten>       # góc bộ dò
```

## Giới hạn đã biết

- **Hoá đơn**: CV vẫn 5.9% vì bản thân tờ giấy thay đổi giữa các lần chụp: giấy mỏng, bị gập và nhăn. Lỗi này nằm ở tờ giấy, không phải ở cách tính.
- **Chưa xoay về chiều đọc.** Bộ dò và nhãn đều đánh số góc theo vị trí trong ảnh, không theo chiều chữ, nên giấy nằm ngang hay chữ dọc thì ảnh ra cũng nằm ngang.
- **Tiêu cự theo camera**, xem mục trên. Nếu ảnh có EXIF thì truyền `focal` thật vào.
- **Giấy cong**: nắn từ 4 góc chỉ đúng với mặt phẳng. Trang sách cong ở gáy vẫn còn cong sau khi nắn.
- **Góc ngoài khung**: phần ngoài ảnh gốc thành mảng đen, đúng như mong đợi.
