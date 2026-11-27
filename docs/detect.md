# Tìm 4 góc tờ giấy (`src/detect.py`)

## Cách dùng

```python
from src.detect import detect

corners = detect(img)   # img đọc bằng cv2.imread
```

Trả về mảng 4x2 toạ độ theo ảnh gốc, thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái. Góc có thể âm hoặc vượt kích thước ảnh khi tờ giấy bị khung cắt mất. Nhận được cả ảnh xám và ảnh 4 kênh (PNG có nền trong suốt).

## Kết quả trên tập dev (112 ảnh)

Bộ dữ liệu và cách chia tập: `docs/du-lieu.md`.

| | |
|---|---|
| đạt (IoU >= 0.90) | **92.9%** (104/112) |
| IoU trung bình / trung vị | 0.966 / 0.981 |
| lỗi góc trung bình | 0.71% đường chéo |
| thời gian | trung bình 325 ms và 358 ms/ảnh ở hai lần chạy, chậm nhất 622–892 ms (CPU AMD Ryzen 5 5625U) |

Theo mức khó:

| S1 | S2 | S3 | S4 |
|---|---|---|---|
| 92.9% | 96.4% | 96.4% | 85.7% |

Theo nhóm tài liệu:

| viết tay | A4 in | hoá đơn | trang sách |
|---|---|---|---|
| 96.4% | 92.9% | 100.0% | 82.1% |

Không ảnh nào hỏng hẳn: IoU thấp nhất là 0.659.

## Cách hoạt động

Ảnh được thu nhỏ còn cạnh dài 640px, lọc trung vị để xoá nét chữ mà vẫn giữ mép giấy. Sau đó làm 3 bước.

**1. Sinh tứ giác ứng viên từ 3 nguồn**, vì mỗi nguồn hỏng ở một kiểu ảnh khác nhau:

- *Theo vùng*: ngưỡng Otsu trên độ sáng, độ "trắng" (sáng mà ít màu, tính trong không gian màu Lab) và độ nhạt màu. Mặt nạ được mở rồi đóng để làm sạch, sau đó tìm đường bao của các vùng lớn.
- *Theo đường bao*: Canny trên ảnh xám và trên kênh độ đậm màu, đóng lại để nối nét đứt, rồi tìm đường bao.
- *Theo đoạn thẳng*: tính hướng gradient bằng Sobel, chia hướng thành 8 nhóm như bước chia hướng của HOG. Mỗi nhóm tách thành các thành phần liên thông. Thành phần nào dài và mảnh là một đoạn thẳng, thành phần dày (mép giấy dính chữ) thì dùng RANSAC tách lấy phần thẳng. Các đoạn bị ngón tay cắt rời được nối lại thành một đường, rồi thử ghép 4 đường thành tứ giác.

Từ mỗi đường bao còn lấy thêm:

- 4 điểm cực (điểm có x+y, x-y lớn nhất và nhỏ nhất, và điểm trên cùng, phải nhất, dưới cùng, trái nhất).
- Các cạnh thẳng tìm bằng RANSAC lặp lại: tìm được một đường thì bỏ các điểm của nó rồi tìm tiếp. Ghép 4 đường thành 2 cặp gần song song, góc là giao điểm. Nhờ vậy góc bị tay che hoặc nằm ngoài khung vẫn dựng lại được từ hai cạnh kề.

**2. Chấm điểm từng ứng viên.** Với mỗi cạnh: dọc theo cạnh có mép thật không (gradient Sobel theo phương vuông góc), và màu Lab hai bên cạnh có khác nhau không. Điểm của tứ giác dựa vào cạnh yếu thứ hai chứ không phải yếu nhất, vì tay che hay giấy trắng trên nền trắng thường chỉ làm mất một cạnh. Nhân thêm hệ số gần vuông góc và hệ số diện tích. Loại hẳn tứ giác lõm, góc quá nhọn, dài quá 3.5 lần bề rộng, hoặc có từ 3 cạnh nằm dọc mép ảnh (là cái khung).

**3. Tinh chỉnh và chọn.** Sáu ứng viên tốt nhất được khớp lại từng cạnh bằng RANSAC trên các điểm Canny gần cạnh đó, rồi khớp bình phương nhỏ nhất trên các điểm RANSAC giữ lại, góc là giao điểm. Cuối cùng có luật "ngoài cùng": nếu có tứ giác to hơn ôm trọn cái đang chọn, điểm không kém nhiều, chỉ khác ở cạnh ngắn, và phần thêm vào trông giống giấy (cùng sắc màu, hoặc vẫn có chữ) thì lấy cái to. Chữ được tìm bằng phép đóng rồi lấy ảnh sau phép đóng trừ ảnh gốc. Luật này dành cho hoá đơn bị gấp: không có nó thì máy chỉ bắt được tới nếp gấp.

Kiểm tra tứ giác lồi và kiểm tra "tứ giác này nằm trong tứ giác kia" tự viết bằng tích có hướng.

## Hạn chế còn lại

8/112 ảnh dev không đạt:

| ảnh | IoU |
|---|---|
| printed_a4/D32_S4 | 0.659 |
| handwritten/D04_S4 | 0.773 |
| textbook_pages/D23_S4 | 0.850 |
| textbook_pages/D22_S4 | 0.857 |
| textbook_pages/D23_S2 | 0.870 |
| textbook_pages/D21_S3 | 0.873 |
| printed_a4/D32_S1 | 0.877 |
| textbook_pages/D22_S1 | 0.884 |

- **Trang sách mở** (5/8 trường hợp thất bại). Nhãn đặt cạnh trái ở gáy sách (chỉ tính trang trên cùng), máy hay bám mép ngoài của cả xấp trang. Trang cong ở gáy nên mép trang không còn thẳng.
- **Mép bàn dưới tờ giấy** (D32_S4). Cạnh dưới của tứ giác bị kéo ra mép bàn, vì mép bàn rõ hơn mép giấy.
- **Bóng đổ qua tờ giấy** (D04_S4). Mép bóng tạo một đường rõ cắt ngang tờ giấy, máy lấy đường đó làm cạnh dưới nên mất phần dưới tờ giấy. Không thêm luật riêng cho 1 ảnh để tránh chỉnh theo tập dev.
- Bộ chấm điểm chỉ xét mép của tứ giác, chưa xét bên trong có giống giấy không. Hàm `added_part_is_paper` đã có phép thử "giống giấy" nhưng mới dùng cho luật "ngoài cùng".

Chung: **không nhận ra ảnh không có giấy**. Trên 90 ảnh không có tờ giấy (ảnh của các bài lab), máy vẫn trả về tứ giác với điểm trung vị 0.55, cao nhất 1.0. Trên 112 ảnh dev có tờ giấy, điểm thấp nhất là 0.50 (trung vị 0.94). Hai khoảng chồng lên nhau nên chưa đặt được ngưỡng điểm để từ chối ảnh không có giấy.

## Test

```
python -m pytest tests/test_detect.py
```

Test `test_real_dev_image` chạy trên một ảnh thật thuộc tập dev (`handwritten/D01_S1`), và tự bỏ qua nếu chưa tải ảnh.

Dùng ảnh tự vẽ có đáp án biết trước: tìm đúng tờ giấy nghiêng, đúng thứ tự góc, góc ngoài khung giữ toạ độ âm, góc bị tay che vẫn dựng lại được từ hai cạnh kề, nhận ảnh xám và ảnh 4 kênh, không sửa ảnh đầu vào, toạ độ theo đúng độ phân giải gốc. Đã thử cố tình làm hỏng bộ dò (ép toạ độ về trong khung, đảo thứ tự góc, quên đổi toạ độ) và test đều báo lỗi.
