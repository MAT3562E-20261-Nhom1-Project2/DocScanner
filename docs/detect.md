# Tìm 4 góc tờ giấy (`src/detect.py`)

## Cách dùng

```python
from src.detect import detect

corners = detect(img)   # img đọc bằng cv2.imread
```

Trả về mảng 4x2 toạ độ theo ảnh gốc, thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái. Góc có thể âm hoặc vượt kích thước ảnh khi tờ giấy bị khung cắt mất. Nhận được cả ảnh xám và ảnh 4 kênh (PNG có nền trong suốt).

## Kết quả trên tập dev

Bộ dữ liệu và cách chia tập: `docs/du-lieu.md`. Một ảnh **đạt** khi IoU với nhãn >= 0.90.

```bash
python scripts/compare_detectors.py --data selfcap --ablation      # 112 ảnh tự chụp
python scripts/compare_detectors.py --data smartdoc --ablation     # 2042 ảnh SmartDoc
```

### So với hai cách làm quen thuộc

- **Canny + đường bao** (`src/baselines.py: detect_contour`): ảnh xám, lọc Gauss 5 x 5, Canny
  50/150, giãn 3 x 3, lấy 5 đường bao lớn nhất, đường bao đầu tiên mà `approxPolyDP` (sai số
  2% chu vi) cho ra đúng 4 đỉnh là tờ giấy; không có thì lấy hình chữ nhật xoay nhỏ nhất bao
  đường bao lớn nhất.
- **Hough** (`detect_hough`): Canny rồi biến đổi Hough chuẩn, bỏ các đường gần trùng, chia 24
  đường mạnh nhất thành 2 nhóm hướng bằng k-means trên (cos 2θ, sin 2θ); mỗi nhóm lấy 2 đường
  mạnh nhất cách nhau đủ xa, 4 góc là giao điểm.

| phương pháp | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | JI |
|---|---:|---:|---:|---:|---:|---:|
| Canny + đường bao | 50.9% | 0.704 | 7.00% | 50.7% | 0.639 | 0.634 |
| Hough | 20.5% | 0.448 | 14.55% | 25.3% | 0.321 | 0.318 |
| **bộ dò của dự án** | **93.8%** | **0.969** | **0.68%** | **87.7%** | **0.933** | **0.934** |
| bộ dò + tinh chỉnh dưới pixel | 93.8% | 0.969 | 0.69% | 87.7% | 0.937 | 0.937 |

Lỗi góc tính theo phần trăm đường chéo ảnh. JI là chỉ số Jaccard theo cách chấm của SmartDoc
(IoU sau khi nắn về khung tờ giấy). Hai cách quen thuộc hỏng theo hai kiểu: không ra được tứ giác
nào (Canny + đường bao: 10/112 và 256/2042 ảnh; Hough: 17/112 và 1029/2042), hoặc bắt nhầm mép
bàn, mép bóng, khung chữ.

Theo mức khó (tự chụp) và theo nền (SmartDoc):

| phương pháp | S1 | S2 | S3 | S4 | nền 1 | nền 2 | nền 3 | nền 4 | nền 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canny + đường bao | 60.7 | 28.6 | 75.0 | 39.3 | 30.3 | 81.4 | 99.6 | 0.0 | 0.0 |
| Hough | 17.9 | 17.9 | 25.0 | 21.4 | 21.5 | 27.5 | 56.0 | 0.0 | 0.0 |
| bộ dò của dự án | 92.9 | 96.4 | 96.4 | 89.3 | 100.0 | 99.6 | 100.0 | 86.7 | 6.0 |

Theo nhóm tài liệu (tự chụp): viết tay 96.4%, A4 in 96.4%, hoá đơn 100.0%, trang sách 82.1%.

Thời gian trên ảnh tự chụp khi chạy một tiến trình (Google Colab, 2 luồng CPU): bộ dò của dự án trung
bình 468 ms/ảnh, tinh chỉnh dưới pixel thêm 12 ms; Canny + đường bao 6 ms; Hough 17 ms. Trên CPU AMD
Ryzen 5 5625U, bộ dò mất 253 ms/ảnh.

### Bỏ từng phần

| cấu hình | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | nền 4 | nền 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| (đủ) | 93.8% | 0.969 | 0.68% | 87.7% | 0.933 | 86.7% | 6.0% |
| chỉ nguồn vùng | 74.1% | 0.893 | 2.74% | 44.4% | 0.634 | 90.8% | 9.3% |
| chỉ nguồn đường bao | 92.9% | 0.962 | 0.87% | 88.6% | 0.916 | 95.1% | 0.0% |
| chỉ nguồn đoạn thẳng | 93.8% | 0.947 | 0.58% | 83.0% | 0.849 | 76.4% | 0.5% |
| bỏ khớp lại cạnh | 92.0% | 0.965 | 0.74% | 87.5% | 0.920 | 81.8% | 12.0% |
| bỏ luật đường bao ngoài | 91.1% | 0.959 | 0.88% | 82.6% | 0.915 | 62.2% | 5.6% |
| bỏ khoảng cách màu hai bên cạnh | 92.0% | 0.964 | 0.76% | 81.8% | 0.886 | 53.6% | 4.2% |
| bỏ so sắc màu phía trong | 92.9% | 0.968 | 0.68% | 87.4% | 0.916 | 85.0% | 5.1% |

- Khoảng cách màu hai bên cạnh và luật đường bao ngoài có ảnh hưởng rõ nhất: bỏ đi thì tỉ lệ đạt
  trên SmartDoc giảm 5-6 điểm, chủ yếu ở giấy trắng trên nền trắng (nền 4 còn 53.6% và 62.2%).
- Ghép ba nguồn ứng viên ít ảnh hưởng tới tỉ lệ đạt: riêng nguồn đường bao đã đạt 92.9% và 88.6%.
  Ghép cả ba cho IoU trung bình cao nhất trên cả hai bộ, đổi lại thời gian chạy tăng hơn gấp đôi.
- Nguồn vùng một mình đạt 90.8% ở nền 4 nhưng chỉ 30.3% ở nền 1 và 12.3% ở nền 3.
- So sắc màu phía trong tăng IoU trung bình trên SmartDoc từ 0.916 lên 0.933 và giảm lỗi góc từ
  2.07% xuống 1.36% đường chéo; trên ảnh tự chụp gần như không đổi.

### Căn cứ chọn không gian màu, bộ lọc và tham số

`scripts/sensitivity.py` chạy lại bộ dò khi đổi từng lựa chọn, giữ nguyên mọi thứ khác. Ảnh tự chụp
lấy đủ 112 ảnh dev; SmartDoc lấy 1 trong 10 khung hình dev (205 ảnh), nên số của cấu hình mặc định
ở đây (88.8%) khác số trên đủ 2042 ảnh (87.7%). Giá trị mặc định được chọn trước, các bảng dưới chỉ
để kiểm tra, không chỉnh lại tham số theo chúng.

```bash
python scripts/sensitivity.py --data selfcap
python scripts/sensitivity.py --data smartdoc --every 10
```

**Màu so với ảnh xám**

| đặc trưng | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | lỗi góc | nền 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| chỉ vùng, ảnh xám | 64.3% | 0.805 | 4.63% | 0.0% | 0.196 | 24.63% | 0.0% |
| chỉ vùng, kênh L | 62.5% | 0.807 | 3.89% | 0.0% | 0.192 | 24.61% | 0.0% |
| chỉ vùng, Lab | 74.1% | 0.893 | 2.74% | 44.4% | 0.631 | 9.70% | 90.6% |
| đủ nguồn, ảnh xám | 90.2% | 0.955 | 0.98% | 75.6% | 0.816 | 5.15% | 21.9% |
| đủ nguồn, kênh L | 91.1% | 0.961 | 0.84% | 73.7% | 0.795 | 5.88% | 12.5% |
| Lab, bỏ chroma | 93.8% | 0.968 | 0.68% | 84.4% | 0.862 | 4.15% | 75.0% |
| Lab, gradient chỉ L | 93.8% | 0.969 | 0.67% | 83.9% | 0.889 | 2.66% | 68.8% |
| Lab đầy đủ | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |

- Trên ảnh tự chụp màu chỉ thêm 3-4 điểm, phần lớn ở hoá đơn trên mặt bàn ám hồng (89.3% với ảnh
  xám, 100% với Lab).
- Trên SmartDoc, ảnh xám hỏng ở giấy trắng trên nền trắng (nền 4: 21.9% so với 93.8%). Bỏ độ trắng
  và độ nhạt màu, hoặc chỉ lấy gradient trên L, thì nền 4 cũng tụt về 69-75%.

**Bộ lọc trước khi dò**

| bộ lọc | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | lỗi góc | nền 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| không lọc | 93.8% | 0.961 | 0.93% | 89.3% | 0.946 | 1.13% | 100.0% |
| Gauss 3 | 89.3% | 0.952 | 1.18% | 87.3% | 0.932 | 1.44% | 90.6% |
| Gauss 5 | 92.9% | 0.958 | 1.04% | 85.4% | 0.933 | 1.39% | 81.2% |
| Gauss 7 | 92.0% | 0.951 | 1.16% | 81.5% | 0.909 | 1.84% | 53.1% |
| trung vị 3 | 91.1% | 0.960 | 0.87% | 86.8% | 0.941 | 1.18% | 90.6% |
| trung vị 5 | 92.0% | 0.963 | 0.81% | 88.3% | 0.941 | 1.15% | 93.8% |
| trung vị 7 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| trung vị 9 | 93.8% | 0.969 | 0.68% | 86.3% | 0.923 | 1.57% | 81.2% |

- Trung vị 7 x 7 không làm tăng tỉ lệ đạt so với không lọc. Lợi ích đo được là lỗi góc trên ảnh tự
  chụp giảm từ 0.93% xuống 0.68%; trên SmartDoc lỗi góc không giảm.
- Lọc Gauss kém hơn không lọc trên cả hai bộ, vì làm nhoè các mép có tương phản thấp.

**Phần tử cấu trúc của các phép hình thái**

Mặc định: mở rồi đóng mặt nạ bằng hình vuông 7 x 7, đóng biên Canny bằng 3 x 3 và 7 x 7, phép
black-hat (ảnh sau phép đóng trừ ảnh gốc) 9 x 9.

| phần tử cấu trúc | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | lỗi góc | nền 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vuông, mặt nạ 3 | 93.8% | 0.969 | 0.68% | 87.8% | 0.929 | 1.44% | 93.8% |
| vuông, mặt nạ 7 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| vuông, mặt nạ 11 | 92.9% | 0.967 | 0.72% | 88.3% | 0.941 | 1.19% | 93.8% |
| vuông, mặt nạ 15 | 93.8% | 0.967 | 0.70% | 88.3% | 0.938 | 1.33% | 93.8% |
| ellipse, mặt nạ 7 | 93.8% | 0.968 | 0.69% | 88.8% | 0.944 | 1.07% | 93.8% |
| đóng biên 3 | 93.8% | 0.969 | 0.68% | 88.3% | 0.943 | 1.18% | 90.6% |
| đóng biên 7 | 93.8% | 0.969 | 0.67% | 88.8% | 0.943 | 1.16% | 93.8% |
| đóng biên 5, 11 | 92.9% | 0.968 | 0.69% | 88.8% | 0.949 | 0.90% | 93.8% |
| black-hat 5 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| black-hat 15 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| chỉ vùng, vuông 3 | 74.1% | 0.903 | 2.37% | 45.4% | 0.639 | 9.36% | 90.6% |
| chỉ vùng, vuông 7 | 74.1% | 0.893 | 2.74% | 44.4% | 0.631 | 9.70% | 90.6% |
| chỉ vùng, vuông 11 | 74.1% | 0.903 | 2.04% | 42.4% | 0.626 | 9.78% | 90.6% |
| chỉ vùng, vuông 15 | 73.2% | 0.885 | 2.61% | 42.4% | 0.623 | 10.02% | 87.5% |
| chỉ vùng, ellipse 7 | 75.0% | 0.893 | 2.72% | 44.4% | 0.629 | 9.76% | 90.6% |
| chỉ vùng, không mở/đóng | 76.8% | 0.903 | 2.51% | 48.3% | 0.662 | 8.75% | 87.5% |

- Đổi cỡ hoặc hình dạng phần tử cấu trúc chỉ làm tỉ lệ đạt đổi trong 1 điểm. Với riêng nguồn vùng,
  bỏ hẳn phép mở và đóng còn nhỉnh hơn: ứng viên dựng từ đường bao ngoài nên lỗ do chữ không ảnh
  hưởng, còn phép đóng có thể nối tờ giấy với vật sáng bên cạnh.
- Căn cứ kích thước (`scripts/morph_stats.py`, ảnh dev ở 640 px): nét chữ có bề dày trung vị 1.8 px,
  99.8% mảnh hơn 7 px, nên phép đóng 7 x 7 lấp được nét chữ. Biên Canny dọc cạnh giấy có những chỗ
  đứt dài hơn 6 px ở 70% số ảnh (trung vị 14 px), phép đóng không nối được; các chỗ này do nguồn
  đoạn thẳng và bước khớp lại cạnh xử lý.
- Black-hat bật lên ở mọi cấu trúc tối và mảnh, không chỉ chữ: trên 28 ảnh viết tay chụp trên chiếu
  cói, trung vị 7.8% điểm trong tờ giấy và 67.0% điểm ngoài tờ giấy có đáp ứng. Vì vậy bộ dò không
  dùng nó để tìm chữ, chỉ so mật độ đáp ứng giữa hai phần của cùng một tờ giấy.

**Cách khớp lại cạnh**

| cách khớp | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | lỗi góc | nền 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| không khớp lại | 92.0% | 0.965 | 0.74% | 87.8% | 0.928 | 1.36% | 90.6% |
| bình phương nhỏ nhất | 93.8% | 0.963 | 0.74% | 86.8% | 0.921 | 1.58% | 87.5% |
| RANSAC + bình phương nhỏ nhất | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |

RANSAC loại được các điểm biên của chữ và vật khác; trên SmartDoc, bình phương nhỏ nhất một mình bị
các điểm này kéo lệch nên kém hơn cả không khớp lại.

**Bảy tham số của điểm số và ngưỡng**

| tham số (mỗi dòng đổi một) | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | lỗi góc | nền 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mặc định | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| Canny 15/45 | 93.8% | 0.969 | 0.67% | 86.8% | 0.928 | 1.61% | 93.8% |
| Canny 20/60 | 93.8% | 0.965 | 0.74% | 87.8% | 0.945 | 1.06% | 93.8% |
| Canny 45/135 | 92.9% | 0.968 | 0.69% | 87.8% | 0.943 | 1.09% | 93.8% |
| Canny 60/180 | 93.8% | 0.969 | 0.65% | 87.8% | 0.945 | 1.06% | 93.8% |
| độ trắng 1 | 93.8% | 0.968 | 0.70% | 88.8% | 0.942 | 1.19% | 93.8% |
| độ trắng 3 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.20% | 93.8% |
| độ trắng 4 | 93.8% | 0.969 | 0.68% | 88.3% | 0.942 | 1.19% | 90.6% |
| nhạt màu 2 | 93.8% | 0.969 | 0.67% | 87.3% | 0.943 | 1.09% | 90.6% |
| nhạt màu 6 | 93.8% | 0.969 | 0.68% | 87.8% | 0.945 | 1.07% | 93.8% |
| nhạt màu 8 | 92.0% | 0.965 | 0.78% | 86.8% | 0.923 | 1.71% | 90.6% |
| gradient 3.5 | 92.9% | 0.967 | 0.71% | 89.3% | 0.961 | 0.56% | 96.9% |
| gradient 10.5 | 91.1% | 0.964 | 0.75% | 84.9% | 0.896 | 2.43% | 68.8% |
| gradient 14 | 92.0% | 0.965 | 0.72% | 83.4% | 0.895 | 2.63% | 68.8% |
| khoảng cách màu 7 | 92.9% | 0.968 | 0.70% | 87.8% | 0.939 | 1.31% | 90.6% |
| khoảng cách màu 21 | 93.8% | 0.969 | 0.67% | 87.3% | 0.916 | 2.05% | 87.5% |
| khoảng cách màu 28 | 92.9% | 0.967 | 0.71% | 85.4% | 0.901 | 2.49% | 75.0% |
| trọng số biên 0.35 | 93.8% | 0.969 | 0.68% | 89.3% | 0.949 | 1.01% | 96.9% |
| trọng số biên 0.45 | 93.8% | 0.969 | 0.68% | 89.3% | 0.946 | 1.14% | 96.9% |
| trọng số biên 0.65 | 93.8% | 0.969 | 0.68% | 87.3% | 0.926 | 1.66% | 84.4% |
| trọng số biên 0.75 | 93.8% | 0.968 | 0.70% | 86.8% | 0.926 | 1.67% | 84.4% |
| bao ngoài 0.75 | 92.9% | 0.966 | 0.72% | 88.8% | 0.942 | 1.19% | 93.8% |
| bao ngoài 0.80 | 93.8% | 0.969 | 0.68% | 88.8% | 0.942 | 1.19% | 93.8% |
| bao ngoài 0.90 | 92.9% | 0.965 | 0.76% | 88.3% | 0.941 | 1.22% | 90.6% |
| bao ngoài 0.95 | 92.0% | 0.963 | 0.78% | 83.9% | 0.928 | 1.41% | 71.9% |

- Trong các khoảng đã thử, tỉ lệ đạt nằm trong 91.1-93.8% (tự chụp) và 83.4-89.3% (SmartDoc).
- Nhạy nhất là ngưỡng gradient (mặc định 7), ngưỡng khoảng cách màu (14) và ngưỡng của luật đường
  bao ngoài (0.85). Hai hệ số của độ trắng (2) và độ nhạt màu (4) gần như không ảnh hưởng.
- Trọng số biên mặc định là 0.55, ngưỡng Canny mặc định 30/90. Khoảng cách màu tính trên Lab 8 bit
  của OpenCV (L giãn ra 0-255), nên ngưỡng 14 không cùng thang với Delta E CIE76.

### Kết quả theo thuộc tính của ảnh

`scripts/analyze_groups.py` chia ảnh theo diện tích tờ giấy trong khung, độ nghiêng (tính từ 4 góc
nhãn) và việc có góc nằm ngoài khung. Khoảng tin cậy 95% lấy mẫu lại theo tờ giấy (bootstrap 4000
lần), vì 4 ảnh của cùng một tờ không độc lập; nhóm đạt 100% dùng cận Clopper-Pearson theo số tờ.

```bash
python scripts/analyze_groups.py                      # đọc outputs/compare/<bộ>_dev/per_image.csv
```

| nhóm ảnh | số ảnh | số tờ | đạt | khoảng tin cậy 95% |
|---|---:|---:|---:|---:|
| tự chụp: tất cả | 112 | 28 | 93.8% | 87.5-98.2% |
| tự chụp: handwritten | 28 | 7 | 96.4% | 89.3-100.0% |
| tự chụp: printed_a4 | 28 | 7 | 96.4% | 89.3-100.0% |
| tự chụp: receipts | 28 | 7 | 100.0% | 59.0-100.0% |
| tự chụp: textbook_pages | 28 | 7 | 82.1% | 64.3-96.4% |
| tự chụp: diện tích 0-15% | 14 | 13 | 92.9% | 76.9-100.0% |
| tự chụp: diện tích 15-30% | 32 | 18 | 100.0% | 81.5-100.0% |
| tự chụp: diện tích 30-50% | 26 | 19 | 96.2% | 86.4-100.0% |
| tự chụp: diện tích >= 50% | 40 | 19 | 87.5% | 74.3-97.6% |
| tự chụp: độ nghiêng 0-10° | 58 | 28 | 94.8% | 88.5-100.0% |
| tự chụp: độ nghiêng 10-20° | 29 | 20 | 96.6% | 89.3-100.0% |
| tự chụp: độ nghiêng 20-30° | 8 | 8 | 75.0% | 50.0-100.0% |
| tự chụp: độ nghiêng >= 30° | 17 | 17 | 94.1% | 82.4-100.0% |
| tự chụp: đủ 4 góc trong khung | 93 | 28 | 96.8% | 92.6-100.0% |
| tự chụp: có góc bị cắt | 19 | 15 | 78.9% | 57.1-100.0% |
| SmartDoc: tất cả | 2042 | 24 | 87.7% | 85.5-89.4% |
| SmartDoc: diện tích 0-15% | 1766 | 24 | 87.5% | 85.4-89.2% |
| SmartDoc: diện tích 15-30% | 276 | 24 | 89.1% | 82.4-94.6% |
| SmartDoc: độ nghiêng 0-10° | 4 | 4 | 75.0% | 25.0-100.0% |
| SmartDoc: độ nghiêng 10-20° | 206 | 24 | 91.3% | 84.7-96.8% |
| SmartDoc: độ nghiêng 20-30° | 1196 | 24 | 84.3% | 82.1-86.3% |
| SmartDoc: độ nghiêng >= 30° | 636 | 24 | 93.1% | 90.4-95.4% |

- Ảnh có góc ngoài khung (19/112 ảnh dev) đạt 78.9%, ảnh đủ 4 góc đạt 96.8%. Lỗi góc trung vị của
  các góc nằm ngoài khung là 1.27% đường chéo, của góc trong khung ở cùng các ảnh đó là 0.50%.
- Nhóm diện tích từ 50% trở lên đạt thấp hơn vì chứa 12 trong 19 ảnh bị cắt góc.
- Hoá đơn đạt 100% nhưng chỉ có 7 tờ, nên cận dưới của khoảng tin cậy là 59%.
- Mức S1-S4 không trùng hẳn với một thuộc tính hình học: S3 của tờ D31 chiếm 66% khung hình, còn S4
  của nó chỉ chiếm 15%. Bảng trên không phụ thuộc vào cách đặt tên mức.

### Tinh chỉnh góc ở độ phân giải gốc

`scripts/refine_eval.py` so ba cách tinh chỉnh 4 góc của bộ dò, trên ảnh gốc:

```bash
python scripts/refine_eval.py                              # 112 ảnh tự chụp (1280 px)
python scripts/refine_eval.py --data smartdoc --every 2    # 1021 ảnh SmartDoc (1920 px)
```

- *khớp cạnh* (`refine_edges`): mục 4 ở trên.
- *cornerSubPix*: `cv2.cornerSubPix` quanh từng góc, cửa sổ khoảng 2.5 pixel lúc dò.
- *Harris*: thay mỗi góc bằng điểm có đáp ứng Harris lớn nhất trong cửa sổ quanh nó.

Lỗi góc tính theo phần trăm đường chéo ảnh; cột "ảnh đạt" chỉ tính các ảnh bộ dò đã đạt, vì
tinh chỉnh chỉ có nghĩa khi tứ giác đã đúng chỗ; "tốt hơn" là tỉ lệ ảnh đạt có lỗi góc giảm.
Cột ms là thời gian thêm cho mỗi ảnh (tự chụp / SmartDoc) khi chạy hai tiến trình song song.

| cách | tự chụp: lỗi tv | lỗi tb (ảnh đạt) | tốt hơn | SmartDoc: lỗi tv | lỗi tb (ảnh đạt) | tốt hơn | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| không tinh chỉnh | 0.361 | 0.485 | | 0.175 | 0.200 | | |
| **khớp cạnh** | 0.362 | 0.497 | 47.6% | **0.122** | **0.161** | **84.6%** | 19 / 27 |
| cornerSubPix | 0.342 | 0.466 | 61.9% | 0.132 | 0.164 | 79.0% | 1 / 2 |
| Harris | 0.332 | 0.448 | 65.7% | 0.197 | 0.220 | 39.5% | 2 / 3 |

- Trên SmartDoc (ảnh 1920 px, mỗi pixel lúc dò bằng 3 pixel ảnh gốc), khớp cạnh giảm lỗi góc
  trung vị khoảng 30% và cải thiện 84.6% số ảnh; cornerSubPix đạt 0.132% và 79.0%.
- Trên ảnh tự chụp (1280 px, mỗi pixel lúc dò chỉ bằng 2 pixel ảnh gốc), cả ba cách chỉ đổi lỗi
  góc vài phần trăm.
- Harris tốt nhất trên ảnh tự chụp nhưng kém nhất trên SmartDoc: góc tờ giấy SmartDoc hay bị
  chữ in sát mép hoặc vật khác che, cực đại Harris khi đó rơi vào góc của chữ.
- `scan` dùng khớp cạnh vì nó cải thiện rõ nhất trên ảnh độ phân giải cao, còn ảnh tự chụp gần
  như không đổi.

### Thử độ bền

`scripts/robustness.py` làm xấu từng ảnh dev theo 9 kiểu, mỗi kiểu 4 mức (seed cố định), rồi
chạy cả ba bộ dò. Với phép thu nhỏ và phép xoay, nhãn góc được biến đổi theo.

```bash
python scripts/robustness.py                              # 112 ảnh tự chụp
python scripts/robustness.py --data smartdoc --every 20   # 102 ảnh SmartDoc
```

Tỉ lệ đạt (%) trên ảnh tự chụp:

| làm xấu | mức | Canny + đường bao | Hough | bộ dò của dự án |
|---|---:|---:|---:|---:|
| ảnh gốc | | 50.9 | 20.5 | 93.8 |
| nhiễu Gauss σ | 10 | 51.8 | 20.5 | 92.0 |
| nhiễu Gauss σ | 20 | 45.5 | 22.3 | 89.3 |
| nhiễu Gauss σ | 35 | 42.9 | 17.9 | 83.9 |
| nhiễu Gauss σ | 50 | 36.6 | 17.0 | 80.4 |
| muối tiêu, tỉ lệ | 0.01 | 47.3 | 18.8 | 92.0 |
| muối tiêu, tỉ lệ | 0.03 | 37.5 | 18.8 | 90.2 |
| muối tiêu, tỉ lệ | 0.06 | 32.1 | 17.0 | 90.2 |
| muối tiêu, tỉ lệ | 0.1 | 25.0 | 18.8 | 90.2 |
| Poisson, tối đi k lần | 4 | 40.2 | 18.8 | 89.3 |
| Poisson, tối đi k lần | 8 | 42.0 | 18.8 | 86.6 |
| Poisson, tối đi k lần | 16 | 36.6 | 21.4 | 82.1 |
| Poisson, tối đi k lần | 32 | 31.2 | 16.1 | 75.9 |
| mờ Gauss σ (‰ cạnh dài) | 2 | 49.1 | 52.7 | 89.3 |
| mờ Gauss σ (‰ cạnh dài) | 4 | 47.3 | 57.1 | 86.6 |
| mờ Gauss σ (‰ cạnh dài) | 6 | 12.5 | 14.3 | 87.5 |
| mờ Gauss σ (‰ cạnh dài) | 10 | 0.0 | 0.0 | 76.8 |
| mờ chuyển động (% cạnh dài) | 1 | 34.8 | 28.6 | 84.8 |
| mờ chuyển động (% cạnh dài) | 2 | 0.0 | 0.0 | 80.4 |
| mờ chuyển động (% cạnh dài) | 4 | 0.0 | 0.0 | 70.5 |
| mờ chuyển động (% cạnh dài) | 6 | 0.0 | 0.0 | 63.4 |
| JPEG chất lượng | 50 | 49.1 | 18.8 | 92.0 |
| JPEG chất lượng | 25 | 50.9 | 24.1 | 92.0 |
| JPEG chất lượng | 10 | 46.4 | 20.5 | 81.2 |
| JPEG chất lượng | 5 | 32.1 | 19.6 | 79.5 |
| tối đi, gamma | 1.5 | 47.3 | 23.2 | 91.1 |
| tối đi, gamma | 2.0 | 50.0 | 30.4 | 86.6 |
| tối đi, gamma | 3.0 | 53.6 | 34.8 | 83.9 |
| tối đi, gamma | 4.0 | 45.5 | 36.6 | 79.5 |
| thu nhỏ, cạnh dài (px) | 960 | 50.0 | 21.4 | 92.9 |
| thu nhỏ, cạnh dài (px) | 640 | 50.9 | 20.5 | 93.8 |
| thu nhỏ, cạnh dài (px) | 480 | 46.4 | 32.1 | 92.9 |
| thu nhỏ, cạnh dài (px) | 320 | 45.5 | 38.4 | 92.0 |
| xoay (độ) | 5 | 42.0 | 21.4 | 92.9 |
| xoay (độ) | 15 | 25.0 | 19.6 | 92.9 |
| xoay (độ) | 30 | 22.3 | 27.7 | 91.1 |
| xoay (độ) | 45 | 19.6 | 9.8 | 86.6 |

- Bộ dò của dự án giữ từ 75.9% trở lên ở mọi mức, trừ mờ chuyển động vệt dài 4% và 6% cạnh ảnh
  (70.5% và 63.4%). Thu nhỏ còn 320 px gần như không ảnh hưởng (92.0%) vì bộ dò vốn làm việc ở
  640 px; xoay tới 30 độ cũng vậy.
- Mờ chuyển động là kiểu khó nhất (63.4% ở vệt dài 6% cạnh ảnh): vệt mờ theo phương ngang làm hai
  cạnh giấy vuông góc với hướng chuyển động nhoè thành dải rộng, gradient trên hai cạnh đó yếu đi.
- Nhiễu Gauss, nhiễu Poisson và ảnh tối làm giảm dần (còn 75.9-80.4% ở mức nặng nhất); nhiễu muối
  tiêu ít ảnh hưởng hơn (còn 90.2% ở mức 10% điểm ảnh hỏng) vì lọc trung vị xoá được.
- Canny + đường bao giảm về 0 khi ảnh mờ nhiều vì Canny 50/150 không còn ra biên. Hough lại
  khá lên khi mờ nhẹ (20.5% lên 57.1%) vì làm mờ xoá vân nền và chữ, bớt đường thẳng giả.

Tỉ lệ đạt (%) trên SmartDoc (103 ảnh dev, 1 trong 20 khung hình):

| làm xấu | mức | Canny + đường bao | Hough | bộ dò của dự án |
|---|---:|---:|---:|---:|
| ảnh gốc | | 51.5 | 18.4 | 88.3 |
| nhiễu Gauss σ | 10 | 49.5 | 16.5 | 84.5 |
| nhiễu Gauss σ | 20 | 48.5 | 18.4 | 84.5 |
| nhiễu Gauss σ | 35 | 45.6 | 15.5 | 80.6 |
| nhiễu Gauss σ | 50 | 31.1 | 9.7 | 77.7 |
| muối tiêu, tỉ lệ | 0.01 | 49.5 | 17.5 | 87.4 |
| muối tiêu, tỉ lệ | 0.03 | 43.7 | 15.5 | 84.5 |
| muối tiêu, tỉ lệ | 0.06 | 28.2 | 14.6 | 84.5 |
| muối tiêu, tỉ lệ | 0.1 | 21.4 | 10.7 | 84.5 |
| Poisson, tối đi k lần | 4 | 48.5 | 16.5 | 84.5 |
| Poisson, tối đi k lần | 8 | 37.9 | 15.5 | 79.6 |
| Poisson, tối đi k lần | 16 | 26.2 | 8.7 | 75.7 |
| Poisson, tối đi k lần | 32 | 20.4 | 10.7 | 58.3 |
| mờ Gauss σ (‰ cạnh dài) | 2 | 21.4 | 10.7 | 79.6 |
| mờ Gauss σ (‰ cạnh dài) | 4 | 0.0 | 0.0 | 77.7 |
| mờ Gauss σ (‰ cạnh dài) | 6 | 0.0 | 0.0 | 63.1 |
| mờ Gauss σ (‰ cạnh dài) | 10 | 0.0 | 0.0 | 35.0 |
| mờ chuyển động (% cạnh dài) | 1 | 12.6 | 6.8 | 83.5 |
| mờ chuyển động (% cạnh dài) | 2 | 0.0 | 0.0 | 74.8 |
| mờ chuyển động (% cạnh dài) | 4 | 0.0 | 0.0 | 41.7 |
| mờ chuyển động (% cạnh dài) | 6 | 0.0 | 0.0 | 15.5 |
| JPEG chất lượng | 50 | 51.5 | 18.4 | 86.4 |
| JPEG chất lượng | 25 | 50.5 | 19.4 | 86.4 |
| JPEG chất lượng | 10 | 50.5 | 20.4 | 82.5 |
| JPEG chất lượng | 5 | 30.1 | 13.6 | 83.5 |
| tối đi, gamma | 1.5 | 59.2 | 18.4 | 87.4 |
| tối đi, gamma | 2.0 | 62.1 | 19.4 | 87.4 |
| tối đi, gamma | 3.0 | 63.1 | 28.2 | 74.8 |
| tối đi, gamma | 4.0 | 61.2 | 29.1 | 62.1 |
| thu nhỏ, cạnh dài (px) | 960 | 48.5 | 16.5 | 87.4 |
| thu nhỏ, cạnh dài (px) | 640 | 51.5 | 18.4 | 88.3 |
| thu nhỏ, cạnh dài (px) | 480 | 44.7 | 15.5 | 85.4 |
| thu nhỏ, cạnh dài (px) | 320 | 35.9 | 14.6 | 86.4 |
| xoay (độ) | 5 | 54.4 | 21.4 | 86.4 |
| xoay (độ) | 15 | 55.3 | 20.4 | 87.4 |
| xoay (độ) | 30 | 55.3 | 22.3 | 87.4 |
| xoay (độ) | 45 | 56.3 | 16.5 | 87.4 |

- Cùng mức làm mờ (tính theo cạnh ảnh) nhưng SmartDoc giảm mạnh hơn ảnh tự chụp: tờ giấy chỉ
  chiếm khoảng 12% diện tích khung hình (trung vị; ảnh tự chụp 41%), nên vệt mờ dài hơn nhiều so
  với cạnh giấy. Mờ chuyển động
  6% còn 15.5%, mờ Gauss 1% còn 35.0%.
- Ảnh rất tối (gamma 4) còn 62.1%, ngang Canny + đường bao ở cùng mức (61.2%).
- Nhiễu Poisson nặng (tối đi 32 lần trước khi lấy mẫu) còn 58.3%.
- Nén JPEG, thu nhỏ và xoay gần như không ảnh hưởng.

## Kết quả trên tập test

Số của phiên bản mã hiện tại, tham số chọn trên dev (`--split test`, log trong `results/test/`):

| phương pháp | tự chụp (48 ảnh): đạt | IoU tb | SmartDoc (513 ảnh): đạt | IoU tb | JI |
|---|---:|---:|---:|---:|---:|
| Canny + đường bao | 43.8% | 0.745 | 41.7% | 0.569 | 0.564 |
| Hough | 25.0% | 0.459 | 29.6% | 0.346 | 0.345 |
| **bộ dò của dự án** | **95.8%** | **0.959** | **87.9%** | **0.932** | **0.933** |
| bộ dò + tinh chỉnh dưới pixel | 95.8% | 0.959 | 88.1% | 0.935 | 0.935 |

Khoảng tin cậy 95% theo tờ của bộ dò: 89.6-100% (tự chụp, 12 tờ) và 85.5-89.8% (SmartDoc, 6 tờ);
của Canny + đường bao: 27.1-60.4% và 32.9-51.5%. Hai ảnh tự chụp không đạt là D20_S4 (IoU 0.710) và
D25_S4 (0.539).

Tập test đã được chạy hai lần. Lần đầu, trước khi sửa cách tính độ lớn gradient trong bước khớp lại
cạnh và cách trả điểm số, bộ dò đạt 93.8% (IoU 0.958) và 87.5% (0.931). Lần hai chạy lại toàn bộ sau
khi sửa hai lỗi này; giữa hai lần không chỉnh tham số nào theo kết quả test.

## Cách hoạt động

Ảnh được thu nhỏ còn cạnh dài 640px, lọc trung vị 7 x 7 để xoá nét chữ mảnh. Bộ lọc này giữ mép thẳng dài tốt hơn lọc Gauss cùng cỡ, nhưng vẫn bo tròn góc và có thể xoá mép quá mờ; ảnh hưởng của nó đo ở mục "Bộ lọc trước khi dò". Sau đó làm 3 bước.

**1. Sinh tứ giác ứng viên từ 3 nguồn**, vì mỗi nguồn hỏng ở một kiểu ảnh khác nhau:

- *Theo vùng*: ngưỡng Otsu trên độ sáng, độ "trắng" (sáng mà ít màu, tính trong không gian màu Lab) và độ nhạt màu. Mặt nạ được mở rồi đóng để làm sạch, sau đó tìm đường bao của các vùng lớn.
- *Theo đường bao*: Canny trên ảnh xám và trên kênh độ đậm màu, đóng lại để nối nét đứt, rồi tìm đường bao.
- *Theo đoạn thẳng*: tính hướng gradient bằng Sobel, chia hướng thành 8 nhóm như bước chia hướng của HOG. Mỗi nhóm tách thành các thành phần liên thông. Thành phần nào dài và mảnh là một đoạn thẳng, thành phần dày (mép giấy dính chữ) thì dùng RANSAC tách lấy phần thẳng. Các đoạn bị ngón tay cắt rời được nối lại thành một đường, rồi thử ghép 4 đường thành tứ giác.

Từ mỗi đường bao còn lấy thêm:

- 4 điểm cực (điểm có x+y, x-y lớn nhất và nhỏ nhất, và điểm trên cùng, phải nhất, dưới cùng, trái nhất).
- Các cạnh thẳng tìm bằng RANSAC lặp lại: tìm được một đường thì bỏ các điểm của nó rồi tìm tiếp. Ghép 4 đường thành 2 cặp gần song song, góc là giao điểm. Nhờ vậy góc bị tay che hoặc nằm ngoài khung vẫn dựng lại được từ hai cạnh kề.

**2. Chấm điểm từng ứng viên.** Với mỗi cạnh: dọc theo cạnh có mép thật không (gradient Sobel theo phương vuông góc), và màu Lab hai bên cạnh có khác nhau không (khoảng cách Euclid trên Lab 8 bit của OpenCV). Phía trong của cả 4 cạnh đều là giấy nên phải cùng sắc màu: cạnh nào có phía trong lệch sắc màu (a, b) quá 10 đơn vị so với phía trong các cạnh còn lại thì bị giảm nửa điểm, vì có lẽ cạnh đó đã bám nhầm mép bàn bên ngoài tờ giấy. Điểm của tứ giác dựa vào cạnh yếu thứ hai chứ không phải yếu nhất, vì tay che hay giấy trắng trên nền trắng thường chỉ làm mất một cạnh. Nhân thêm hệ số gần vuông góc và hệ số diện tích. Loại hẳn tứ giác lõm, góc quá nhọn, dài quá 3.5 lần bề rộng, hoặc có từ 3 cạnh nằm dọc mép ảnh (là cái khung).

**3. Tinh chỉnh và chọn.** Sáu ứng viên tốt nhất được khớp lại từng cạnh bằng RANSAC trên các điểm Canny gần cạnh đó, rồi khớp bình phương nhỏ nhất trên các điểm RANSAC giữ lại, góc là giao điểm. Điểm biên được nhận khi năng lượng gradient theo pháp tuyến, cộng trên ba kênh L, a, b (`Σ (∇I_c·n)²`), chiếm phần lớn năng lượng gradient tại đó; cộng bình phương nên hai kênh đổi ngược dấu không triệt tiêu nhau. Điểm số trả về luôn là điểm của đúng tứ giác được trả về. Cuối cùng có luật "ngoài cùng": nếu có tứ giác to hơn ôm trọn cái đang chọn, điểm không kém nhiều, chỉ khác ở cạnh ngắn, và phần thêm vào trông giống giấy (cùng sắc màu, hoặc vẫn có chữ) thì lấy cái to. Chữ được tìm bằng phép đóng rồi lấy ảnh sau phép đóng trừ ảnh gốc. Luật này dành cho hoá đơn bị gấp: không có nó thì máy chỉ bắt được tới nếp gấp. Phép thử "cùng sắc màu" còn đòi phần thêm vào sáng ít nhất 60% phần giữa tờ giấy: mặt bàn gỗ tối gần như không có sắc màu, a, b sát giấy trắng, nên nếu chỉ so sắc màu thì bị tính là giấy.

**4. Tinh chỉnh ở độ phân giải gốc (tuỳ chọn, `src/subpix.py`).** Bộ dò làm việc ở 640 px, nên với ảnh 1920 px mỗi pixel lúc dò bằng 3 pixel ảnh gốc. `refine_edges` lấy mẫu dọc từng cạnh trên ảnh gốc; tại mỗi điểm lấy hồ sơ độ sáng theo pháp tuyến (nội suy song tuyến), tìm đỉnh đạo hàm và nội suy parabol để có vị trí dưới pixel; khớp đường thẳng bằng RANSAC rồi bình phương nhỏ nhất; góc mới là giao điểm hai cạnh kề. `scan` dùng bước này, `detect` thì không.

Kiểm tra tứ giác lồi và kiểm tra "tứ giác này nằm trong tứ giác kia" tự viết bằng tích có hướng.

## Hạn chế còn lại

7/112 ảnh dev tự chụp không đạt:

| ảnh | IoU |
|---|---|
| handwritten/D04_S4 | 0.773 |
| textbook_pages/D23_S4 | 0.846 |
| textbook_pages/D22_S4 | 0.857 |
| textbook_pages/D23_S2 | 0.867 |
| textbook_pages/D21_S3 | 0.872 |
| printed_a4/D32_S1 | 0.882 |
| textbook_pages/D22_S1 | 0.884 |

- **Trang sách mở** (5/7 trường hợp thất bại). Nhãn đặt cạnh trái ở gáy sách (chỉ tính trang
  trên cùng), máy hay bám mép ngoài của cả xấp trang. Trang cong ở gáy nên mép trang không còn
  thẳng.
- **Bóng đổ qua tờ giấy** (D04_S4). Mép bóng tạo một đường rõ cắt ngang tờ giấy, máy lấy đường
  đó làm cạnh dưới nên mất phần dưới tờ giấy.
- **Nền bàn bừa bộn** (SmartDoc nền 5: đạt 6.0%, IoU trung vị 0.804). Dây cáp, bút, cốc đè lên
  mép giấy, tạp chí và tờ giấy khác nằm sát bên; bộ dò thường ghép một cạnh của tờ giấy với mép
  của vật khác. Đây là nền khó nhất của SmartDoc.
- **Giấy trắng trên nền trắng** (SmartDoc nền 4: đạt 86.7%). Mép giấy chỉ còn là một vệt bóng
  mờ; khi vệt này bị mất ở một cạnh thì tứ giác lệch.

Ảnh không có tờ giấy: bộ dò vẫn trả về một tứ giác, bước kiểm tra ảnh ra (`src/quality.py`,
`docs/kiem-tra.md`) mới quyết định có từ chối hay không.

## Test

```
python -m pytest tests/test_detect.py
```

Test `test_real_dev_image` chạy trên một ảnh thật thuộc tập dev (`handwritten/D01_S1`), và tự bỏ qua nếu chưa tải ảnh.

Dùng ảnh tự vẽ có đáp án biết trước: tìm đúng tờ giấy nghiêng, đúng thứ tự góc, góc ngoài khung giữ toạ độ âm, góc bị tay che vẫn dựng lại được từ hai cạnh kề, nhận ảnh xám và ảnh 4 kênh, không sửa ảnh đầu vào, toạ độ theo đúng độ phân giải gốc. Đã thử cố tình làm hỏng bộ dò (ép toạ độ về trong khung, đảo thứ tự góc, quên đổi toạ độ) và test đều báo lỗi.
