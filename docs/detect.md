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
| **bộ dò của dự án** | **93.8%** | **0.969** | **0.67%** | **87.5%** | **0.932** | **0.933** |
| bộ dò + tinh chỉnh dưới pixel | 93.8% | 0.969 | 0.68% | 87.5% | 0.936 | 0.937 |

Lỗi góc tính theo phần trăm đường chéo ảnh. JI là chỉ số Jaccard theo cách chấm của SmartDoc
(IoU sau khi nắn về khung tờ giấy). Hai cách quen thuộc hỏng chủ yếu vì không ra được tứ giác
(Canny + đường bao: 10/112 và 256/2042 ảnh; Hough: 17/112 và 1029/2042) hoặc bắt nhầm mép bàn,
mép bóng.

Theo mức khó (tự chụp) và theo nền (SmartDoc):

| phương pháp | S1 | S2 | S3 | S4 | nền 1 | nền 2 | nền 3 | nền 4 | nền 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canny + đường bao | 60.7 | 28.6 | 75.0 | 39.3 | 30.3 | 81.4 | 99.6 | 0.0 | 0.0 |
| Hough | 17.9 | 17.9 | 25.0 | 21.4 | 21.5 | 27.5 | 56.0 | 0.0 | 0.0 |
| bộ dò của dự án | 92.9 | 96.4 | 96.4 | 89.3 | 100.0 | 99.8 | 100.0 | 85.0 | 6.0 |

Theo nhóm tài liệu (tự chụp): viết tay 96.4%, A4 in 96.4%, hoá đơn 100.0%, trang sách 82.1%.

Thời gian khi chạy một tiến trình (CPU AMD Ryzen 5 5625U): bộ dò của dự án trung bình 289 ms/ảnh
trên ảnh tự chụp và 224 ms/ảnh trên SmartDoc, tinh chỉnh dưới pixel thêm khoảng 6 ms; Canny +
đường bao 3 ms; Hough 8-10 ms.

### Bỏ từng phần

| bỏ phần | tự chụp: đạt | IoU tb | SmartDoc: đạt | IoU tb | nền 4 | nền 5 |
|---|---:|---:|---:|---:|---:|---:|
| (đủ) | 93.8% | 0.969 | 87.5% | 0.932 | 85.0% | 6.0% |
| chỉ nguồn vùng | 74.1% | 0.893 | 44.1% | 0.632 | 89.6% | 8.8% |
| chỉ nguồn đường bao | 92.9% | 0.963 | 88.4% | 0.914 | 94.2% | 0.0% |
| chỉ nguồn đoạn thẳng | 93.8% | 0.947 | 82.9% | 0.849 | 75.2% | 0.5% |
| bỏ khớp lại cạnh | 92.0% | 0.965 | 87.5% | 0.920 | 81.8% | 12.0% |
| bỏ luật đường bao ngoài | 91.1% | 0.960 | 81.9% | 0.913 | 59.9% | 5.1% |
| bỏ khoảng cách màu hai bên cạnh | 92.9% | 0.969 | 81.3% | 0.882 | 51.3% | 2.8% |
| bỏ so sắc màu phía trong | 92.9% | 0.968 | 86.9% | 0.913 | 82.7% | 4.6% |

- Mỗi nguồn ứng viên mạnh ở một kiểu ảnh: nguồn vùng tốt nhất ở giấy trắng trên nền trắng (nền
  4) nhưng kém ở nền có vân; nguồn đường bao dùng riêng đạt cao trên SmartDoc nhưng IoU thấp hơn
  và hỏng hẳn ở nền bừa bộn; ghép cả ba cho IoU trung bình cao nhất trên cả hai bộ.
- Khoảng cách màu hai bên cạnh và luật đường bao ngoài quan trọng nhất ở nền 4: bỏ đi thì tỉ
  lệ đạt ở nền này còn 51-60%.
- So sắc màu phía trong tăng IoU trung bình trên SmartDoc từ 0.913 lên 0.932
  và lỗi góc từ 2.14% xuống 1.34% đường chéo; trên ảnh tự chụp gần như không đổi.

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
Cột ms là thời gian thêm cho mỗi ảnh khi chạy một tiến trình.

| cách | tự chụp: lỗi tv | lỗi tb (ảnh đạt) | tốt hơn | SmartDoc: lỗi tv | lỗi tb (ảnh đạt) | tốt hơn | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| không tinh chỉnh | 0.355 | 0.478 | | 0.174 | 0.201 | | |
| **khớp cạnh** | 0.361 | 0.492 | 41.0% | **0.123** | **0.161** | **85.1%** | 8-10 |
| cornerSubPix | 0.340 | 0.461 | 61.9% | 0.136 | 0.166 | 79.3% | 1 |
| Harris | 0.325 | 0.442 | 64.8% | 0.201 | 0.221 | 39.3% | 1 |

- Trên SmartDoc (ảnh 1920 px, mỗi pixel lúc dò bằng 3 pixel ảnh gốc), khớp cạnh giảm lỗi góc
  trung vị khoảng 30% và cải thiện 85% số ảnh. cornerSubPix đứng sau không xa.
- Trên ảnh tự chụp (1280 px, mỗi pixel lúc dò chỉ bằng 2 pixel ảnh gốc), cả ba cách chỉ đổi lỗi
  góc vài phần trăm. Nhãn tự chụp gán bằng tay nên tự nó có sai số cỡ một hai pixel, ngang với
  mức cải thiện cần đo.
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
| nhiễu Gauss σ | 10 | 51.8 | 20.5 | 94.6 |
| nhiễu Gauss σ | 20 | 45.5 | 22.3 | 89.3 |
| nhiễu Gauss σ | 35 | 42.9 | 17.9 | 83.9 |
| nhiễu Gauss σ | 50 | 36.6 | 17.0 | 79.5 |
| muối tiêu, tỉ lệ | 0.01 | 47.3 | 18.8 | 91.1 |
| muối tiêu, tỉ lệ | 0.03 | 37.5 | 18.8 | 90.2 |
| muối tiêu, tỉ lệ | 0.06 | 32.1 | 17.0 | 89.3 |
| muối tiêu, tỉ lệ | 0.1 | 25.0 | 18.8 | 89.3 |
| Poisson, tối đi k lần | 4 | 40.2 | 18.8 | 89.3 |
| Poisson, tối đi k lần | 8 | 42.0 | 18.8 | 86.6 |
| Poisson, tối đi k lần | 16 | 36.6 | 21.4 | 79.5 |
| Poisson, tối đi k lần | 32 | 31.2 | 16.1 | 76.8 |
| mờ Gauss σ (‰ cạnh dài) | 2 | 49.1 | 52.7 | 89.3 |
| mờ Gauss σ (‰ cạnh dài) | 4 | 47.3 | 57.1 | 86.6 |
| mờ Gauss σ (‰ cạnh dài) | 6 | 12.5 | 14.3 | 87.5 |
| mờ Gauss σ (‰ cạnh dài) | 10 | 0.0 | 0.0 | 76.8 |
| mờ chuyển động (% cạnh dài) | 1 | 34.8 | 28.6 | 84.8 |
| mờ chuyển động (% cạnh dài) | 2 | 0.0 | 0.0 | 80.4 |
| mờ chuyển động (% cạnh dài) | 4 | 0.0 | 0.0 | 70.5 |
| mờ chuyển động (% cạnh dài) | 6 | 0.0 | 0.0 | 62.5 |
| JPEG chất lượng | 50 | 49.1 | 18.8 | 92.0 |
| JPEG chất lượng | 25 | 50.9 | 24.1 | 90.2 |
| JPEG chất lượng | 10 | 46.4 | 20.5 | 83.9 |
| JPEG chất lượng | 5 | 32.1 | 19.6 | 79.5 |
| tối đi, gamma | 1.5 | 47.3 | 23.2 | 92.0 |
| tối đi, gamma | 2.0 | 50.0 | 30.4 | 86.6 |
| tối đi, gamma | 3.0 | 53.6 | 34.8 | 83.9 |
| tối đi, gamma | 4.0 | 45.5 | 36.6 | 77.7 |
| thu nhỏ, cạnh dài (px) | 960 | 50.0 | 21.4 | 92.9 |
| thu nhỏ, cạnh dài (px) | 640 | 50.9 | 20.5 | 93.8 |
| thu nhỏ, cạnh dài (px) | 480 | 46.4 | 32.1 | 92.9 |
| thu nhỏ, cạnh dài (px) | 320 | 45.5 | 38.4 | 92.0 |
| xoay (độ) | 5 | 42.0 | 22.3 | 92.9 |
| xoay (độ) | 15 | 25.0 | 19.6 | 92.9 |
| xoay (độ) | 30 | 22.3 | 27.7 | 92.0 |
| xoay (độ) | 45 | 19.6 | 9.8 | 86.6 |

- Bộ dò của dự án giữ từ 76.8% trở lên ở mọi mức, trừ mờ chuyển động vệt dài 4% và 6% cạnh ảnh
  (70.5% và 62.5%). Thu nhỏ còn 320 px gần như không ảnh hưởng (92.0%) vì bộ dò vốn làm việc ở
  640 px; xoay tới 30 độ cũng vậy.
- Mờ chuyển động là kiểu khó nhất (62.5% ở vệt dài 6% cạnh ảnh): vệt mờ theo phương ngang làm hai
  cạnh giấy vuông góc với hướng chuyển động nhoè thành dải rộng, gradient trên hai cạnh đó yếu đi.
- Nhiễu Gauss, nhiễu Poisson và ảnh tối làm giảm dần (còn 77-80% ở mức nặng nhất) vì lọc trung
  vị 7 x 7 chỉ xoá được nhiễu muối tiêu (còn 89.3% ở mức 10% điểm ảnh hỏng).
- Canny + đường bao sụp về 0 khi ảnh mờ nhiều vì Canny 50/150 không còn ra biên. Hough lại
  khá lên khi mờ nhẹ (20.5% lên 57.1%) vì làm mờ xoá vân nền và chữ, bớt đường thẳng giả.

Tỉ lệ đạt (%) trên SmartDoc (103 ảnh dev, 1 trong 20 khung hình):

| làm xấu | mức | Canny + đường bao | Hough | bộ dò của dự án |
|---|---:|---:|---:|---:|
| ảnh gốc | | 51.5 | 18.4 | 86.4 |
| nhiễu Gauss σ | 10 | 49.5 | 16.5 | 83.5 |
| nhiễu Gauss σ | 20 | 48.5 | 18.4 | 81.5 |
| nhiễu Gauss σ | 35 | 45.6 | 15.5 | 78.6 |
| nhiễu Gauss σ | 50 | 31.1 | 9.7 | 73.8 |
| muối tiêu, tỉ lệ | 0.01 | 49.5 | 17.5 | 87.4 |
| muối tiêu, tỉ lệ | 0.03 | 43.7 | 15.5 | 82.5 |
| muối tiêu, tỉ lệ | 0.06 | 28.2 | 14.6 | 82.5 |
| muối tiêu, tỉ lệ | 0.1 | 21.4 | 10.7 | 83.5 |
| Poisson, tối đi k lần | 4 | 48.5 | 16.5 | 82.5 |
| Poisson, tối đi k lần | 8 | 37.9 | 15.5 | 75.7 |
| Poisson, tối đi k lần | 16 | 26.2 | 8.7 | 72.8 |
| Poisson, tối đi k lần | 32 | 20.4 | 10.7 | 55.3 |
| mờ Gauss σ (‰ cạnh dài) | 2 | 21.4 | 10.7 | 78.6 |
| mờ Gauss σ (‰ cạnh dài) | 4 | 0.0 | 0.0 | 79.6 |
| mờ Gauss σ (‰ cạnh dài) | 6 | 0.0 | 0.0 | 64.1 |
| mờ Gauss σ (‰ cạnh dài) | 10 | 0.0 | 0.0 | 35.0 |
| mờ chuyển động (% cạnh dài) | 1 | 12.6 | 6.8 | 86.4 |
| mờ chuyển động (% cạnh dài) | 2 | 0.0 | 0.0 | 75.7 |
| mờ chuyển động (% cạnh dài) | 4 | 0.0 | 0.0 | 39.8 |
| mờ chuyển động (% cạnh dài) | 6 | 0.0 | 0.0 | 15.5 |
| JPEG chất lượng | 50 | 51.5 | 18.4 | 86.4 |
| JPEG chất lượng | 25 | 50.5 | 19.4 | 86.4 |
| JPEG chất lượng | 10 | 50.5 | 20.4 | 79.6 |
| JPEG chất lượng | 5 | 30.1 | 13.6 | 81.5 |
| tối đi, gamma | 1.5 | 59.2 | 18.4 | 88.3 |
| tối đi, gamma | 2.0 | 62.1 | 19.4 | 86.4 |
| tối đi, gamma | 3.0 | 63.1 | 28.2 | 72.8 |
| tối đi, gamma | 4.0 | 61.2 | 29.1 | 61.2 |
| thu nhỏ, cạnh dài (px) | 960 | 48.5 | 16.5 | 85.4 |
| thu nhỏ, cạnh dài (px) | 640 | 51.5 | 18.4 | 86.4 |
| thu nhỏ, cạnh dài (px) | 480 | 44.7 | 15.5 | 86.4 |
| thu nhỏ, cạnh dài (px) | 320 | 35.9 | 14.6 | 86.4 |
| xoay (độ) | 5 | 54.4 | 21.4 | 87.4 |
| xoay (độ) | 15 | 55.3 | 20.4 | 88.3 |
| xoay (độ) | 30 | 55.3 | 22.3 | 86.4 |
| xoay (độ) | 45 | 56.3 | 16.5 | 87.4 |

- Cùng mức làm mờ (tính theo cạnh ảnh) nhưng SmartDoc giảm mạnh hơn ảnh tự chụp: tờ giấy chỉ
  chiếm khoảng 12% diện tích khung hình (trung vị; ảnh tự chụp 41%), nên vệt mờ dài hơn nhiều so
  với cạnh giấy. Mờ chuyển động
  6% còn 15.5%, mờ Gauss 1% còn 35.0%.
- Ảnh rất tối (gamma 4) còn 61.2%, ngang Canny + đường bao ở cùng mức.
- Nhiễu Poisson nặng (tối đi 32 lần trước khi lấy mẫu) còn 55.3%, tức là ảnh chụp thiếu sáng
  thật nguy hiểm hơn nhiễu Gauss cùng độ lớn.
- Nén JPEG, thu nhỏ và xoay gần như không ảnh hưởng.

## Kết quả trên tập test

Chạy một lần sau khi đã chốt tham số trên dev (`--split test`):

| phương pháp | tự chụp (48 ảnh): đạt | IoU tb | SmartDoc (513 ảnh): đạt | IoU tb | JI |
|---|---:|---:|---:|---:|---:|
| Canny + đường bao | 43.8% | 0.745 | 41.7% | 0.569 | 0.564 |
| Hough | 25.0% | 0.459 | 29.6% | 0.346 | 0.345 |
| **bộ dò của dự án** | **93.8%** | **0.958** | **87.5%** | **0.931** | **0.931** |
| bộ dò + tinh chỉnh dưới pixel | 93.8% | 0.958 | 87.5% | 0.934 | 0.934 |

Tỉ lệ đạt trên test bằng trên dev ở cả hai bộ dữ liệu.

## Cách hoạt động

Ảnh được thu nhỏ còn cạnh dài 640px, lọc trung vị để xoá nét chữ mà vẫn giữ mép giấy. Sau đó làm 3 bước.

**1. Sinh tứ giác ứng viên từ 3 nguồn**, vì mỗi nguồn hỏng ở một kiểu ảnh khác nhau:

- *Theo vùng*: ngưỡng Otsu trên độ sáng, độ "trắng" (sáng mà ít màu, tính trong không gian màu Lab) và độ nhạt màu. Mặt nạ được mở rồi đóng để làm sạch, sau đó tìm đường bao của các vùng lớn.
- *Theo đường bao*: Canny trên ảnh xám và trên kênh độ đậm màu, đóng lại để nối nét đứt, rồi tìm đường bao.
- *Theo đoạn thẳng*: tính hướng gradient bằng Sobel, chia hướng thành 8 nhóm như bước chia hướng của HOG. Mỗi nhóm tách thành các thành phần liên thông. Thành phần nào dài và mảnh là một đoạn thẳng, thành phần dày (mép giấy dính chữ) thì dùng RANSAC tách lấy phần thẳng. Các đoạn bị ngón tay cắt rời được nối lại thành một đường, rồi thử ghép 4 đường thành tứ giác.

Từ mỗi đường bao còn lấy thêm:

- 4 điểm cực (điểm có x+y, x-y lớn nhất và nhỏ nhất, và điểm trên cùng, phải nhất, dưới cùng, trái nhất).
- Các cạnh thẳng tìm bằng RANSAC lặp lại: tìm được một đường thì bỏ các điểm của nó rồi tìm tiếp. Ghép 4 đường thành 2 cặp gần song song, góc là giao điểm. Nhờ vậy góc bị tay che hoặc nằm ngoài khung vẫn dựng lại được từ hai cạnh kề.

**2. Chấm điểm từng ứng viên.** Với mỗi cạnh: dọc theo cạnh có mép thật không (gradient Sobel theo phương vuông góc), và màu Lab hai bên cạnh có khác nhau không. Phía trong của cả 4 cạnh đều là giấy nên phải cùng sắc màu: cạnh nào có phía trong lệch sắc màu (a, b) quá 10 đơn vị so với phía trong các cạnh còn lại thì bị giảm nửa điểm, vì có lẽ cạnh đó đã bám nhầm mép bàn bên ngoài tờ giấy. Điểm của tứ giác dựa vào cạnh yếu thứ hai chứ không phải yếu nhất, vì tay che hay giấy trắng trên nền trắng thường chỉ làm mất một cạnh. Nhân thêm hệ số gần vuông góc và hệ số diện tích. Loại hẳn tứ giác lõm, góc quá nhọn, dài quá 3.5 lần bề rộng, hoặc có từ 3 cạnh nằm dọc mép ảnh (là cái khung).

**3. Tinh chỉnh và chọn.** Sáu ứng viên tốt nhất được khớp lại từng cạnh bằng RANSAC trên các điểm Canny gần cạnh đó, rồi khớp bình phương nhỏ nhất trên các điểm RANSAC giữ lại, góc là giao điểm. Cuối cùng có luật "ngoài cùng": nếu có tứ giác to hơn ôm trọn cái đang chọn, điểm không kém nhiều, chỉ khác ở cạnh ngắn, và phần thêm vào trông giống giấy (cùng sắc màu, hoặc vẫn có chữ) thì lấy cái to. Chữ được tìm bằng phép đóng rồi lấy ảnh sau phép đóng trừ ảnh gốc. Luật này dành cho hoá đơn bị gấp: không có nó thì máy chỉ bắt được tới nếp gấp. Phép thử "cùng sắc màu" còn đòi phần thêm vào sáng ít nhất 60% phần giữa tờ giấy: mặt bàn gỗ tối gần như không có sắc màu, a, b sát giấy trắng, nên nếu chỉ so sắc màu thì bị tính là giấy.

**4. Tinh chỉnh ở độ phân giải gốc (tuỳ chọn, `src/subpix.py`).** Bộ dò làm việc ở 640 px, nên với ảnh 1920 px mỗi pixel lúc dò bằng 3 pixel ảnh gốc. `refine_edges` lấy mẫu dọc từng cạnh trên ảnh gốc; tại mỗi điểm lấy hồ sơ độ sáng theo pháp tuyến (nội suy song tuyến), tìm đỉnh đạo hàm và nội suy parabol để có vị trí dưới pixel; khớp đường thẳng bằng RANSAC rồi bình phương nhỏ nhất; góc mới là giao điểm hai cạnh kề. `scan` dùng bước này, `detect` thì không.

Kiểm tra tứ giác lồi và kiểm tra "tứ giác này nằm trong tứ giác kia" tự viết bằng tích có hướng.

## Hạn chế còn lại

7/112 ảnh dev tự chụp không đạt:

| ảnh | IoU |
|---|---|
| handwritten/D04_S4 | 0.773 |
| textbook_pages/D23_S4 | 0.850 |
| textbook_pages/D22_S4 | 0.857 |
| textbook_pages/D23_S2 | 0.870 |
| textbook_pages/D21_S3 | 0.873 |
| printed_a4/D32_S1 | 0.877 |
| textbook_pages/D22_S1 | 0.884 |

- **Trang sách mở** (5/7 trường hợp thất bại). Nhãn đặt cạnh trái ở gáy sách (chỉ tính trang
  trên cùng), máy hay bám mép ngoài của cả xấp trang. Trang cong ở gáy nên mép trang không còn
  thẳng.
- **Bóng đổ qua tờ giấy** (D04_S4). Mép bóng tạo một đường rõ cắt ngang tờ giấy, máy lấy đường
  đó làm cạnh dưới nên mất phần dưới tờ giấy.
- **Nền bàn bừa bộn** (SmartDoc nền 5: đạt 6.0%, IoU trung bình 0.632). Dây cáp, bút, cốc đè lên
  mép giấy, tạp chí và tờ giấy khác nằm sát bên; bộ dò thường ghép một cạnh của tờ giấy với mép
  của vật khác. Đây là nền khó nhất của SmartDoc.
- **Giấy trắng trên nền trắng** (SmartDoc nền 4: đạt 85.0%). Mép giấy chỉ còn là một vệt bóng
  mờ; khi vệt này bị mất ở một cạnh thì tứ giác lệch.

Ảnh không có tờ giấy: bộ dò vẫn trả về một tứ giác, bước kiểm tra ảnh ra (`src/quality.py`,
`docs/kiem-tra.md`) mới quyết định có từ chối hay không.

## Test

```
python -m pytest tests/test_detect.py
```

Test `test_real_dev_image` chạy trên một ảnh thật thuộc tập dev (`handwritten/D01_S1`), và tự bỏ qua nếu chưa tải ảnh.

Dùng ảnh tự vẽ có đáp án biết trước: tìm đúng tờ giấy nghiêng, đúng thứ tự góc, góc ngoài khung giữ toạ độ âm, góc bị tay che vẫn dựng lại được từ hai cạnh kề, nhận ảnh xám và ảnh 4 kênh, không sửa ảnh đầu vào, toạ độ theo đúng độ phân giải gốc. Đã thử cố tình làm hỏng bộ dò (ép toạ độ về trong khung, đảo thứ tự góc, quên đổi toạ độ) và test đều báo lỗi.
