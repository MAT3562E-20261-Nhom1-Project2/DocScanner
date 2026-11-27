# DocScanner

Biến ảnh chụp một tờ giấy bằng điện thoại thành bản scan: chỉ còn tờ giấy, nhìn thẳng từ trên xuống, nền trắng đều, chữ rõ, đủ sạch để đưa vào OCR.

Pipeline có 3 bước, ghép trong `src/scan.py`:

1. **Dò 4 góc** tờ giấy (`src/detect.py`).
   - Ảnh được thu nhỏ còn cạnh dài 640 px và lọc trung vị.
   - Tứ giác ứng viên được sinh từ 3 nguồn:
     - vùng: ngưỡng Otsu trên các kênh tính từ không gian màu Lab, làm sạch bằng phép mở và đóng;
     - đường bao: Canny trên ảnh xám và trên độ đậm màu;
     - đoạn thẳng: nhóm các điểm có cùng hướng gradient Sobel, rồi dùng RANSAC.
   - Mỗi ứng viên được chấm điểm theo độ mạnh của mép dọc từng cạnh và độ khác màu hai bên cạnh.
   - 6 ứng viên tốt nhất được khớp lại từng cạnh bằng RANSAC và bình phương nhỏ nhất.
2. **Nắn phẳng** (`src/warp.py`): biến đổi phối cảnh từ 4 góc, nội suy bậc ba. Kích thước ảnh ra theo tỉ lệ rộng/cao thật của tờ giấy, khôi phục bằng phương pháp của Zhang & He với tiêu cự mặc định 0.75 lần cạnh dài ảnh.
3. **Làm sạch** (`src/enhance.py`), hai chế độ:
   - `normalize` (mặc định): ước lượng nền bằng phép đóng và lọc Gauss, chia ảnh cho nền để khử bóng và ám màu, giữ màu;
   - `adaptive`: ngưỡng Gauss cục bộ, ra ảnh đen trắng.

## Thành viên

| Thành viên | Mã sinh viên | Phần việc | Code và tài liệu của phần |
|---|---|---|---|
| Phạm Minh Cương (nhóm trưởng) | 23001840 | Làm sạch ảnh | `src/enhance.py`, `scripts/enhance_all.py`, `tests/test_enhance.py`, `docs/enhance.md` |
| Nguyễn Mai Hoàng Anh | 23001824 | Nắn phẳng | `src/warp.py`, `scripts/warp_all.py`, `tests/test_warp.py`, `docs/warp.md` |
| Doãn Sơn Hoàng | 22001584 | Dò góc | `src/detect.py`, `tests/test_detect.py`, `docs/detect.md` |

## Cài đặt

```bash
git clone https://github.com/MAT3562E-20261-Nhom1-Project2/DocScanner.git
cd DocScanner
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gồm numpy, opencv-python, flask, pytest và huggingface_hub (để tải bộ dữ liệu).

## Tải dữ liệu

Bộ dữ liệu (160 ảnh tự chụp kèm nhãn 4 góc gán thủ công, chia sẵn dev/test) được tải lên Hugging Face Hub:

https://huggingface.co/datasets/Prj2-DocScanner/DocScanner

Lệnh sau tải bộ dữ liệu rồi dựng thư mục `data/` (ảnh `data/raw/`, nhãn `data/annotations/`, cách chia `data/split.json`).

```bash
python scripts/download_data.py
```

Bộ dữ liệu được chia thành `dev 112 ảnh, test 48 ảnh, tổng 160 ảnh`.

Cách tải bộ dữ liệu với thư viện `datasets`:

```python
from datasets import load_dataset

dev = load_dataset("Prj2-DocScanner/DocScanner", split="dev")
dev[0]["image"], dev[0]["corners"]     # ảnh PIL và 4 góc [x, y]
```

Bộ dữ liệu gồm 40 tờ thuộc 4 nhóm (viết tay, hoá đơn, trang sách, A4 in), mỗi nhóm 10 tờ. Mỗi tờ chụp ở 4 mức khó:

| mức | điều kiện chụp |
|---|---|
| S1 | gần, thẳng |
| S2 | xoay nghiêng mạnh |
| S3 | chụp xa, tờ giấy nhỏ trong khung |
| S4 | bóng đổ, thiếu sáng, nền có vật khác |

Tập dev có 28 tờ (112 ảnh), tập test có 12 tờ (48 ảnh). Mô tả chi tiết và định dạng nhãn trong `docs/du-lieu.md`.

## Chạy dự án

Chạy từ thư mục gốc của repo.

```python
import cv2
from src.scan import scan

out = scan(cv2.imread("anh.jpg"))              # method="adaptive" để ra ảnh đen trắng
if out["corners"] is None:
    print("Không thấy tờ giấy")
else:
    cv2.imwrite("scan.jpg", out["enhanced"])   # out["warped"] là ảnh đã nắn, chưa làm sạch
```

Hoặc có thể gọi riêng từng bước:

```python
from src.detect import detect
from src.warp import warp
from src.enhance import enhance

corners = detect(bgr)                       # (4, 2): trên-trái, trên-phải, dưới-phải, dưới-trái; None nếu không thấy
flat = warp(bgr, corners)                   # tỉ lệ thật theo Zhang & He; method="naive" để so sánh
clean = enhance(flat)                       # "normalize": ảnh màu cùng kích thước, đã khử bóng
binary = enhance(flat, method="adaptive")   # ảnh một kênh, chỉ 0 và 255
```

- `detect` nhận ảnh BGR, ảnh xám hoặc ảnh 4 kênh. Toạ độ tính theo ảnh gốc và có thể âm hoặc vượt khung khi tờ giấy bị cắt mất góc.
- `detect` chỉ trả về `None` khi không dựng được tứ giác hợp lệ nào. Ảnh không có tờ giấy vẫn có thể nhận về một tứ giác.
- `warp` chưa xoay ảnh về chiều đọc: giấy nằm ngang thì ảnh ra nằm ngang.

### Web

```bash
python web/backend/app.py                   # rồi mở http://localhost:5000
```

Trang web cho chọn hoặc kéo thả ảnh JPG, PNG (tối đa 20 MB), chọn **Giữ màu** (`normalize`) hoặc **Đen trắng** (`adaptive`), bấm **Scan**, xem ảnh gốc cạnh kết quả và bấm **Tải về**.

API: `POST /api/scan` với form `file` (ảnh) và `method`, trả về ảnh JPEG. Lỗi trả về JSON `{"error": ...}`:

- 400: thiếu file, file không đọc được, hoặc `method` sai;
- 413: ảnh quá 20 MB;
- 422: không tìm thấy tờ giấy.

Hoặc bằng Docker, image chạy gunicorn với 2 worker:

```bash
docker build -t docscanner .
docker run --rm -p 5000:5000 docscanner
```

Chi tiết trong `web/README.md`.

## Tổ chức thư mục

```
docscanner/
├── src/                       pipeline
│   ├── detect.py              dò 4 góc
│   ├── warp.py                nắn phẳng
│   ├── enhance.py             làm sạch
│   └── scan.py                ghép 3 bước
├── scripts/                   công cụ chạy tay
│   ├── run_all.py             chạy một bộ dò trên cả tập, ghi json dự đoán
│   ├── eval.py                chấm dự đoán so với nhãn
│   ├── warp_all.py            nắn cả tập, đo sai số tỉ lệ
│   ├── enhance_all.py         so sánh hai cách làm sạch
│   ├── download_data.py       tải bộ dữ liệu từ Hugging Face, dựng data/
│   ├── make_split.py          chia dev/test theo tài liệu
│   └── annotate.py            gán nhãn 4 góc bằng tay (cửa sổ OpenCV)
├── tests/                     test_detect.py, test_warp.py, test_enhance.py, test_download_data.py
├── web/
│   ├── backend/app.py         Flask: GET / và POST /api/scan
│   ├── frontend/index.html    một trang HTML + JS, không cần build
│   └── README.md
├── data/                      do scripts/download_data.py tạo, không commit
│   ├── raw/<nhom>/D<id>_S<muc>.jpg           ảnh
│   ├── annotations/<nhom>/D<id>_S<muc>.json  nhãn 4 góc gán tay
│   └── split.json                            chia dev/test, seed 67
├── docs/                      tài liệu từng phần
├── outputs/                   kết quả các kịch bản thực nghiệm, không commit
├── Dockerfile                 image cho ứng dụng web
└── requirements.txt
```

Ví dụ: `data/raw/receipts/D11_S3.jpg` là tờ hoá đơn D11 chụp ở mức khó S3, nhãn của nó là `data/annotations/receipts/D11_S3.json`.

## Kịch bản thực nghiệm

Mọi kịch bản chạy trên tập dev (112 ảnh) và ghi kết quả vào `outputs/`. Các số dưới đây đo trên CPU AMD Ryzen 5 5625U.

### 1. Dò góc

Chạy bộ dò trên từng ảnh rồi so tứ giác dự đoán với nhãn. Một ảnh **đạt** khi IoU >= 0.90.

```bash
python scripts/run_all.py --detector src.detect:detect --out outputs/preds/<ten>
python scripts/eval.py outputs/preds/<ten> --split dev          # thêm --csv <file> để ghi từng ảnh
```

- `run_all.py` ghi `outputs/preds/<ten>/<nhom>/<anh>.json`: 4 góc và thời gian xử lý. Bộ dò nào có chữ ký `detect(bgr)` cũng dùng được, chỉ cần đổi `--detector`.
- `eval.py` in IoU, lỗi góc tính theo phần trăm đường chéo ảnh, tỉ lệ đạt và thời gian, tách theo nhóm tài liệu và theo mức khó, kèm 10 ảnh tệ nhất.

| | |
|---|---|
| đạt (IoU >= 0.90) | 92.9% (104/112) |
| IoU trung bình / trung vị | 0.966 / 0.981 |
| lỗi góc trung bình | 0.71% đường chéo |
| IoU thấp nhất | 0.659 |
| thời gian | trung bình 325 ms và 358 ms/ảnh ở hai lần chạy, chậm nhất 622–892 ms |

| mức | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| đạt | 92.9% | 96.4% | 96.4% | 85.7% |

| nhóm | viết tay | A4 in | hoá đơn | trang sách |
|---|---|---|---|---|
| đạt | 96.4% | 92.9% | 100.0% | 82.1% |

### 2. Nắn phẳng

So hai cách tính kích thước ảnh ra: tỉ lệ thật theo Zhang & He và lấy trung bình hai cạnh đối diện. Mỗi cách được thử với hai nguồn góc: góc nhãn, để đo riêng bước nắn và góc bộ dò, để đo cả pipeline.

```bash
python scripts/warp_all.py                                      # góc nhãn
python scripts/warp_all.py --corners outputs/preds/<ten>        # góc bộ dò
```

Có hai thước đo:

- sai số tỉ lệ trên nhóm A4 in, so với tỉ lệ thật √2 = 1.414;
- hệ số biến thiên (CV) của tỉ lệ giữa các ảnh cùng một tờ, tính trên cả 4 nhóm.

Ảnh đã nắn ghi vào `outputs/scans/`. Thêm `--csv <file>` để ghi tỉ lệ từng ảnh.

| góc dùng để nắn | cách tính | sai số A4 trung bình | ở S2 (nghiêng mạnh) | CV trong tài liệu |
|---|---|---|---|---|
| nhãn | trung bình hai cạnh | 4.31% | 13.7% | 5.17% |
| nhãn | **Zhang & He** | **0.69%** | **0.7%** | **2.11%** |
| bộ dò | trung bình hai cạnh | 5.50% | 13.6% | 5.86% |
| bộ dò | **Zhang & He** | **1.95%** (trung vị 0.49%) | **1.1%** | **3.39%** |

### 3. Làm sạch

So `normalize` với `adaptive` trên ảnh đã nắn từ góc nhãn, để không lẫn lỗi của bộ dò.

```bash
python scripts/enhance_all.py              # 16 ảnh mẫu: 4 nhóm x 4 mức khó
python scripts/enhance_all.py --all-dev    # đủ 112 ảnh dev
```

- Ảnh sạch ghi vào `outputs/enhanced/{normalize,adaptive}/`.
- Script in thời gian trung vị của từng cách. Thêm `--csv <file>` để ghi thời gian từng ảnh.

Thời gian trung vị trên 112 ảnh dev: `normalize` 47 ms/ảnh, `adaptive` 5 ms/ảnh. Ảnh đã nắn có trung vị 0.63 MP. Chất lượng mới được đánh giá bằng mắt trên 16 ảnh mẫu, chưa đo bằng OCR:

- `normalize` giữ được mực màu, nét mờ và hình in;
- `adaptive` hợp với trang chữ thuần khi cần bản đen trắng, nhưng làm hình in thành mảng đen trắng và có thể đứt nét mờ.

### 4. Kiểm thử tự động

```bash
python -m pytest -q
```

Kết quả: 82 trường hợp, tất cả đều qua.

- Phần lớn dùng ảnh tổng hợp có đáp án biết trước. Các bài này kiểm tra:
  - thứ tự góc;
  - góc ngoài khung;
  - góc bị che;
  - tỉ lệ khi nắn;
  - khử bóng mà vẫn giữ nét mờ;
  - không sửa ảnh đầu vào;
  - báo lỗi khi đầu vào sai.
- Hai trường hợp kiểm tra `download_data.py` dựng đúng `data/` từ bố cục của bộ dữ liệu trên Hub, dùng dữ liệu giả, không cần mạng.
- Một trường hợp dò góc trên ảnh thật thuộc tập dev. Bài này tự bỏ qua nếu chưa tải dữ liệu.

### Tập test

Tập test (12 tờ, 48 ảnh) chỉ chạy một lần ở lần đo cuối, bằng `--split test` cho `run_all.py`, `eval.py` và `warp_all.py`. Không chỉnh tham số theo điểm test. `make_split.py` từ chối ghi đè `split.json` đã có nếu không thêm `--force`.

Bảng đầy đủ và các trường hợp thất bại nằm trong `docs/detect.md`, `docs/warp.md` và `docs/enhance.md`.

## Hạn chế

- **Trang sách mở**: nhóm có tỉ lệ đạt thấp nhất. Bộ dò hay bám mép ngoài của cả xấp trang phía gáy và trang cong ở gáy nên mép không còn thẳng.
- **Mép nền mạnh và bóng đổ**: mép bàn hoặc mép bóng đổ thẳng và rõ có thể bị lấy làm cạnh giấy (hai trường hợp thất bại nặng nhất, đều ở S4).
- **Không nhận ra ảnh không có giấy**: điểm tin cậy của bộ dò trên ảnh không có giấy chồng lên khoảng điểm của ảnh có giấy, nên chưa có ngưỡng để từ chối.
- Chưa xoay ảnh về chiều đọc.
- Nắn từ 4 góc không làm phẳng được giấy cong.
- Làm sạch không xoá được vật đè lên giấy và không khôi phục được chữ đã nhoè hay cháy sáng.

## Tài liệu

- `docs/du-lieu.md`: bộ dữ liệu, mức khó, định dạng nhãn, chia tập.
- `docs/detect.md`: các bước dò góc, kết quả, các trường hợp thất bại.
- `docs/warp.md`: cách tính tỉ lệ thật của tờ giấy, chọn tiêu cự.
- `docs/enhance.md`: hai cách làm sạch, so sánh trên đủ 4 nhóm tài liệu.
- `web/README.md`: chạy và cấu trúc ứng dụng web.

## Trích dẫn

Cách tính tỉ lệ khi nắn phẳng:

> Z. Zhang, L. He. Whiteboard scanning and image enhancement. Digital Signal Processing 17(2), 2007.
