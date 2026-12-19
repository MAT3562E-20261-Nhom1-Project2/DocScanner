# DocScanner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAT3562E-20261-Nhom1-Project2/DocScanner/blob/main/DocScanner.ipynb)

Biến ảnh chụp một tờ giấy bằng điện thoại thành bản scan: chỉ còn tờ giấy, nhìn thẳng từ trên xuống, đúng chiều đọc, nền trắng đều, chữ rõ, đủ sạch để đưa vào OCR.

Dự án gồm:

- pipeline xử lý ảnh trong `src/`, dùng trong Python bằng một lệnh `scan(...)`;
- công cụ dòng lệnh quét cả thư mục ảnh ra PDF (`scripts/scan_folder.py`);
- ứng dụng web quét tài liệu bằng camera điện thoại (`web/`);
- các kịch bản thực nghiệm trên hai bộ dữ liệu (`scripts/`) và notebook `DocScanner.ipynb` chạy lại chúng, mở được trên Google Colab.

Pipeline ghép trong `src/scan.py`:

1. **Dò 4 góc** tờ giấy (`src/detect.py`).
   - Ảnh được thu nhỏ còn cạnh dài 640 px và lọc trung vị.
   - Tứ giác ứng viên được sinh từ 3 nguồn:
     - vùng: ngưỡng Otsu trên các kênh tính từ không gian màu Lab, làm sạch bằng phép mở và đóng;
     - đường bao: Canny trên ảnh xám và trên độ đậm màu;
     - đoạn thẳng: nhóm các điểm có cùng hướng gradient Sobel, rồi dùng RANSAC.
   - Mỗi ứng viên được chấm điểm theo độ mạnh của mép dọc từng cạnh, độ khác màu hai bên cạnh và độ đồng màu của phía trong các cạnh.
   - 6 ứng viên tốt nhất được khớp lại từng cạnh bằng RANSAC và bình phương nhỏ nhất.
   - Tuỳ chọn: khớp lại cạnh ở độ phân giải gốc với độ chính xác dưới pixel (`src/subpix.py`).
2. **Nắn phẳng** (`src/warp.py`): biến đổi phối cảnh từ 4 góc, nội suy bậc ba. Kích thước ảnh ra theo tỉ lệ rộng/cao thật của tờ giấy, khôi phục bằng phương pháp của Zhang & He với tiêu cự mặc định 0.75 lần cạnh dài ảnh. Tuỳ chọn khớp tỉ lệ về khổ giấy chuẩn (`src/papersize.py`).
3. **Xoay về chiều đọc** (`src/orient.py`): hồ sơ chiếu cho biết dòng chữ ngang hay dọc, HOG + SVM tuyến tính cho biết chữ xuôi hay ngược.
4. **Làm sạch** (`src/enhance.py`):
   - `normalize` (mặc định): ước lượng nền bằng phép đóng và lọc Gauss, chia ảnh cho nền để khử bóng và ám màu, giữ màu;
   - `adaptive`: ngưỡng Gauss cục bộ, ra ảnh đen trắng;
   - `auto`: giữ màu nếu trang có mực màu hoặc hình in, không thì ra ảnh xám đã khử nền;
   - và các cách để so sánh: Otsu, Sauvola, CLAHE, ảnh xám.
5. **Kiểm tra ảnh ra** (`src/quality.py`): hồi quy logistic quyết định ảnh có tờ giấy hay không, phương sai Laplacian phát hiện ảnh mờ; mỗi ảnh nhận trạng thái `ok`, `warn` hoặc `reject`.

## Kết quả chính

Trên tập test, chạy một lần sau khi đã chốt mọi tham số trên tập dev (chi tiết ở mục "Kịch bản thực nghiệm"):

- **Dò góc**: 93.8% ảnh tự chụp và 87.5% ảnh SmartDoc đạt IoU >= 0.90 với nhãn, so với 43.8% và 41.7% của cách Canny + đường bao lớn nhất. Tỉ lệ đạt trên test bằng trên dev ở cả hai bộ dữ liệu.
- **Kiểm tra ảnh ra**: ROC AUC 0.999; 98.4% ảnh không có giấy bị từ chối, 1.3% ảnh có giấy bị từ chối nhầm.

Trên tập dev:

- **Nắn phẳng**: sai số tỉ lệ A4 0.69% khi tính tỉ lệ theo Zhang & He, so với 4.31% khi lấy trung bình hai cạnh.
- **Xoay chiều đọc**: HOG + SVM đúng 94.2% trên 112 ảnh x 4 hướng, Tesseract OSD 59.2%.
- **OCR**: tỉ lệ lỗi ký tự của Tesseract giảm từ 55.9% trên ảnh chụp gốc xuống 11.3% sau khi nắn và làm sạch (19.4% khi dùng cả pipeline, góc từ bộ dò).

## Cuối kỳ so với giữa kỳ

Bản giữa kỳ có pipeline ba bước (dò góc, nắn phẳng, làm sạch), bộ dữ liệu tự chụp và một trang web tải ảnh lên. Bản cuối kỳ cải tiến bộ dò góc, thêm hai bước mới vào pipeline (xoay về chiều đọc, kiểm tra ảnh ra), thêm phương pháp đối chứng, bộ dữ liệu thứ hai, cách đánh giá bằng OCR và chạy tập test.

| | Giữa kỳ | Cuối kỳ |
|---|---|---|
| Các bước của pipeline | dò góc, nắn phẳng, làm sạch | thêm tinh chỉnh góc dưới pixel, khớp khổ giấy, xoay về chiều đọc, kiểm tra ảnh ra |
| Bộ dữ liệu | 160 ảnh tự chụp | thêm SmartDoc 2015: 2555 ảnh, 30 tờ, 5 nền |
| Dò góc, tập dev tự chụp | đạt 92.9% (104/112), IoU trung bình 0.966 | đạt 93.8% (105/112), IoU trung bình 0.969 |
| Phương pháp đối chứng cho dò góc | chưa có | Canny + đường bao lớn nhất (50.9%), Hough + 2 cặp đường thẳng (20.5%); thí nghiệm bỏ từng phần của bộ dò |
| Thử độ bền | chưa có | 9 kiểu làm xấu ảnh x 4 mức, trên cả hai bộ dữ liệu |
| Nắn phẳng | tỉ lệ theo Zhang & He, sai số A4 0.69% | giữ nguyên; thêm khớp về khổ giấy chuẩn và đo độ méo bằng ghép điểm ORB/SIFT + RANSAC |
| Làm sạch | 2 cách (`normalize`, `adaptive`), so bằng mắt | 10 cách và chế độ `auto`, so bằng tỉ lệ lỗi ký tự của Tesseract: 55.9% trên ảnh chụp gốc, 11.3% sau khi nắn và làm sạch |
| Xoay về chiều đọc | chưa có | HOG + SVM đúng 94.2% (Tesseract OSD 59.2%) |
| Kiểm tra ảnh ra | chưa có | từ chối ảnh không có giấy (ROC AUC 0.999 trên tập test), cảnh báo ảnh mờ |
| Tập test | chưa chạy | chạy một lần sau khi chốt tham số; tỉ lệ đạt của bộ dò bằng trên dev |
| Công cụ dòng lệnh | chưa có | quét cả thư mục ảnh, gộp thành một PDF, ghi nhật ký và danh sách ảnh cần xem lại |
| Ứng dụng web | một trang tải ảnh lên, API `POST /api/scan` | app quét trên điện thoại: chụp nhiều trang bằng camera, kéo chỉnh góc, đổi bộ lọc, xuất PDF/JPG/ZIP, lưu trong trình duyệt; thêm API `detect`, `warp`, `enhance` |
| Kiểm thử tự động | 82 trường hợp | 137 trường hợp, thêm phần mới và các API web |
| Notebook | chép mã vào từng ô | gọi thẳng `src/` và `scripts/`, chạy được trên Google Colab |

Các sửa đổi trong phần mã đã có từ giữa kỳ:

- **Dò góc** (`src/detect.py`): thêm hai luật vào cách chấm ứng viên. Phía trong của 4 cạnh phải cùng sắc màu, cạnh nào lệch hẳn thì bị hạ điểm vì nhiều khả năng là mép bàn. Phần nới ra theo luật đường bao ngoài phải sáng ít nhất 60% so với giữa tờ giấy, để không nới ra mặt bàn tối. Ảnh D32_S4, trước đây lấy mép bàn làm cạnh giấy (IoU 0.659), nay đạt IoU 0.98.
- **Chấm điểm** (`scripts/eval.py`): IoU giữa hai tứ giác tính bằng phép cắt đa giác Sutherland–Hodgman thay cho `cv2.intersectConvexConvex`, vì hàm này cho kết quả sai khi hai tứ giác có cạnh trùng nhau. Các số đã báo không đổi.
- **Nắn phẳng** (`src/warp.py`): thêm tham số `ratio` để nắn theo tỉ lệ của khổ giấy chuẩn.
- **Làm sạch** (`src/enhance.py`): `normalize` giữ nguyên; thêm Otsu, Sauvola, CLAHE, ảnh xám đã khử nền, các cách kết hợp, xoá đốm nhỏ và chế độ `auto`.
- **Pipeline** (`src/scan.py`): thêm các tuỳ chọn `orient`, `snap`, `paper` và `dpi`, `check`; tinh chỉnh dưới pixel bật mặc định.
- **Công cụ gán nhãn** (`scripts/annotate.py`): thêm gán chiều đọc và cửa sổ xem trước ảnh đã nắn.

## Thành viên

| Thành viên | Mã sinh viên | Đợt 1 (giữa kỳ) | Đợt 2 (cuối kỳ) |
|---|---|---|---|
| Phạm Minh Cương (nhóm trưởng) | 23001840 | Chuẩn bị dữ liệu; khối làm sạch ảnh, so sánh hai cách làm sạch | Bộ dữ liệu SmartDoc 2015, văn bản chuẩn cho OCR; các cách làm sạch mới và chế độ `auto`; đo bằng OCR; kiểm tra ảnh ra; quét cả thư mục ra PDF |
| Nguyễn Mai Hoàng Anh | 23001824 | Khối nắn phẳng, đánh giá độ méo tỉ lệ; ứng dụng web | Tinh chỉnh góc dưới pixel; khớp khổ giấy; đo chất lượng nắn bằng ghép điểm ORB/SIFT; xoay về chiều đọc; ứng dụng web quét tài liệu |
| Doãn Sơn Hoàng | 22001584 | Khối dò góc; công cụ gán nhãn, chia tập và chấm điểm | Cải tiến bộ dò góc; hai phương pháp đối chứng và thí nghiệm bỏ từng phần; thử độ bền; nhãn chiều đọc; đánh giá trên tập test |

Code và tài liệu, đợt 1 (giữa kỳ):

- **Phạm Minh Cương**: `src/enhance.py` (`normalize`, `adaptive`), `scripts/enhance_all.py`, `scripts/download_data.py`, `tests/test_enhance.py`, `tests/test_download_data.py`, `docs/enhance.md`, `docs/du-lieu.md`.
- **Nguyễn Mai Hoàng Anh**: `src/warp.py`, `scripts/warp_all.py`, `web/` (trang tải ảnh lên), `Dockerfile`, `tests/test_warp.py`, `docs/warp.md`.
- **Doãn Sơn Hoàng**: `src/detect.py`, `scripts/annotate.py`, `scripts/make_split.py`, `scripts/run_all.py`, `scripts/eval.py`, `tests/test_detect.py`, `docs/detect.md`.
- **Chung**: `src/scan.py`, `README.md`.

Code và tài liệu, đợt 2 (cuối kỳ):

- **Phạm Minh Cương**: `scripts/download_smartdoc.py`, `src/enhance.py` (các cách mới, `auto`), `scripts/ocr_eval.py`, `scripts/tess.py`, `labels/ocr_reference.json`, `src/quality.py`, `scripts/train_quality.py`, `scripts/scan_folder.py`, `docs/kiem-tra.md`.
- **Nguyễn Mai Hoàng Anh**: `src/subpix.py`, `scripts/refine_eval.py`, `src/papersize.py`, `scripts/papersize_eval.py`, `scripts/warp_quality.py`, `src/orient.py`, `scripts/train_orient.py`, `scripts/orient_eval.py`, `web/` (ứng dụng quét), `tests/test_web.py`.
- **Doãn Sơn Hoàng**: `src/detect.py` (hai luật mới), `src/baselines.py`, `scripts/compare_detectors.py`, `scripts/robustness.py`, `scripts/eval.py` (cách tính IoU), `scripts/annotate.py` (gán chiều đọc), `labels/orientation_selfcap.json`.
- **Chung**: `src/scan.py`, `scripts/common.py`, `tests/test_extras.py`, `DocScanner.ipynb`, `docs/`, `README.md`.

## Cài đặt

```bash
git clone https://github.com/MAT3562E-20261-Nhom1-Project2/DocScanner.git
cd DocScanner
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gồm numpy, opencv-python, pillow (ghi PDF), scikit-learn (huấn luyện bộ phân loại), flask, pytest và huggingface_hub (tải bộ dữ liệu).

Đo OCR (`scripts/ocr_eval.py`) cần thêm Tesseract cài riêng (Windows: `winget install UB-Mannheim.TesseractOCR`; Ubuntu, Colab: `apt-get install tesseract-ocr`). Dữ liệu ngôn ngữ eng, vie, osd tự tải về `outputs/tessdata` ở lần dùng đầu, xem `scripts/tess.py`.

## Tải dữ liệu

Bộ dữ liệu (160 ảnh tự chụp kèm nhãn 4 góc gán thủ công, chia sẵn dev/test) được tải lên Hugging Face Hub:

https://huggingface.co/datasets/Prj2-DocScanner/DocScanner

Lệnh sau tải bộ dữ liệu rồi dựng thư mục `data/` (ảnh `data/raw/`, nhãn `data/annotations/`, cách chia `data/split.json`).

```bash
python scripts/download_data.py
```

Bộ dữ liệu được chia thành `dev 112 ảnh, test 48 ảnh, tổng 160 ảnh`.

Cũng có thể đọc thẳng bằng thư viện `datasets` (cài riêng, `pip install datasets`):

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

### SmartDoc 2015

Để có tập đánh giá lớn hơn và nền khó hơn, dự án dùng thêm bộ dữ liệu công khai SmartDoc 2015 - Challenge 1 (Burie et al., ICDAR 2015, CC BY 4.0): 30 tờ A4 in quay video trên 5 nền, nhãn 4 góc cho từng khung hình. Lấy 1 trong 10 khung hình, được 2555 ảnh 1920 x 1080; chia theo tài liệu: dev 24 tờ (2042 ảnh), test 6 tờ (513 ảnh).

```bash
python scripts/download_smartdoc.py        # dựng data/smartdoc/ (khoảng 1.4 GB tải về)
```

Các script đánh giá nhận `--data selfcap` (mặc định) hoặc `--data smartdoc`. Chi tiết trong `docs/du-lieu.md`.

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

# Đủ các bước: xoay chiều đọc, khớp khổ A4 ở 300 dpi, kiểm tra ảnh ra
out = scan(cv2.imread("anh.jpg"), method="auto", orient=True, paper="A4", dpi=300, check=True)
out["rotation"], out["paper"], out["check"]["status"], out["check"]["reasons"]
```

Mặc định `scan` chạy dò (kèm khớp lại cạnh ở độ phân giải gốc, tắt bằng `subpix=False`), nắn, làm sạch. Các bước thêm bật bằng tham số: `orient`, `snap` (khớp tỉ lệ khổ giấy), `paper` và `dpi`, `check`.

Hoặc có thể gọi riêng từng bước:

```python
from src.detect import detect
from src.warp import warp
from src.orient import orientation, rotate
from src.enhance import enhance
from src.quality import check

corners = detect(bgr)                       # (4, 2): trên-trái, trên-phải, dưới-phải, dưới-trái; None nếu không thấy
flat = warp(bgr, corners)                   # tỉ lệ thật theo Zhang & He; method="naive" để so sánh
flat = rotate(flat, orientation(flat))      # xoay về chiều đọc
clean = enhance(flat)                       # "normalize": ảnh màu cùng kích thước, đã khử bóng
binary = enhance(flat, method="adaptive")   # ảnh một kênh, chỉ 0 và 255
```

- `detect` nhận ảnh BGR, ảnh xám hoặc ảnh 4 kênh. Toạ độ tính theo ảnh gốc và có thể âm hoặc vượt khung khi tờ giấy bị cắt mất góc.
- `detect` chỉ trả về `None` khi không dựng được tứ giác hợp lệ nào. Ảnh không có tờ giấy vẫn có thể nhận về một tứ giác; bước kiểm tra (`check=True`) mới quyết định có từ chối hay không.

### Quét cả thư mục

```bash
python scripts/scan_folder.py anh/ --out ket_qua/ --method auto --paper A4 --pdf tai_lieu.pdf --workers 4
```

Mỗi ảnh ra một file PNG (giữ cấu trúc thư mục con), kèm `log.csv` (trạng thái, lý do, góc, góc xoay, thời gian), `can_xem_lai.txt` (ảnh cảnh báo hoặc bị từ chối) và một PDF nhiều trang. Chi tiết trong `docs/kiem-tra.md`.

### Web

```bash
python web/backend/app.py                          # rồi mở http://localhost:5000
python web/backend/app.py --host 0.0.0.0 --https   # mở từ điện thoại cùng mạng (cần gói cryptography)
```

Ứng dụng web dùng như một app quét tài liệu trên điện thoại hoặc máy tính:

- chụp liên tiếp nhiều trang bằng camera trong trang (khung giấy được dò và vẽ trực tiếp trên hình camera, có chế độ tự chụp khi khung đứng yên), hoặc chọn một hay nhiều ảnh có sẵn, kéo thả, dán ảnh;
- mỗi trang tự được dò góc, nắn phẳng, xoay về chiều đọc, làm sạch; trang có cảnh báo của bước kiểm tra (không nhận ra tờ giấy, góc ngoài khung, ảnh mờ) được đánh dấu;
- chỉnh từng trang: kéo 4 góc hoặc 4 cạnh có kính lúp, xoay, đổi bộ lọc (Tự động, Gốc, Màu, Xám, Đen trắng), xoá có hoàn tác, kéo để đổi thứ tự trang;
- xuất PDF nhiều trang (khổ theo ảnh, A4 hoặc Letter), ảnh JPG hoặc ZIP, chia sẻ sang ứng dụng khác;
- tài liệu lưu trong trình duyệt (IndexedDB), mở lại trang vẫn còn.

Trình duyệt chỉ cho dùng camera trên `localhost` hoặc HTTPS; mở qua `http://` từ máy khác thì nút chụp mở ứng dụng camera của điện thoại.

API (ảnh gửi trong trường form `file`, tối đa 20 MB; lỗi trả JSON `{"error": ...}` với mã 400, 413 hoặc 422):

- `POST /api/detect`: 4 góc tờ giấy và kết quả bước kiểm tra, dạng JSON;
- `POST /api/warp`: nắn theo `corners` gửi kèm (hoặc tự dò), xoay chiều đọc, trả ảnh đã nắn;
- `POST /api/enhance`: làm sạch ảnh đã nắn theo `method`;
- `POST /api/scan`: cả pipeline trong một lần gọi.

Hoặc bằng Docker, image chạy gunicorn với 2 worker, mỗi worker 4 luồng:

```bash
docker build -t docscanner .
docker run --rm -p 5000:5000 docscanner
```

Chi tiết trong `web/README.md`.

## Notebook

`DocScanner.ipynb` đi qua từng khối của pipeline, mỗi khối gồm hình minh hoạ trên vài ảnh rồi chạy lại thực nghiệm trên tập dev của hai bộ dữ liệu:

- tải dữ liệu, thống kê và ảnh mẫu;
- các nguồn ứng viên của bộ dò, so với hai phương pháp đối chứng, bỏ từng phần, các ảnh chưa đạt;
- tinh chỉnh góc dưới pixel, thử độ bền (biểu đồ 9 kiểu làm xấu);
- nắn naive và Zhang & He, khớp khổ giấy, đo chất lượng nắn bằng ghép điểm ORB/SIFT;
- xoay chiều đọc, các cách làm sạch và CER của Tesseract;
- ba trạng thái của bước kiểm tra, cả pipeline và quét cả thư mục ra PDF, kiểm thử tự động.

Các thực nghiệm gọi đúng các kịch bản trong `scripts/`, nên số in ra là của mã nguồn đang có. Notebook không chạy tập test; mục cuối ghi lại kết quả của lần chạy test duy nhất. Bản trong repo đã có sẵn kết quả của một lần chạy đủ, xem được ngay trên GitHub.

**Chạy trên máy**, từ thư mục gốc của repo:

```bash
pip install matplotlib notebook
jupyter notebook DocScanner.ipynb
```

Chạy đủ (`QUICK = False`, mặc định trên máy) mất khoảng 40 phút trên CPU 6 nhân và cho đúng các số ở mục "Kịch bản thực nghiệm".

**Chạy trên Google Colab**:

1. Mở notebook bằng nút "Open In Colab" ở đầu trang.
2. Muốn đo OCR thì bỏ dấu `#` trước dòng `!apt-get -qq install tesseract-ocr` ở ô code đầu tiên (mục 0); không có Tesseract thì phần OCR tự bỏ qua.
3. Chọn Runtime > Run all. Ô cài đặt tự tải repo từ GitHub về; mục 1 tải bộ dữ liệu tự chụp từ Hugging Face Hub và SmartDoc 2015 từ bản phát hành của tác giả trên GitHub.

Trên Colab notebook tự bật `QUICK = True`: các thực nghiệm nặng (bỏ từng phần, thử độ bền, SmartDoc, ghép điểm, OCR) chỉ chạy trên một phần tập dev, nên số lệch đôi chút so với các bảng trong README. Chế độ này mất khoảng 7 phút trên CPU 6 nhân; Colab chỉ có 2 CPU nên lâu hơn nhiều. Đặt `USE_SMARTDOC = False` ở mục 1 để bỏ hẳn bộ SmartDoc (khoảng 1.4 GB tải về).

## Tổ chức thư mục

```
docscanner/
├── src/                       pipeline
│   ├── detect.py              dò 4 góc
│   ├── subpix.py              tinh chỉnh góc ở độ phân giải gốc
│   ├── baselines.py           hai bộ dò đối chứng: Canny + đường bao, Hough
│   ├── warp.py                nắn phẳng
│   ├── papersize.py           khớp tỉ lệ về khổ giấy chuẩn
│   ├── orient.py              xoay về chiều đọc (+ orient_hog.npz: trọng số SVM)
│   ├── enhance.py             làm sạch
│   ├── quality.py             kiểm tra ảnh ra (+ quality_model.json: hệ số và ngưỡng)
│   └── scan.py                ghép các bước
├── scripts/                   công cụ chạy tay
│   ├── scan_folder.py         quét cả thư mục ảnh, gộp PDF
│   ├── run_all.py             chạy một bộ dò trên cả tập, ghi json dự đoán
│   ├── eval.py                chấm dự đoán so với nhãn
│   ├── compare_detectors.py   so các bộ dò và thí nghiệm bỏ từng phần, trên cả hai bộ dữ liệu
│   ├── refine_eval.py         so các cách tinh chỉnh góc
│   ├── robustness.py          thử độ bền khi ảnh bị nhiễu, mờ, tối, nén, thu nhỏ, xoay
│   ├── warp_all.py            nắn cả tập, đo sai số tỉ lệ
│   ├── warp_quality.py        đo chất lượng ảnh nắn bằng ghép điểm ORB/SIFT + RANSAC
│   ├── papersize_eval.py      chọn ngưỡng khớp khổ giấy
│   ├── train_orient.py        huấn luyện HOG + SVM cho chiều đọc
│   ├── orient_eval.py         đánh giá xoay chiều đọc, so với Tesseract
│   ├── enhance_all.py         so sánh các cách làm sạch bằng mắt và thời gian
│   ├── ocr_eval.py            đo CER/WER của Tesseract trước và sau khi quét
│   ├── tess.py                gọi Tesseract, tính khoảng cách Levenshtein
│   ├── train_quality.py       huấn luyện và đánh giá bước kiểm tra ảnh ra
│   ├── common.py              hàm dùng chung: đọc tập dữ liệu, thước đo, chạy song song
│   ├── download_data.py       tải bộ dữ liệu tự chụp từ Hugging Face, dựng data/
│   ├── download_smartdoc.py   tải SmartDoc 2015, dựng data/smartdoc/
│   ├── make_split.py          chia dev/test theo tài liệu
│   └── annotate.py            gán nhãn 4 góc và chiều đọc bằng tay (cửa sổ OpenCV)
├── labels/                    nhãn thêm của nhóm: chiều đọc, văn bản chuẩn cho OCR
├── tests/                     test_detect.py, test_warp.py, test_enhance.py, test_extras.py, test_web.py, test_download_data.py
├── web/
│   ├── backend/app.py         Flask: trang web và các API detect, warp, enhance, scan
│   ├── frontend/              ứng dụng web: HTML, CSS, JS module thuần, không cần build
│   └── README.md
├── data/                      do scripts/download_*.py tạo, không commit
│   ├── raw/<nhom>/D<id>_S<muc>.jpg           ảnh
│   ├── annotations/<nhom>/D<id>_S<muc>.json  nhãn 4 góc gán tay
│   ├── split.json                            chia dev/test, seed 67
│   └── smartdoc/                             SmartDoc 2015, cùng bố cục, thêm models/ (ảnh gốc tài liệu)
├── docs/                      tài liệu từng phần
├── DocScanner.ipynb           notebook: minh hoạ từng bước, chạy lại các thực nghiệm trên tập dev
├── outputs/                   kết quả các kịch bản thực nghiệm, không commit
├── Dockerfile                 image cho ứng dụng web
└── requirements.txt
```

Ví dụ: `data/raw/receipts/D11_S3.jpg` là tờ hoá đơn D11 chụp ở mức khó S3, nhãn của nó là `data/annotations/receipts/D11_S3.json`.

## Kịch bản thực nghiệm

Mọi so sánh và mọi tham số được chọn trên tập dev của hai bộ dữ liệu (112 ảnh tự chụp, 2042 ảnh SmartDoc). Tập test chỉ chạy một lần ở cuối (mục "Tập test"). Kết quả ghi vào `outputs/`. Thời gian đo trên CPU AMD Ryzen 5 5625U.

### 1. Dò góc

Một ảnh **đạt** khi IoU với nhãn >= 0.90. Lỗi góc tính theo phần trăm đường chéo ảnh. JI là chỉ số Jaccard theo cách chấm của SmartDoc.

```bash
python scripts/compare_detectors.py --data selfcap --ablation
python scripts/compare_detectors.py --data smartdoc --ablation
```

| phương pháp | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | JI |
|---|---:|---:|---:|---:|---:|---:|
| Canny + đường bao lớn nhất | 50.9% | 0.704 | 7.00% | 50.7% | 0.639 | 0.634 |
| Hough + 2 cặp đường thẳng | 20.5% | 0.448 | 14.55% | 25.3% | 0.321 | 0.318 |
| **bộ dò của dự án** | **93.8%** | **0.969** | **0.67%** | **87.5%** | **0.932** | **0.933** |
| bộ dò + tinh chỉnh dưới pixel | 93.8% | 0.969 | 0.68% | 87.5% | 0.936 | 0.937 |

| bộ dò của dự án | S1 | S2 | S3 | S4 | viết tay | A4 in | hoá đơn | trang sách |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tự chụp, đạt | 92.9% | 96.4% | 96.4% | 89.3% | 96.4% | 96.4% | 100.0% | 82.1% |

| bộ dò của dự án | nền 1 | nền 2 | nền 3 | nền 4 (trắng trên trắng) | nền 5 (bàn bừa bộn) |
|---|---:|---:|---:|---:|---:|
| SmartDoc, đạt | 100.0% | 99.8% | 100.0% | 85.0% | 6.0% |

Thí nghiệm bỏ từng phần của bộ dò (nguồn ứng viên, khớp lại cạnh, luật đường bao ngoài, các thành phần của điểm) và so ba cách tinh chỉnh góc (khớp cạnh, `cornerSubPix`, Harris) trong `docs/detect.md`. Thời gian khi chạy một tiến trình: bộ dò của dự án trung bình 289 ms/ảnh trên ảnh tự chụp và 224 ms/ảnh trên SmartDoc (tinh chỉnh dưới pixel thêm khoảng 6 ms), Canny + đường bao 3 ms, Hough 8-10 ms.

### 2. Thử độ bền

```bash
python scripts/robustness.py                              # tự chụp
python scripts/robustness.py --data smartdoc --every 20   # SmartDoc
```

Mỗi ảnh dev bị làm xấu theo 9 kiểu (nhiễu Gauss, muối tiêu, Poisson; mờ Gauss, mờ chuyển động; nén JPEG; tối đi; thu nhỏ; xoay), mỗi kiểu 4 mức. Tỉ lệ đạt trên ảnh tự chụp ở mức nặng nhất:

| | ảnh gốc | Gauss σ=50 | muối tiêu 10% | mờ σ=1% | mờ chuyển động 6% | JPEG q=5 | gamma 4 | 320 px | xoay 45° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canny + đường bao | 50.9% | 36.6% | 25.0% | 0.0% | 0.0% | 32.1% | 45.5% | 45.5% | 19.6% |
| Hough | 20.5% | 17.0% | 18.8% | 0.0% | 0.0% | 19.6% | 36.6% | 38.4% | 9.8% |
| bộ dò của dự án | 93.8% | 79.5% | 89.3% | 76.8% | 62.5% | 79.5% | 77.7% | 92.0% | 86.6% |

Trên SmartDoc (103 ảnh) bộ dò của dự án giảm mạnh hơn khi mờ, vì tờ giấy nhỏ trong khung: mờ chuyển động 6% còn 15.5%, mờ Gauss 1% còn 35.0%; nén JPEG, thu nhỏ và xoay gần như không ảnh hưởng. Bảng đủ các mức trong `docs/detect.md`.

### 3. Nắn phẳng, khổ giấy, chiều đọc

```bash
python scripts/warp_all.py                                      # góc nhãn
python scripts/warp_all.py --corners outputs/compare/selfcap_dev/detect --out outputs/scans_det
python scripts/warp_quality.py                                  # ghép điểm ORB/SIFT + RANSAC
python scripts/papersize_eval.py
python scripts/train_orient.py && python scripts/orient_eval.py
```

Sai số tỉ lệ A4 (tỉ lệ thật √2) trên nhóm A4 in, và hệ số biến thiên (CV) của tỉ lệ giữa các ảnh cùng một tờ:

| góc dùng để nắn | cách tính | sai số A4 trung bình | ở S2 (nghiêng mạnh) | CV trong tài liệu |
|---|---|---|---|---|
| nhãn | trung bình hai cạnh | 4.31% | 13.7% | 5.17% |
| nhãn | **Zhang & He** | **0.69%** | **0.7%** | **2.11%** |
| bộ dò | trung bình hai cạnh | 4.58% | 13.6% | 5.60% |
| bộ dò | **Zhang & He** | **0.97%** (trung vị 0.41%) | **1.1%** | **3.15%** |

- **Đo bằng ghép điểm đặc trưng**: ảnh nắn được ghép với ảnh phẳng tham chiếu (ảnh gốc của tài liệu SmartDoc, hoặc ảnh S1 của cùng tờ), phép chiếu ước lượng bằng RANSAC cho biết ảnh nắn còn méo bao nhiêu mà không cần nhãn góc. ORB ghép được nhiều ảnh hơn SIFT (SmartDoc: 93.6% so với 84.6%), nhanh hơn 2.5 lần, sai số trung vị như nhau (khoảng 1.2-1.5% cạnh ngắn, phần lớn là sai số nền của cách đo).
- **Khổ giấy**: khớp tỉ lệ về họ A (√2), Letter, Legal khi lệch dưới 2%. Với góc nhãn, mọi tờ A4 tự chụp được khớp đúng, chỉ 2/28 ảnh hoá đơn bị khớp nhầm.
- **Chiều đọc** (448 lần thử: 112 ảnh x 4 hướng): HOG + SVM đúng 94.2%, hồ sơ chiếu 90.2%, Tesseract OSD 59.2%.

Chi tiết trong `docs/warp.md`.

### 4. Làm sạch và OCR

```bash
python scripts/enhance_all.py      # so bằng mắt và thời gian
python scripts/ocr_eval.py         # CER/WER của Tesseract, góc nhãn
python scripts/ocr_eval.py --corners detect
```

Tỉ lệ lỗi ký tự (CER) của Tesseract trên 36 ảnh dev có văn bản chuẩn (A4 in tiếng Việt, hoá đơn tiếng Anh):

| ảnh đưa vào OCR | góc nhãn | cả pipeline (góc bộ dò, tự xoay) |
|---|---:|---:|
| ảnh chụp gốc | 55.9% | 55.9% |
| đã nắn, chưa làm sạch | 31.5% | 37.6% |
| `normalize` | 12.2% | 20.1% |
| `normalize_gray` (= `auto` trên các trang này) | **11.3%** | **19.4%** |
| `adaptive` | 23.8% | 32.7% |
| `sauvola` | 24.7% | 32.4% |
| `normalize_otsu` | 18.2% | 26.9% |

Nhị phân hoá trước làm OCR kém hơn ảnh xám đã khử nền, nên `auto` chọn giữa giữ màu và ảnh xám. Cả pipeline kém hơn góc nhãn chủ yếu vì một hoá đơn toàn chữ in hoa bị đoán ngược chiều đọc ở cả 4 ảnh; riêng A4 in, CER của cả pipeline là 8.8%. Bảng đủ 16 cách trong `docs/enhance.md`.

### 5. Kiểm tra ảnh ra

```bash
python scripts/train_quality.py --extra-negatives <thư mục ảnh không có giấy>
```

Kiểm chéo theo tài liệu trên dev (623 ảnh có giấy, 549 ảnh không có giấy): ROC AUC 0.995; ở ngưỡng từ chối, 92.3% ảnh không có giấy bị từ chối và 1.0% ảnh có giấy bị từ chối nhầm. Ảnh mờ (Gauss σ >= 2 px) bị cảnh báo 93.8-97.3%, ảnh gốc bị cảnh báo nhầm 5.4%. Chi tiết trong `docs/kiem-tra.md`.

### 6. Kiểm thử tự động

```bash
python -m pytest -q
```

Kết quả: 137 trường hợp, tất cả đều qua.

- Phần lớn dùng ảnh tổng hợp có đáp án biết trước: thứ tự góc, góc ngoài khung, góc bị che, tỉ lệ khi nắn, khử bóng mà vẫn giữ nét mờ, xoay đủ 4 hướng, khớp khổ giấy, từ chối ảnh nền trơn, phát hiện ảnh mờ, tinh chỉnh góc, quét cả thư mục ra PDF (đường dẫn có dấu), IoU khi hai tứ giác có cạnh trùng, làm xấu ảnh mà nhãn vẫn khớp, không sửa ảnh đầu vào, báo lỗi khi đầu vào sai.
- 27 trường hợp gọi các API của ứng dụng web bằng Flask test client: dò góc, nắn với góc gửi kèm và xoay, đủ các bộ lọc, cả pipeline, các lỗi 400, 413, 422.
- Hai trường hợp kiểm tra `download_data.py` dựng đúng `data/` từ bố cục của bộ dữ liệu trên Hub, dùng dữ liệu giả, không cần mạng.
- Một trường hợp dò góc trên ảnh thật thuộc tập dev, tự bỏ qua nếu chưa tải dữ liệu.

### Tập test

Tập test (12 tờ tự chụp, 48 ảnh; 6 tờ SmartDoc, 513 ảnh) chỉ chạy một lần, sau khi đã chốt mọi tham số trên dev:

```bash
python scripts/compare_detectors.py --data selfcap --split test --methods canny-contour hough detect detect+subpix
python scripts/compare_detectors.py --data smartdoc --split test --methods canny-contour hough detect detect+subpix
```

Dò góc:

| phương pháp | tự chụp: đạt | IoU tb | lỗi góc | SmartDoc: đạt | IoU tb | JI |
|---|---:|---:|---:|---:|---:|---:|
| Canny + đường bao lớn nhất | 43.8% | 0.745 | 5.70% | 41.7% | 0.569 | 0.564 |
| Hough + 2 cặp đường thẳng | 25.0% | 0.459 | 14.14% | 29.6% | 0.346 | 0.345 |
| **bộ dò của dự án** | **93.8%** | **0.958** | **1.05%** | **87.5%** | **0.931** | **0.931** |
| bộ dò + tinh chỉnh dưới pixel | 93.8% | 0.958 | 1.05% | 87.5% | 0.934 | 0.934 |

| bộ dò của dự án | S1 | S2 | S3 | S4 | nền 1 | nền 2 | nền 3 | nền 4 | nền 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| đạt | 100.0% | 91.7% | 100.0% | 83.3% | 100.0% | 99.2% | 99.2% | 86.7% | 5.6% |

Các bước khác:

| | tập test | dev (để so) |
|---|---:|---:|
| sai số tỉ lệ A4 tự chụp, Zhang & He, góc nhãn / góc bộ dò | 0.83% / 0.59% | 0.69% / 0.97% |
| CV tỉ lệ trong tài liệu, góc nhãn / góc bộ dò | 2.83% / 3.86% | 2.11% / 3.15% |
| chiều đọc đúng cả 4 hướng, HOG + SVM (SmartDoc, 103 ảnh x 4) | 85.9% | |
| chiều đọc, hồ sơ chiếu / Tesseract OSD (SmartDoc) | 78.2% / 1.7% | |
| kiểm tra ảnh ra: ROC AUC | 0.999 | 0.995 |
| từ chối đúng ảnh không có giấy / từ chối nhầm ảnh có giấy | 98.4% / 1.3% | 92.3% / 1.0% |
| ghép điểm ORB, SmartDoc, sai số góc trung vị: góc nhãn / góc bộ dò | 1.45% / 1.14% | 1.46% / 1.22% |

- Tỉ lệ đạt của bộ dò trên test bằng trên dev ở cả hai bộ dữ liệu (93.8% và 87.5%), nên tham số chọn trên dev không bị khớp quá vào dev.
- Bộ xoay chiều đọc huấn luyện trên SmartDoc dev; trên 6 tờ SmartDoc test (không dùng khi huấn luyện) đúng 85.9%, thấp hơn 94.2% trên ảnh tự chụp dev vì ảnh nắn từ khung hình 1920 x 1080 chỉ khoảng 530 x 730 px, chữ nhỏ. Tesseract OSD gần như không trả lời được ở cỡ ảnh này.
- Ảnh tự chụp test chưa có nhãn chiều đọc và văn bản chuẩn, nên chưa đo chiều đọc và OCR trên test.

Các bước khác chạy lại bằng chính các script ở trên với `--split test` (`warp_all.py`, `papersize_eval.py`, `orient_eval.py --data smartdoc`, `train_quality.py`, `warp_quality.py`).

`make_split.py` từ chối ghi đè `split.json` đã có nếu không thêm `--force`.

## Hạn chế

- **Trang sách mở**: nhóm có tỉ lệ đạt thấp nhất. Bộ dò hay bám mép ngoài của cả xấp trang phía gáy, và trang cong ở gáy nên mép không còn thẳng; nắn từ 4 góc không làm phẳng được trang cong.
- **Nền bàn bừa bộn** (SmartDoc nền 5): dây cáp, bút, giấy khác đè lên hoặc nằm sát mép giấy, tỉ lệ đạt chỉ 6%.
- **Bóng đổ cắt ngang tờ giấy**: mép bóng thẳng và rõ có thể bị lấy làm cạnh giấy.
- **Mờ chuyển động** làm tỉ lệ đạt giảm nhiều nhất trong các kiểu làm xấu.
- **Ảnh không có giấy nhưng giống giấy** (hạt, đồng xu trên nền trắng): bước kiểm tra phần lớn chỉ cảnh báo chứ không từ chối.
- **Chiều đọc**: trang toàn chữ in hoa và chữ số (một số hoá đơn) không có nét lên/xuống để phân biệt xuôi ngược nên có thể bị xoay ngược; trang sách nhiều hình cũng hay sai hơn.
- **Khổ giấy** chỉ nhận được họ tỉ lệ (A3, A4, A5 như nhau); tiêu cự mặc định hợp với camera điện thoại, với camera khác (SmartDoc) tỉ lệ đo được lệch nhiều hơn.
- Làm sạch không xoá được vật đè lên giấy và không khôi phục được chữ đã nhoè hay cháy sáng.

## Tài liệu

- `docs/du-lieu.md`: hai bộ dữ liệu (tự chụp, SmartDoc), mức khó, định dạng nhãn, chia tập.
- `docs/detect.md`: các bước dò góc, so với hai cách quen thuộc, bỏ từng phần, tinh chỉnh góc, thử độ bền, các trường hợp thất bại.
- `docs/warp.md`: cách tính tỉ lệ thật của tờ giấy, chọn tiêu cự, khổ giấy, xoay chiều đọc, đo chất lượng nắn bằng ghép điểm.
- `docs/enhance.md`: các cách làm sạch, so sánh bằng mắt và bằng OCR.
- `docs/kiem-tra.md`: kiểm tra ảnh ra, quét cả thư mục.
- `web/README.md`: chạy và cấu trúc ứng dụng web.
- `DocScanner.ipynb`: minh hoạ từng bước và chạy lại các thực nghiệm.

## Trích dẫn

- Z. Zhang, L. He. Whiteboard scanning and image enhancement. Digital Signal Processing 17(2), 2007. (tỉ lệ thật khi nắn phẳng)
- J.-C. Burie et al. ICDAR 2015 Competition on Smartphone Document Capture and OCR (SmartDoc). ICDAR 2015. (bộ dữ liệu SmartDoc)
- M. A. Fischler, R. C. Bolles. Random sample consensus. Communications of the ACM 24(6), 1981. (RANSAC)
- N. Dalal, B. Triggs. Histograms of oriented gradients for human detection. CVPR 2005. (HOG)
- J. Sauvola, M. Pietikäinen. Adaptive document image binarization. Pattern Recognition 33(2), 2000. (ngưỡng Sauvola)
- D. G. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 60(2), 2004. (SIFT, phép thử tỉ số)
- E. Rublee et al. ORB: an efficient alternative to SIFT or SURF. ICCV 2011. (ORB)
- R. Smith. An overview of the Tesseract OCR engine. ICDAR 2007. (Tesseract)
