# Kiểm tra ảnh ra và quét cả thư mục

Code: `src/quality.py`, `scripts/scan_folder.py`. Huấn luyện và đánh giá: `scripts/train_quality.py`.

## Kiểm tra ảnh ra (`src/quality.py`)

Bộ dò luôn cố trả về một tứ giác, kể cả khi ảnh không có tờ giấy. Bước kiểm tra quyết định
mỗi ảnh là `ok`, `warn` (cần người xem lại) hay `reject` (bỏ), kèm lý do.

```python
from src.scan import scan
out = scan(bgr, check=True)
out["check"]   # {"status": "ok" | "warn" | "reject", "reasons": [...], "p_doc": ..., "sharpness": ...}
```

### Có tờ giấy hay không

Mỗi tứ giác bộ dò trả về được mô tả bằng 13 đặc trưng, tính trên ảnh cạnh dài 640 px:

- điểm của bộ dò, diện tích, độ lệch khỏi góc vuông, số cạnh nằm dọc mép ảnh;
- bên trong tứ giác (co vào 3%): độ sáng và độ lệch chuẩn độ sáng, độ đậm màu, tỉ lệ điểm
  "trắng" (sáng mà ít màu), mật độ mực, mật độ biên Canny;
- vành ngoài sát tứ giác: mật độ mực, mật độ biên;
- khoảng cách màu Lab giữa bên trong và vành ngoài.

Hồi quy logistic trên các đặc trưng đã chuẩn hoá cho ra xác suất `p_doc`. Hệ số và hai ngưỡng
lưu trong `src/quality_model.json`: `p_doc` dưới ngưỡng từ chối thì `reject`, dưới ngưỡng cảnh
báo thì `warn`.

Dữ liệu huấn luyện (tập dev):

- mẫu dương: ảnh có tờ giấy, gồm 112 ảnh tự chụp và 1/4 số khung hình SmartDoc dev;
- mẫu âm cắt từ chính các ảnh đó: dải nền lớn nhất nằm ngoài hình chữ nhật bao tờ giấy (cách
  mép giấy 3%, mỗi chiều ít nhất 300 px). Không cắt nền SmartDoc background05 vì nền đó có tạp
  chí và giấy khác;
- 61 ảnh không có giấy khác loại: phong cảnh, ảnh y tế, ảnh hiển vi tế bào, hạt, đồng xu, ảnh
  thử nghiệm kinh điển (Lena, cameraman...), đã bỏ ảnh trùng và ảnh có chữ.

Ngưỡng chọn bằng kiểm chéo 4 phần chia theo tài liệu: ngưỡng từ chối để từ chối nhầm khoảng 1%
ảnh có giấy, ngưỡng cảnh báo để cảnh báo nhầm khoảng 5%.

### Ảnh mờ

Độ nét đo bằng phương sai của Laplacian trên ảnh đã nắn, co về cạnh dài 1000 px. Ảnh mờ mất
tần số cao nên Laplacian nhỏ. Ngưỡng chọn trên 112 ảnh dev nắn từ góc nhãn: ảnh gốc phải qua,
còn ảnh làm mờ Gauss với sigma từ 2 px trở lên phải bị cảnh báo. Để so sánh, đo thêm tỉ lệ năng
lượng phổ Fourier nằm ngoài vòng tần số thấp.

Ngoài ra ảnh có góc nằm ngoài khung (tờ giấy bị cắt) bị cảnh báo.

### Kết quả trên tập dev

```bash
python scripts/train_quality.py --no-save                                     # ảnh âm cắt từ nền
python scripts/train_quality.py --extra-negatives <thư mục ảnh không có giấy>   # thêm ảnh âm khác loại
```

Kiểm chéo 4 phần chia theo tài liệu (mỗi ảnh âm thêm là một nhóm), 623 ảnh có giấy. Hàng đầu chỉ dùng
ảnh âm cắt từ hai bộ dữ liệu công khai nên chạy lại được; 61 ảnh khác loại không phân phối kèm repo.

| ảnh âm | số ảnh | ROC AUC | AUC chỉ dùng điểm bộ dò | từ chối đúng / nhầm | cảnh báo đúng / nhầm |
|---|---:|---:|---:|---:|---:|
| chỉ dải nền cắt từ ảnh | 488 | 0.999 | 0.999 | 99.0% / 0.3% | 99.4% / 1.9% |
| dải nền và 61 ảnh khác loại | 549 | 0.994 | 0.986 | 92.0% / 1.0% | 97.3% / 5.0% |
| riêng 61 ảnh khác loại | 61 | 0.957 | 0.887 | 39.3% / 1.0% | 78.7% / 5.0% |

- Hai ngưỡng được chọn riêng cho từng loại ảnh âm: 0.50 và 0.80 khi chỉ dùng dải nền. Mô hình trong
  `src/quality_model.json` là mô hình ở hàng thứ hai, ngưỡng từ chối `p_doc` < 0.17,
  ngưỡng cảnh báo `p_doc` < 0.74.
- Với dải nền, riêng điểm của bộ dò đã đủ để tách. Bộ phân loại chỉ có ích thêm ở ảnh khác loại: AUC
  tăng từ 0.887 lên 0.957.
- Ảnh khác loại vẫn khó: hạt, đồng xu, vân tay trên nền trắng trông giống một tờ giấy có chữ, nên
  39.3% bị từ chối, 39.3% bị cảnh báo và 21.3% bị nhận nhầm.
- Hai đặc trưng có hệ số lớn nhất là điểm của bộ dò (+3.3) và số cạnh nằm dọc mép ảnh (-2.1).
- `--roc <file.csv>` ghi các điểm của đường ROC và precision-recall; bản đã chạy ở `results/dev/`.

Trên tập test (305 ảnh có giấy, 243 dải nền): AUC 0.999, từ chối đúng 98.4%, từ chối nhầm 0.7%, cảnh
báo đúng 100.0%, cảnh báo nhầm 5.6%.

Độ nét theo mức làm mờ Gauss (trung vị phương sai Laplacian trên 112 ảnh dev):

| sigma (px) | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| phương sai Laplacian | 317 | 34 | 6 | 3 | 2 |
| bị cảnh báo mờ (ngưỡng 15.6) | 5.4% | 38.4% | 93.8% | 95.5% | 97.3% |

Ngưỡng 15.6 cân bằng tốt nhất giữa "ảnh gốc qua" và "ảnh mờ từ sigma 2 bị bắt" (độ chính xác cân
bằng 95.1%). Tỉ lệ năng lượng tần số cao trên phổ Fourier chỉ đạt 85.1% vì nền giấy có vân và
nhiễu cũng đóng góp tần số cao.

## Quét cả thư mục (`scripts/scan_folder.py`)

```bash
python scripts/scan_folder.py <thư mục ảnh> --out <thư mục ra>
python scripts/scan_folder.py anh/ --out ket_qua/ --method auto --paper A4 --pdf tai_lieu.pdf --workers 4
```

Duyệt đệ quy các file `.jpg`, `.jpeg`, `.png` theo thứ tự tên, kể cả đường dẫn có dấu tiếng
Việt. Với mỗi ảnh: dò góc, nắn, xoay về chiều đọc, làm sạch, kiểm tra. Ghi ra:

| file | nội dung |
|---|---|
| `<out>/<đường dẫn tương đối>.png` | ảnh đã quét, giữ cấu trúc thư mục con; ảnh bị từ chối không ghi |
| `<out>/log.csv` | mỗi ảnh một dòng: trạng thái, lý do, 4 góc, góc xoay, họ khổ giấy, `p_doc`, độ nét, thời gian |
| `<out>/can_xem_lai.txt` | các ảnh `warn` và `reject` kèm lý do |
| `<out>/<pdf>` | (với `--pdf`) các trang `ok` và `warn` gộp thành một PDF nhiều trang theo thứ tự tên |

Tuỳ chọn:

- `--method`: cách làm sạch, xem `docs/enhance.md`. Mặc định `normalize`.
- `--no-orient`: không xoay về chiều đọc.
- `--snap`: khớp tỉ lệ về họ khổ giấy chuẩn nếu lệch dưới 2%, xem `docs/warp.md`.
- `--paper A4 --dpi 200`: tờ khớp được họ khổ thì ảnh ra đúng kích thước khổ giấy đó ở dpi đã chọn.
- `--shared-focal`: ước lượng một tiêu cự chung từ mọi ảnh trong thư mục (cần ít nhất 20 ảnh cùng máy), xem `docs/warp.md`.
- `--workers`: số tiến trình chạy song song.
