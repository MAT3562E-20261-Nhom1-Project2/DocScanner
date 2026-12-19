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
python scripts/train_quality.py --extra-negatives <thư mục ảnh không có giấy>
```

Kiểm chéo 4 phần chia theo tài liệu (mỗi ảnh âm thêm là một nhóm), 623 ảnh có giấy và 549 ảnh
không có giấy:

| | |
|---|---:|
| ROC AUC | 0.995 |
| ngưỡng từ chối (`p_doc` < 0.14): từ chối đúng ảnh không có giấy | 92.3% |
| từ chối nhầm ảnh có giấy | 1.0% |
| ngưỡng cảnh báo (`p_doc` < 0.73): bắt được ảnh không có giấy | 98.0% |
| cảnh báo nhầm ảnh có giấy | 5.0% |
| riêng 61 ảnh khác loại: từ chối / cảnh báo / nhận nhầm | 42.6% / 41.0% / 16.4% |

Hai đặc trưng nặng ký nhất là điểm của bộ dò (hệ số +3.2) và số cạnh nằm dọc mép ảnh (-2.2).
Ảnh khác loại khó hơn hẳn nền cắt từ ảnh chụp giấy: hạt, đồng xu, vân tay trên nền trắng trông
giống một tờ giấy có chữ, nên phần lớn chỉ bị cảnh báo chứ không bị từ chối.

Độ nét theo mức làm mờ Gauss (trung vị phương sai Laplacian trên 112 ảnh dev):

| sigma (px) | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| phương sai Laplacian | 317 | 34 | 6 | 3 | 2 |
| bị cảnh báo mờ (ngưỡng 16) | 5.4% | 37.5% | 93.8% | 95.5% | 97.3% |

Ngưỡng 16 cân bằng tốt nhất giữa "ảnh gốc qua" và "ảnh mờ từ sigma 2 bị bắt" (độ chính xác cân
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
- `--workers`: số tiến trình chạy song song.
