# Làm sạch ảnh tài liệu

Code: `src/enhance.py`, công cụ so sánh: `scripts/enhance_all.py`.
Ảnh được nắn từ góc nhãn bằng `src.warp.warp`, để tách lỗi làm sạch khỏi lỗi dò góc.
Chỉ dùng ảnh dev, không đọc ảnh hoặc nhãn của tập test.

## Giao ước và cách dùng

```python
from src.warp import warp
from src.enhance import enhance

flat = warp(bgr, corners)
clean = enhance(flat)                       # normalize, giữ màu/kích thước
binary = enhance(flat, method="adaptive")  # uint8 (H, W), chỉ 0 và 255
```

Đầu vào là `np.ndarray` `uint8`, BGR `(H, W, 3)` hoặc xám `(H, W)`, không rỗng.
Hàm trả về mảng mới, không sửa ảnh đầu vào. `normalize` giữ nguyên shape;
`adaptive` trả về một kênh. Kiểu ảnh hoặc tên phương pháp không hợp lệ gây `ValueError`.
Chỉ dùng các thư viện trong `requirements.txt`. `src/scan.py` ghép ba bước
detect → warp → enhance, giao diện web gọi hàm đó.

## Hai cách làm sạch

1. **`normalize` (mặc định)**: thu nhỏ bản dùng để ước lượng nền về cạnh dài tối đa
   1000px; phép đóng lấp các nét tối nhỏ, lọc Gauss làm mượt nền. Chia từng kênh ảnh
   gốc cho nền tương ứng để giảm bóng/ám màu, rồi tăng tương phản 1.4 lần quanh điểm
   trắng. Kích thước ảnh kết quả vẫn là kích thước đầu vào. Mẫu số có sàn bằng 55%
   phân vị 90 của nền từng kênh để hạn chế làm trắng mất các mảng hình in lớn; sàn tối
   thiểu 1 tránh chia cho 0. Không ngưỡng hoá nên giữ được sắc độ chữ mờ và mực màu.
2. **`adaptive` (đối chứng)**: đổi ảnh nắn gốc sang xám rồi ngưỡng Gaussian cục bộ
   (`cv2.adaptiveThreshold`, C=7). Cửa sổ lẻ theo cạnh ngắn ảnh, trong khoảng 31–91px.
   Hai cách dùng chung ảnh đầu vào đã nắn; đối chứng không đi qua `normalize`.

Các tham số dùng chung cho cả bốn nhóm, không tự suy đoán loại giấy từ tên tệp.

## Quan sát trên 16 ảnh mẫu

Mỗi nhóm lấy bốn tài liệu dev khác nhau, lần lượt ở S1–S4 (`scripts/enhance_all.py` chọn):

- viết tay: D01_S1, D03_S2, D04_S3, D05_S4;
- A4 in: D31_S1, D32_S2, D33_S3, D34_S4;
- hoá đơn: D11_S1, D12_S2, D13_S3, D14_S4;
- trang sách: D21_S1, D22_S2, D23_S3, D26_S4.

Đây là đánh giá bằng mắt, so ảnh đã nắn với kết quả của hai cách; chưa có ảnh scan sạch làm
nhãn chuẩn hoặc đánh giá OCR để công bố điểm chất lượng.

| Loại giấy | Lựa chọn | Quan sát và ví dụ |
|---|---|---|
| `handwritten` | `normalize` để giữ mực và nét mảnh | D05_S4 giảm bóng điện thoại rõ, vẫn giữ mực xanh. `adaptive` tạo bản đọc đen trắng rõ hơn ở một số ảnh nhưng mất sắc độ, đứt nét mờ và kéo nhiễu/in hằn mặt sau lên. Dòng kẻ cũng có thể bị ngưỡng như nét chữ. |
| `printed_a4` | `adaptive` khi chỉ cần văn bản đen trắng; `normalize` khi cần sắc độ | Nền A4 sạch ở D31_S1, D32_S2. D33_S3 và D34_S4 có chữ nhòe, ngưỡng làm chữ dày/dính; dùng `normalize` để giữ chuyển sắc thay vì kỳ vọng phục hồi độ nét. |
| `receipts` | Ưu tiên `normalize`, xem bản đen trắng trước khi dùng | D11_S1 sáng nền và rõ chữ hơn; D12_S2 vẫn giữ các nét nhạt. `adaptive` làm mất một số nét nhạt ở D12_S2. D13_S3 vốn nhòe nên cả hai cách không khôi phục được chi tiết đã mất. D14_S4 có bóng đổ chéo: `normalize` làm nền đều, `adaptive` còn một vệt đen dọc mép bóng. |
| `textbook_pages` | `normalize` với trang có hình | D21_S1/D22_S2 còn sắc độ hình người, đàn, cây; `adaptive` làm hình thành viền và mảng đen trắng. Trang chỉ có chữ/bảng như D23_S3 có thể dùng `adaptive`. |

Thời gian trên đủ 112 ảnh dev, trung vị: `normalize` 47 ms, `adaptive` 5 ms. Ảnh đã nắn có
trung vị 0.63 MP (nhỏ nhất 0.09 MP, lớn nhất 1.29 MP), ảnh lớn hơn thì chậm hơn. Thời gian
không gồm đọc/ghi ảnh hoặc nắn phẳng, và thay đổi theo tải máy.

Kết luận: `normalize` là mặc định an toàn. `adaptive` chỉ hợp với trang chữ thuần, đủ nét, khi cần bản đen trắng.

## Tái lập

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/enhance_all.py             # 16 ảnh mẫu, đủ 4 nhóm x S1–S4
python scripts/enhance_all.py --all-dev --csv outputs/enhance_times.csv   # đủ 112 ảnh dev
```

Chạy từ thư mục repository. Script đọc danh sách `dev` trước, chỉ mở ảnh và nhãn theo danh sách đó. Không cần chạy `warp_all.py` trước. Kết quả:

- `outputs/enhanced/{normalize,adaptive}/<nhóm>/<ảnh>.png`: ảnh sạch đầy đủ kích thước.
- Thời gian trung vị của từng cách, in theo nhóm, mức khó và trên cả tập.
- File `--csv` (nếu có): thời gian từng cách trên từng ảnh, kèm nhóm, mức khó và kích thước ảnh.

`outputs/` nằm trong `.gitignore`, không commit.

Kiểm thử chạy trên ảnh tổng hợp nên không cần dữ liệu. Các kiểm thử kiểm tra:

- giảm được nền vàng và bóng;
- giữ được nét mờ, mực xanh, hình in tối;
- chạy đúng với ảnh rất nhỏ, ảnh đen, đầu vào chỉ đọc, đầu vào không liên tục;
- chỉ chọn mẫu từ dev và phủ đủ nhóm x mức khó.

## Giới hạn

- Chỉ giảm **bóng** và ám màu. Không xoá vật đè lên giấy (tay, bút), không phục dựng chữ bị che.
- Chữ nhoè, cháy sáng hay quá mờ không tự có lại thông tin. Ở độ phân giải thấp, `adaptive` còn làm mất nét.
- Nếp gấp, vân giấy và chữ hằn mặt sau có thể bị tăng tương phản cùng với chữ thật.
- Chia nền làm đổi sắc độ hình in. Sàn mẫu số chỉ hạn chế được, không bảo đảm giữ màu gốc.
- Không sửa độ cong giấy, không xoay chiều đọc. Đây là giới hạn của bước nắn hiện có.
