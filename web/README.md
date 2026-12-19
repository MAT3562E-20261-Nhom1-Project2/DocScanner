# Web DocScanner

Ứng dụng quét tài liệu chạy trên trình duyệt, dùng được trên điện thoại và máy tính. Chụp bằng
camera hoặc chọn một hay nhiều ảnh có sẵn; mỗi trang tự được dò khung giấy, nắn phẳng, xoay về
chiều đọc và làm sạch; chỉnh lại từng trang nếu cần; xuất ra PDF nhiều trang hoặc ảnh.

## Chạy

Từ thư mục gốc dự án, sau khi cài thư viện theo `README.md`:

```bash
python web/backend/app.py
```

Mở http://localhost:5000

### Mở từ điện thoại

Trình duyệt chỉ cho trang web dùng camera khi trang chạy trên `localhost` hoặc qua HTTPS. Để
điện thoại cùng mạng Wi-Fi mở được camera trong trang:

```bash
pip install cryptography
python web/backend/app.py --host 0.0.0.0 --https
```

Lệnh in ra các địa chỉ dạng `https://192.168.x.x:5000`; mở địa chỉ đó trên điện thoại. Chứng chỉ
là chứng chỉ tự ký tạo tạm, nên trình duyệt sẽ cảnh báo lần đầu, chọn tiếp tục truy cập. Có
chứng chỉ riêng (ví dụ tạo bằng mkcert) thì dùng `--cert cert.pem --key key.pem` thay cho
`--https`.

Mở qua `http://` từ máy khác thì nút **Chụp** mở ứng dụng camera của điện thoại (mỗi lần một
ảnh) thay cho camera trong trang; các chức năng còn lại không đổi.

Tham số khác: `--port` (mặc định 5000), `--debug`.

## Chạy bằng Docker

`Dockerfile` ở thư mục gốc đóng gói cả backend và frontend vào một image (Flask phục vụ luôn
trang web, chạy bằng gunicorn, 2 worker, mỗi worker 4 luồng). Thư mục `data/`, `docs/`, `tests/`
không được đưa vào image.

```bash
docker build -t docscanner .
docker run --rm -p 5000:5000 docscanner
```

Mở http://localhost:5000

## Chức năng

**Thư viện tài liệu.** Màn đầu liệt kê các tài liệu (ảnh trang đầu, số trang, thời điểm sửa).
Tài liệu lưu trong IndexedDB của trình duyệt nên đóng trang mở lại vẫn còn; không có gì được
lưu trên máy chủ. Menu của mỗi tài liệu: mở, đổi tên, xuất, xoá.

**Chụp bằng camera.**
- Chụp liên tiếp nhiều trang, bấm **Xong** để về tài liệu. Ô bên phải hiện trang vừa chụp và số
  trang đã chụp.
- Khung giấy được dò liên tục trên hình camera (khoảng một lần mỗi giây) và vẽ đè lên hình;
  khung chuyển màu xanh lá khi đứng yên.
- **Tự chụp**: khung giấy đứng yên qua hai lần dò liên tiếp thì tự chụp. Sau mỗi lần tự chụp,
  phải đổi trang (khung giấy di chuyển hoặc biến mất) mới chụp tiếp, nên không chụp lặp.
- Bật đèn (nếu camera hỗ trợ), đổi camera trước/sau, chọn thêm ảnh có sẵn ngay trong màn camera.
- Thoát màn camera khi đã chụp thì hỏi có bỏ các trang vừa chụp không.

**Chọn ảnh có sẵn.** Chọn một hay nhiều ảnh cùng lúc (sắp theo tên file), kéo thả ảnh vào cửa
sổ, hoặc dán ảnh (Ctrl+V). File không phải ảnh bị bỏ qua và được báo lại.

**Xử lý từng trang.** Mỗi trang đi qua 3 bước, tối đa 2 trang chạy cùng lúc, trạng thái hiện trên
ô của trang:
1. dò khung giấy (`/api/detect`), không thấy tờ giấy thì lấy cả ảnh và đánh dấu để chỉnh tay;
2. nắn phẳng và xoay về chiều đọc (`/api/warp`);
3. làm sạch theo bộ lọc (`/api/enhance`).

Trang có cảnh báo của bước kiểm tra (không nhận ra tờ giấy, một phần tờ giấy nằm ngoài ảnh, ảnh
mờ) có dấu cảnh báo trên ô và ghi chú ở màn xem trang. Lỗi (ví dụ mất kết nối máy chủ) có nút thử lại.

**Xem và chỉnh trang.**
- Vuốt hoặc phím ←/→ để chuyển trang; chụm hai ngón, cuộn chuột hoặc chạm hai lần để phóng to.
- **Cắt**: kéo 4 góc, hoặc kéo một cạnh theo phương vuông góc; kính lúp phóng to chỗ đang kéo.
  **Tự động** trả về khung máy dò được, **Toàn ảnh** lấy cả ảnh. Khung không lồi thì không áp dụng.
- **Xoay** 90° theo chiều kim đồng hồ.
- **Bộ lọc**: Tự động (`auto`), Gốc (chỉ nắn, không làm sạch), Màu (`normalize`), Xám
  (`normalize_gray`), Đen trắng (`normalize_sauvola`), có ảnh xem trước từng bộ lọc; **Áp dụng cho
  mọi trang**. Bộ lọc chọn gần nhất thành mặc định cho trang mới.
- **Xoá** trang, có **Hoàn tác**. Nút hình con mắt trên thanh trên cùng bật/tắt xem ảnh gốc.
- Ở màn tài liệu, giữ một trang (hoặc nhấn chuột rồi kéo) để đổi thứ tự.

Đổi bộ lọc chỉ chạy lại bước làm sạch; chỉnh khung hoặc xoay chạy lại từ bước nắn.

**Xuất.** PDF nhiều trang (khổ theo ảnh, A4 hoặc Letter, ảnh căn giữa trang) hoặc ảnh JPG (nhiều
trang thì gộp thành ZIP). PDF và ZIP được ghi ngay trên trình duyệt; ảnh JPEG nhúng nguyên vào
PDF, không nén lại. Trình duyệt hỗ trợ chia sẻ file (thường là trên điện thoại) thì có thêm nút
**Chia sẻ** gửi file sang ứng dụng khác.

Ảnh chọn hoặc chụp được thu về cạnh dài tối đa 3200 px (đã xoay theo EXIF) trước khi gửi lên máy
chủ.

## API

Ảnh gửi lên trong trường form `file` (tối đa 20 MB). Ảnh trả về là JPEG.

| API | Trường form | Trả về |
|---|---|---|
| `POST /api/detect` | `file`; `fast=1` bỏ bước khớp lại cạnh ở độ phân giải gốc | JSON `width`, `height`, `corners` (4 góc trên-trái, trên-phải, dưới-phải, dưới-trái, hoặc `null`), `status` (`ok`, `warn`, `reject`), `reasons`, `p_doc` |
| `POST /api/warp` | `file`; `corners` (JSON `[[x, y], ...]`, không gửi thì tự dò); `rotate` (`auto` hoặc 0, 90, 180, 270) | ảnh đã nắn và xoay, chưa làm sạch; header `X-Scan-Info` là JSON mã hoá URL gồm `corners`, `rotation`, `width`, `height`, `sharpness`, `reasons` |
| `POST /api/enhance` | `file` (ảnh đã nắn); `method`: `none` hoặc một phương pháp của `src/enhance.py` | ảnh đã làm sạch |
| `POST /api/scan` | `file`; `method`; `corners` (tuỳ chọn) | cả pipeline trong một lần gọi: dò (hoặc dùng `corners`), nắn, xoay chiều đọc, làm sạch |

Lỗi trả JSON `{"error": ...}`:
- 400: thiếu file, file không đọc được, `method`, `corners` hoặc `rotate` không hợp lệ;
- 413: ảnh quá 20 MB;
- 422: `/api/warp` không gửi `corners` mà không dò được tờ giấy; `/api/scan` không thấy tờ giấy
  (không dựng được tứ giác, hoặc bước kiểm tra từ chối).

Kiểm thử: `tests/test_web.py`.

## Cấu trúc

```
web/
├── backend/app.py           Flask: phục vụ frontend và các API ở trên
└── frontend/                HTML, CSS, JS module thuần, không cần build
    ├── index.html           khung các màn hình và bộ icon
    ├── css/app.css
    ├── js/main.js           điều hướng, hàng đợi xử lý trang, các màn hình
    ├── js/api.js            gọi API
    ├── js/store.js          lưu tài liệu trong IndexedDB
    ├── js/camera.js         camera (getUserMedia, đèn, ImageCapture)
    ├── js/crop.js           chỉnh khung cắt và kính lúp
    ├── js/image.js          đọc, thu nhỏ ảnh
    ├── js/export.js         ghi PDF và ZIP
    ├── js/ui.js             thông báo, hộp thoại, menu
    ├── manifest.webmanifest cài lên màn hình chính như một ứng dụng
    └── icon.svg, icon-192.png, icon-512.png
```
