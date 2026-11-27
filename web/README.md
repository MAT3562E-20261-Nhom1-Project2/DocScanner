# Web DocScanner

Upload ảnh, bấm **Scan**, xem kết quả và bấm **Tải về**.

## Chạy

Từ thư mục gốc dự án, sau khi cài thư viện theo `README.md`:

```bash
python web/backend/app.py
```

Mở http://localhost:5000

## Chạy bằng Docker

`Dockerfile` ở thư mục gốc đóng gói cả backend và frontend vào một image (Flask phục vụ luôn
trang HTML, chạy bằng gunicorn). Thư mục `data/`, `docs/`, `tests/` không được đưa vào image.

```bash
docker build -t docscanner .
docker run --rm -p 5000:5000 docscanner
```

Mở http://localhost:5000

## Cấu trúc

- `backend/app.py`: Flask. `GET /` trả trang web, `POST /api/scan` nhận `file` (ảnh) và `method`
  (`normalize` giữ màu, hoặc `adaptive` đen trắng), trả về ảnh JPG. Lỗi trả JSON `{"error": ...}`.
- `frontend/index.html`: một trang HTML + JS thuần, không cần build.
- Xử lý ảnh gọi `src/scan.py`, tức `detect → warp → enhance`.

Ảnh tối đa 20MB. Không tìm thấy tờ giấy thì trả lỗi 422.
