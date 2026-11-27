"""Web đơn giản: upload ảnh, bấm Scan, nhận lại ảnh đã quét.

Chạy từ thư mục gốc dự án:
    python web/backend/app.py
rồi mở http://localhost:5000
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.scan import scan  # noqa: E402

FRONTEND = ROOT / "web" / "frontend"
METHODS = ("normalize", "adaptive")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20MB


@app.get("/")
def index():
    """Trang web."""
    return send_from_directory(FRONTEND, "index.html")


@app.post("/api/scan")
def api_scan():
    """Nhận form gồm file ảnh và method, trả về ảnh JPEG đã quét hoặc JSON {"error": ...}."""
    f = request.files.get("file")
    if f is None:
        return jsonify(error="Chưa chọn ảnh."), 400
    method = request.form.get("method", "normalize")
    if method not in METHODS:
        return jsonify(error=f"Kiểu làm sạch không hợp lệ: {method}"), 400

    bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="Không đọc được file, hãy chọn ảnh JPG hoặc PNG."), 400

    out = scan(bgr, method)
    if out["enhanced"] is None:
        return jsonify(error="Không tìm thấy tờ giấy trong ảnh."), 422

    ok, buf = cv2.imencode(".jpg", out["enhanced"], [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return jsonify(error="Lỗi khi mã hoá ảnh kết quả."), 500
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.errorhandler(413)
def too_large(_):
    """Ảnh vượt MAX_CONTENT_LENGTH."""
    return jsonify(error="Ảnh quá lớn, tối đa 20MB."), 413


if __name__ == "__main__":
    app.run()
