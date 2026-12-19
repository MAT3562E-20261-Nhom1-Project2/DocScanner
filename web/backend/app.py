"""Backend của ứng dụng web DocScanner: phục vụ trang web và các API xử lý ảnh.

Chạy từ thư mục gốc dự án:
    python web/backend/app.py                      # http://localhost:5000
    python web/backend/app.py --host 0.0.0.0 --https
        # mở từ điện thoại cùng mạng LAN; trình duyệt chỉ cho dùng camera qua HTTPS

API (mọi ảnh gửi lên trong trường form `file`, ảnh trả về là JPEG, lỗi trả JSON {"error": ...}):
    POST /api/detect   dò 4 góc tờ giấy, trả JSON
    POST /api/warp     nắn theo 4 góc (gửi kèm hoặc tự dò), xoay về chiều đọc, trả ảnh đã nắn
    POST /api/enhance  làm sạch một ảnh đã nắn theo bộ lọc, trả ảnh
    POST /api/scan     cả pipeline trong một lần gọi, trả ảnh
"""
import argparse
import json
import mimetypes
import socket
import sys
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.detect import detect_with_score, order_corners  # noqa: E402
from src.enhance import METHODS as ENHANCE_METHODS  # noqa: E402
from src.enhance import enhance  # noqa: E402
from src.orient import orientation, rotate  # noqa: E402
from src.quality import check, load_model, sharpness  # noqa: E402
from src.scan import scan  # noqa: E402
from src.subpix import refine_edges  # noqa: E402
from src.warp import warp  # noqa: E402

FRONTEND = ROOT / "web" / "frontend"
# "none" giữ nguyên ảnh đã nắn, các tên còn lại là phương pháp của src/enhance.py
METHODS = ("none",) + ENHANCE_METHODS
ROTATIONS = (0, 90, 180, 270)
MAX_MB = 20

# Registry của Windows có thể gán .js là text/plain, khi đó trình duyệt từ chối chạy ES module.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("image/svg+xml", ".svg")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # luôn hỏi lại máy chủ, sửa frontend là thấy ngay


class BadRequest(Exception):
    """Lỗi do dữ liệu gửi lên, trả về JSON {"error": ...} với mã HTTP cho trước."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@app.errorhandler(BadRequest)
def bad_request(e):
    return jsonify(error=str(e)), e.status


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ảnh quá lớn, tối đa {MAX_MB}MB."), 413


def read_image():
    """Ảnh BGR từ trường `file` của form."""
    f = request.files.get("file")
    if f is None:
        raise BadRequest("Chưa chọn ảnh.")
    bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise BadRequest("Không đọc được file, hãy chọn ảnh JPG hoặc PNG.")
    return bgr


def read_corners(shape):
    """4 góc từ trường `corners` (JSON [[x, y] x 4], toạ độ ảnh gửi lên), None nếu không gửi."""
    raw = request.form.get("corners")
    if not raw:
        return None
    try:
        q = np.array(json.loads(raw), dtype=np.float64)
    except (ValueError, TypeError):
        raise BadRequest("corners phải là JSON dạng [[x, y], ...] gồm 4 điểm.") from None
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise BadRequest("corners phải gồm đúng 4 điểm [x, y].")
    h, w = shape[:2]
    q = np.clip(q, [-0.5 * w, -0.5 * h], [1.5 * w, 1.5 * h])
    q = order_corners(q)
    if abs(cv2.contourArea(q.astype(np.float32))) < 0.001 * w * h:
        raise BadRequest("Khung cắt quá nhỏ.")
    return q


def read_method():
    method = request.form.get("method", "auto")
    if method not in METHODS:
        raise BadRequest(f"Bộ lọc không hợp lệ: {method}")
    return method


def read_rotation():
    """Trường `rotate`: "auto" (tự nhận chiều đọc) hoặc 0, 90, 180, 270 độ theo chiều kim đồng hồ."""
    raw = request.form.get("rotate", "auto")
    if raw == "auto":
        return None
    try:
        deg = int(raw) % 360
    except ValueError:
        deg = -1
    if deg not in ROTATIONS:
        raise BadRequest("rotate phải là auto, 0, 90, 180 hoặc 270.")
    return deg


def detect_corners(bgr, refine=True):
    """(corners, score) như src.detect, kèm khớp lại cạnh ở độ phân giải gốc nếu refine."""
    corners, score = detect_with_score(bgr)
    if corners is not None and refine:
        corners = refine_edges(bgr, corners)
    return corners, score


def apply_filter(img, method):
    return img if method == "none" else enhance(img, method)


def jpeg(img, quality=92, info=None):
    """Response ảnh JPEG; info (dict) đi kèm trong header X-Scan-Info dạng JSON đã mã hoá URL."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise BadRequest("Lỗi khi mã hoá ảnh kết quả.", 500)
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    if info is not None:
        resp.headers["X-Scan-Info"] = quote(json.dumps(info, ensure_ascii=False))
    return resp


def as_list(corners):
    return None if corners is None else np.round(np.asarray(corners), 2).tolist()


@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/<path:name>")
def static_file(name):
    return send_from_directory(FRONTEND, name)


@app.post("/api/detect")
def api_detect():
    """Dò tờ giấy. Trường `fast=1` bỏ bước khớp lại cạnh (dùng cho khung xem trước của camera).

    Trả JSON: width, height của ảnh; corners (4 góc trên-trái, trên-phải, dưới-phải, dưới-trái
    hoặc null); status ("ok", "warn", "reject") và reasons theo src/quality.py; p_doc.
    """
    bgr = read_image()
    corners, score = detect_corners(bgr, refine=request.form.get("fast") != "1")
    chk = check(bgr, corners, score)
    h, w = bgr.shape[:2]
    return jsonify(width=w, height=h, corners=as_list(corners), status=chk["status"],
                   reasons=chk["reasons"], p_doc=round(chk["p_doc"], 3))


@app.post("/api/warp")
def api_warp():
    """Nắn phẳng: `corners` tuỳ chọn (không gửi thì tự dò), `rotate` mặc định auto.

    Trả ảnh JPEG đã nắn (chưa làm sạch). Header X-Scan-Info: corners đã dùng, rotation đã xoay,
    width, height, sharpness và reasons (cảnh báo ảnh mờ).
    """
    bgr = read_image()
    corners = read_corners(bgr.shape)
    deg = read_rotation()
    if corners is None:
        corners, _ = detect_corners(bgr)
        if corners is None:
            raise BadRequest("Không tìm thấy tờ giấy trong ảnh.", 422)
    flat = warp(bgr, corners)
    if deg is None:
        deg = orientation(flat)
    flat = rotate(flat, deg)
    sharp = sharpness(flat)
    reasons = []
    if sharp < load_model()["blur_below"]:
        reasons.append(f"ảnh mờ (độ nét {sharp:.0f})")
    info = {"corners": as_list(corners), "rotation": deg, "width": flat.shape[1],
            "height": flat.shape[0], "sharpness": round(sharp, 1), "reasons": reasons}
    return jpeg(flat, 95, info)


@app.post("/api/enhance")
def api_enhance():
    """Làm sạch ảnh đã nắn theo `method` (none, auto, normalize, normalize_gray, ...)."""
    bgr = read_image()
    return jpeg(apply_filter(bgr, read_method()))


@app.post("/api/scan")
def api_scan():
    """Cả pipeline trên một ảnh: dò (hoặc dùng `corners` gửi kèm), nắn, xoay chiều đọc, làm sạch.

    Ảnh không có tờ giấy (không dựng được tứ giác hoặc bước kiểm tra từ chối) trả lỗi 422.
    """
    bgr = read_image()
    method = read_method()
    corners = read_corners(bgr.shape)
    if corners is None:
        out = scan(bgr, "normalize" if method == "none" else method, orient=True, check=True)
        if out["warped"] is None or out["check"]["status"] == "reject":
            raise BadRequest("Không tìm thấy tờ giấy trong ảnh.", 422)
        result = out["warped"] if method == "none" else out["enhanced"]
    else:
        flat = warp(bgr, corners)
        flat = rotate(flat, orientation(flat))
        result = apply_filter(flat, method)
    return jpeg(result)


def lan_addresses():
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []
    return [ip for ip in ips if not ip.startswith("127.")]


def main():
    ap = argparse.ArgumentParser(description="Chạy ứng dụng web DocScanner")
    ap.add_argument("--host", default="127.0.0.1",
                    help="địa chỉ lắng nghe; 0.0.0.0 để máy khác trong mạng LAN mở được")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true",
                    help="chạy HTTPS với chứng chỉ tự ký tạo tạm (cần gói cryptography)")
    ap.add_argument("--cert", help="file chứng chỉ PEM (dùng cùng --key) thay cho chứng chỉ tạm")
    ap.add_argument("--key", help="file khoá riêng PEM của chứng chỉ")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    ssl = None
    if args.cert or args.key:
        if not (args.cert and args.key):
            raise SystemExit("--cert và --key phải đi cùng nhau")
        for f in (args.cert, args.key):
            if not Path(f).is_file():
                raise SystemExit(f"không có file {f}")
        ssl = (args.cert, args.key)
    elif args.https:
        try:
            import cryptography  # noqa: F401
        except ImportError:
            raise SystemExit("--https cần gói cryptography: pip install cryptography") from None
        ssl = "adhoc"

    scheme = "https" if ssl else "http"
    hosts = lan_addresses() if args.host == "0.0.0.0" else []
    print(f"DocScanner: {scheme}://localhost:{args.port}"
          + "".join(f"\n            {scheme}://{ip}:{args.port}" for ip in hosts))
    app.run(host=args.host, port=args.port, ssl_context=ssl, threaded=True, debug=args.debug)


if __name__ == "__main__":
    main()
