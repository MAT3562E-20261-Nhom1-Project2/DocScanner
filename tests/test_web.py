"""Kiểm tra các API của ứng dụng web (web/backend/app.py) bằng Flask test client."""
import io
import json
import sys
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web" / "backend"))
import app as web  # noqa: E402

GT = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)


def make_scene(quad=GT, size=(1200, 1600), seed=0):
    """Tờ giấy trắng có các dòng chữ giả, trên nền nâu có nhiễu."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = (40, 70, 120)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    img[mask > 0] = (235, 238, 240)
    c = quad.mean(axis=0)
    for k in range(-6, 7):
        p1, p2 = c + np.array([-120, 30 * k]), c + np.array([120, 30 * k])
        cv2.line(img, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), (30, 30, 30), 3)
    return img


def jpg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.fixture(scope="module")
def client():
    return web.app.test_client()


@pytest.fixture(scope="module")
def scene():
    return jpg(make_scene())


def post(client, url, data=None, **fields):
    if data is not None:
        fields["file"] = (io.BytesIO(data), "a.jpg")
    return client.post(url, data=fields, content_type="multipart/form-data")


def info(resp):
    return json.loads(unquote(resp.headers["X-Scan-Info"]))


def test_serves_frontend(client):
    r = client.get("/")
    assert r.status_code == 200 and b"DocScanner" in r.data
    assert client.get("/js/main.js").mimetype == "text/javascript"
    assert client.get("/manifest.webmanifest").mimetype == "application/manifest+json"
    assert client.get("/khong-co.js").status_code == 404


@pytest.mark.parametrize("fast", [False, True])
def test_detect_finds_paper(client, scene, fast):
    r = post(client, "/api/detect", scene, **({"fast": "1"} if fast else {}))
    assert r.status_code == 200
    d = r.get_json()
    assert (d["width"], d["height"]) == (1200, 1600)
    assert d["status"] in ("ok", "warn") and 0 <= d["p_doc"] <= 1
    assert np.abs(np.array(d["corners"]) - GT).max() < 25


def test_detect_blank_image(client):
    r = post(client, "/api/detect", jpg(np.full((600, 800, 3), 128, np.uint8)))
    d = r.get_json()
    assert r.status_code == 200 and (d["corners"] is None or d["status"] == "reject")


def test_warp_with_corners_and_rotation(client, scene):
    corners = json.dumps(GT.tolist())
    r0 = post(client, "/api/warp", scene, corners=corners, rotate="0")
    assert r0.status_code == 200 and r0.mimetype == "image/jpeg"
    i0 = info(r0)
    img = decode(r0.data)
    assert (img.shape[1], img.shape[0]) == (i0["width"], i0["height"])
    assert i0["rotation"] == 0 and i0["height"] > i0["width"]  # tờ giấy đứng
    assert np.allclose(i0["corners"], GT, atol=0.01)
    i90 = info(post(client, "/api/warp", scene, corners=corners, rotate="90"))
    assert i90["rotation"] == 90 and (i90["width"], i90["height"]) == (i0["height"], i0["width"])
    auto = info(post(client, "/api/warp", scene, corners=corners))
    assert auto["rotation"] in web.ROTATIONS and isinstance(auto["reasons"], list)


def test_warp_detects_when_no_corners(client, scene):
    r = post(client, "/api/warp", scene)
    assert r.status_code == 200
    assert np.abs(np.array(info(r)["corners"]) - GT).max() < 25


@pytest.mark.parametrize("method", web.METHODS)
def test_enhance_every_filter(client, scene, method):
    flat = post(client, "/api/warp", scene, corners=json.dumps(GT.tolist()), rotate="0").data
    r = post(client, "/api/enhance", flat, method=method)
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    out = decode(r.data)
    assert out.shape[:2] == decode(flat).shape[:2]


def test_scan_one_call(client, scene):
    r = post(client, "/api/scan", scene, method="adaptive")
    assert r.status_code == 200 and decode(r.data).ndim == 2
    r = post(client, "/api/scan", scene, method="none", corners=json.dumps(GT.tolist()))
    assert r.status_code == 200 and decode(r.data).ndim == 3
    r = post(client, "/api/scan", jpg(np.full((600, 800, 3), 128, np.uint8)))
    assert r.status_code == 422 and "error" in r.get_json()


@pytest.mark.parametrize("url,fields,data,msg", [
    ("/api/detect", {}, None, "Chưa chọn ảnh"),
    ("/api/detect", {}, b"khong phai anh", "Không đọc được"),
    ("/api/enhance", {"method": "xyz"}, "scene", "Bộ lọc không hợp lệ"),
    ("/api/warp", {"corners": "[[1, 2]]"}, "scene", "4 điểm"),
    ("/api/warp", {"corners": "khong phai json"}, "scene", "JSON"),
    ("/api/warp", {"corners": "[[0,0],[1,0],[1,1],[0,1]]"}, "scene", "quá nhỏ"),
    ("/api/warp", {"rotate": "45"}, "scene", "rotate"),
])
def test_bad_requests(client, scene, url, fields, data, msg):
    r = post(client, url, scene if data == "scene" else data, **fields)
    assert r.status_code == 400
    assert msg in r.get_json()["error"]


def test_too_large(client, scene):
    old = web.app.config["MAX_CONTENT_LENGTH"]
    web.app.config["MAX_CONTENT_LENGTH"] = 1000
    try:
        r = post(client, "/api/detect", scene)
    finally:
        web.app.config["MAX_CONTENT_LENGTH"] = old
    assert r.status_code == 413 and "error" in r.get_json()
