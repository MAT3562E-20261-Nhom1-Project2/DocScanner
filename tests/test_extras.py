"""Kiểm tra các phần thêm quanh pipeline: bộ dò đối chứng, tinh chỉnh góc, xoay chiều đọc,
khổ giấy, kiểm tra ảnh ra, quét cả thư mục và các hàm đo dùng chung."""
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.common import score_quad, smartdoc_ji  # noqa: E402
from scripts.robustness import LEVELS, degrade  # noqa: E402
from scripts.tess import cer, levenshtein, normalize_text, wer  # noqa: E402
from scripts.train_quality import background_crop  # noqa: E402
from scripts.warp_quality import corner_residual  # noqa: E402
from src.baselines import detect_contour, detect_hough  # noqa: E402
from src.orient import line_direction, orientation, profile_score, rotate  # noqa: E402
from src.papersize import page_pixels, snap_ratio  # noqa: E402
from src.quality import check, high_freq_ratio, sharpness  # noqa: E402
from src.scan import scan  # noqa: E402
from src.subpix import refine_edges, refine_harris, refine_subpix  # noqa: E402

GT = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)


def make_scene(quad=GT, size=(1200, 1600), seed=0, bg=(40, 70, 120)):
    """Tờ giấy trắng có các dòng chữ giả, trên nền nâu có nhiễu."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = bg
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    img[mask > 0] = (235, 238, 240)
    c = quad.mean(axis=0)
    for k in range(-6, 7):
        p1, p2 = c + np.array([-120, 30 * k]), c + np.array([120, 30 * k])
        cv2.line(img, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), (30, 30, 30), 3)
    return img


def text_page(h=1400, w=1000):
    """Trang chữ (Hershey) xuôi chiều: nhiều dòng, có chữ hoa, nét lên nhiều hơn nét xuống
    như văn bản thường gặp."""
    img = np.full((h, w, 3), 245, np.uint8)
    lines = ["The old Bank of Hanoi was built in the Fall", "Students hand in the third Report at the end",
             "All details of the method are in the Table", "The black sheet is then rotated to the left"]
    y = 90
    while y < h - 60:
        cv2.putText(img, lines[(y // 45) % len(lines)], (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                    (25, 25, 25), 2, cv2.LINE_AA)
        y += 45
    return img


def corner_err(pred, gt):
    return np.linalg.norm(np.asarray(pred) - gt, axis=1).max()


# ---------- bộ dò đối chứng ----------

@pytest.mark.parametrize("fn", [detect_contour, detect_hough])
def test_baselines_find_clean_paper(fn):
    pred = fn(make_scene())
    assert pred is not None and pred.shape == (4, 2)
    assert corner_err(pred, GT) < 25


@pytest.mark.parametrize("fn", [detect_contour, detect_hough])
def test_baselines_on_blank_image(fn):
    out = fn(np.full((600, 800, 3), 128, np.uint8))
    assert out is None or out.shape == (4, 2)


# ---------- tinh chỉnh góc ----------

@pytest.mark.parametrize("fn", [refine_edges, refine_subpix, refine_harris])
def test_refinement_moves_noisy_corners_closer(fn):
    img = make_scene()
    noisy = GT + np.array([[4, -3], [-3, 4], [3, 3], [-4, -2]], np.float64)
    out = fn(img, noisy)
    assert out.shape == (4, 2)
    assert np.linalg.norm(out - GT, axis=1).mean() < np.linalg.norm(noisy - GT, axis=1).mean()


def test_refine_edges_keeps_corner_outside_frame():
    gt = np.array([[250, 300], [1000, 280], [1060, 1450], [-80, 1520]], np.float64)
    img = make_scene(gt)
    out = refine_edges(img, gt + 2)
    assert out[3, 0] < 0
    assert corner_err(out, gt) < 8


# ---------- xoay chiều đọc ----------

def test_rotate_is_clockwise_and_cycles():
    img = np.zeros((2, 3), np.uint8)
    img[0, 0] = 255
    r = rotate(img, 90)
    assert r.shape == (3, 2) and r[0, 1] == 255          # góc trên-trái sang trên-phải
    assert np.array_equal(rotate(rotate(img, 90), 270), img)
    assert rotate(img, 0) is img


def test_line_direction_and_profile_score():
    page = text_page()
    horiz, ratio = line_direction(page)
    assert horiz and ratio > 1
    assert not line_direction(rotate(page, 90))[0]
    assert profile_score(page) > 0 > profile_score(rotate(page, 180))


@pytest.mark.parametrize("k", [0, 90, 180, 270])
def test_orientation_recovers_rotation(k):
    page = text_page()
    img = rotate(page, k)
    want = (360 - k) % 360
    assert orientation(img, method="profile") == want
    assert orientation(img, method="hog") == want


# ---------- khổ giấy ----------

def test_snap_ratio():
    assert snap_ratio(1 / 1.40)[0] == "A"
    name, r = snap_ratio(1.42)
    assert name == "A" and r == pytest.approx(math.sqrt(2))
    assert snap_ratio(1 / 1.30) == ("Letter", pytest.approx(8.5 / 11))
    assert snap_ratio(2.6) == (None, 2.6)                 # hoá đơn: giữ nguyên
    assert snap_ratio(1.0)[0] is None


def test_page_pixels():
    assert page_pixels("A4", 300) == (2480, 3508)
    assert page_pixels("A4", 300, landscape=True) == (3508, 2480)


# ---------- kiểm tra ảnh ra ----------

def test_check_accepts_paper_and_rejects_empty_background():
    img = make_scene()
    out = scan(img, check=True)
    assert out["check"]["status"] == "ok", out["check"]
    rng = np.random.default_rng(1)
    bg = cv2.add(np.full((1600, 1200, 3), (40, 70, 120), np.uint8),
                 rng.integers(0, 25, (1600, 1200, 3), dtype=np.uint8))
    out = scan(bg, check=True)
    assert out["check"]["status"] == "reject"


def test_sharpness_drops_with_blur():
    page = text_page()
    blurred = cv2.GaussianBlur(page, (0, 0), 4)
    assert sharpness(blurred) < 0.2 * sharpness(page)
    assert high_freq_ratio(blurred) < high_freq_ratio(page)


def test_check_flags_blurred_page():
    img = make_scene()
    res = check(img, GT, 0.9, cv2.GaussianBlur(text_page(), (0, 0), 6))
    assert res["status"] in ("warn", "reject")
    assert any("mờ" in r for r in res["reasons"])


def test_check_without_corners():
    res = check(make_scene(), None, 0.0)
    assert res["status"] == "reject"


# ---------- scan với các bước thêm ----------

def test_scan_defaults_unchanged_and_options():
    img = make_scene()
    base = scan(img)
    assert base["rotation"] == 0 and base["paper"] is None and base["check"] is None
    out = scan(img, method="auto", orient=True, paper="A4", dpi=100)
    assert out["enhanced"] is not None
    if out["paper"] == "A":
        h, w = out["warped"].shape[:2]
        assert (w, h) in (page_pixels("A4", 100), page_pixels("A4", 100, landscape=True))


def test_scan_folder_end_to_end(tmp_path):
    src = tmp_path / "ảnh"
    (src / "con").mkdir(parents=True)
    cv2.imencode(".jpg", make_scene())[1].tofile(str(src / "trang 1.jpg"))
    cv2.imencode(".png", make_scene(seed=3))[1].tofile(str(src / "con" / "trang2.png"))
    (src / "ghi_chu.txt").write_text("không phải ảnh", encoding="utf-8")
    out = tmp_path / "ra"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "scan_folder.py"), str(src),
                        "--out", str(out), "--pdf", "tai_lieu.pdf", "--dpi", "100"],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert (out / "trang 1.png").exists() and (out / "con" / "trang2.png").exists()
    assert (out / "tai_lieu.pdf").read_bytes()[:5] == b"%PDF-"
    log = (out / "log.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(log) == 3


# ---------- hàm đo ----------

def test_levenshtein_and_rates():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3 and levenshtein("abc", "abc") == 0
    assert cer("abcd", "abcd") == 0 and cer("abcd", "abxd") == pytest.approx(0.25)
    assert wer("một hai ba", "một hai bốn") == pytest.approx(1 / 3)
    assert normalize_text("TIP $______\n----  a   b") == "TIP $ a b"


def test_degrade_moves_labels_with_rotation_and_scale():
    img = make_scene()
    rng = np.random.default_rng(0)
    for kind in ("rotate", "scale"):
        level = LEVELS[kind][2]
        out, q = degrade(img, GT, kind, level, rng)
        mask = np.zeros(out.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(q).astype(np.int32)], 255)
        inside = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[cv2.erode(mask, np.ones((9, 9))) > 0]
        assert np.median(inside) > 200                      # nhãn mới vẫn trùng tờ giấy
    out, q = degrade(img, GT, "gauss", 0, rng)
    assert np.array_equal(out, img) and np.array_equal(q, GT)


def test_background_crop_avoids_paper():
    small = np.array([[600, 700], [1100, 750], [1080, 1500], [580, 1450]], np.float64)
    img = make_scene(small)
    crop = background_crop(img, small)
    assert crop.shape[0] >= 300 and crop.shape[1] >= 300
    assert np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) < 150


def test_corner_residual_zero_for_pure_scaling():
    H = np.diag([2.0, 2.0, 1.0])
    assert corner_residual(H, (100, 50), (200, 100)) == pytest.approx(0, abs=1e-6)
    R = np.array([[0, -2, 200], [2, 0, 0], [0, 0, 1]], np.float64)   # xoay 90 độ rồi co giãn
    assert corner_residual(R, (100, 50), (100, 200)) == pytest.approx(0, abs=1e-6)


def test_score_quad_and_smartdoc_ji():
    lab = {"corners": GT.tolist(), "width": 1200, "height": 1600}
    iou, err, ji = score_quad(GT, lab)
    assert iou == pytest.approx(1) and err == pytest.approx(0) and math.isnan(ji)
    lab_sd = {**lab, "model_size": [2100.0, 2970.0], "source": "smartdoc"}
    assert smartdoc_ji(GT, lab_sd) == pytest.approx(1, abs=1e-6)
    assert score_quad(None, lab)[0] == 0


def test_quad_iou_with_shared_edges():
    from scripts.eval import quad_iou
    r = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], np.float64)
    assert quad_iou(r, r) == pytest.approx(1)
    assert quad_iou(r, r[::-1]) == pytest.approx(1)              # thứ tự đỉnh ngược chiều
    assert quad_iou(r, r + [1, 0]) == pytest.approx(2 / 6)       # chung hai cạnh nằm ngang
    assert quad_iou(r, r + [5, 0]) == 0
