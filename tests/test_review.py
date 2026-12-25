"""Kiểm tra phần gradient đa kênh, điểm trả về của bộ dò, tiêu cự chung và các hàm đo mới."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_groups import boot, match_corners, tilt, visible_iou  # noqa: E402
from scripts.download_smartdoc import foreign_files  # noqa: E402
from scripts.enhance_quality import degrade  # noqa: E402
from scripts.focal_eval import tilted_a4  # noqa: E402
from scripts.sensitivity import TABLES, run_config  # noqa: E402
from src import detect as D  # noqa: E402
from src.enhance import _normalize  # noqa: E402
from src.scan import scan  # noqa: E402
from src.warp import PRIOR_F, aspect_ratio, pooled_focal, warp  # noqa: E402
from tests.test_extras import GT, make_scene  # noqa: E402


@pytest.mark.parametrize("grad", [(20, 0, 0), (20, 20, 0), (20, -20, 0)])
def test_fit_side_and_side_stats_agree_on_opposite_channels(grad):
    # Mép ngang y = 50, gradient theo y khác dấu giữa các kênh không được triệt tiêu nhau.
    h, w = 100, 200
    F = SimpleNamespace(h=h, w=w, edges=np.zeros((h, w), np.uint8), lab_ch=np.zeros((3, h, w), np.float32),
                        gx=np.zeros((3, h, w), np.float32), gy=np.zeros((3, h, w), np.float32))
    F.edges[50, 10:190] = 255
    for c, g in enumerate(grad):
        F.gy[c, 48:53] = g
    a, b = np.array([10.0, 52.0]), np.array([190.0, 52.0])
    cov, _, _ = D.side_stats(a, b, F, np.array([0.0, 1.0]))
    assert cov == 1.0
    p, u = D.fit_side(a, b, F)
    assert abs(p[1] - 50) < 0.01 and abs(u[1]) < 1e-6


def test_fit_side_rejects_gradient_along_the_side():
    h, w = 100, 200
    F = SimpleNamespace(h=h, w=w, edges=np.zeros((h, w), np.uint8),
                        gx=np.full((3, h, w), 20, np.float32), gy=np.zeros((3, h, w), np.float32))
    F.edges[50, 10:190] = 255
    assert D.fit_side(np.array([10.0, 52.0]), np.array([190.0, 52.0]), F) is None


@pytest.mark.parametrize("seed", range(3))
def test_returned_score_belongs_to_returned_quad(seed):
    img = make_scene(seed=seed)
    q, sc = D.detect_with_score(img)
    s = D.WORK / max(img.shape[:2])
    small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    assert sc == pytest.approx(D.quad_score(q * s, D.Feats(small)), abs=1e-9)


def test_run_config_restores_constants():
    img = make_scene()
    before = {k: getattr(D, k) for t in TABLES.values() for c, _ in t.values() for k in c}
    for constants, kwargs in TABLES["mau"].values():
        q, _ = run_config(img, constants, kwargs)
        assert q is not None
    assert before == {k: getattr(D, k) for k in before}


@pytest.mark.parametrize("f", [0.65, 0.75, 0.95])
def test_pooled_focal_recovers_shared_focal(f):
    # 2 trên 20 tứ giác dò sai (xấp xỉ tỉ lệ trượt của bộ dò) thường không làm lệch kết quả; tính
    # trên nhiều lần lấy mẫu vì một tứ giác sai rất nặng vẫn có thể kéo lệch một lần cụ thể.
    dev = []
    for seed in range(15):
        rng = np.random.default_rng(seed)
        views = [tilted_a4(t, s, f=f) for t, s in zip(rng.uniform(15, 45, 20), rng.uniform(10, 80, 20))]
        assert pooled_focal(views) == pytest.approx(f, abs=0.005)
        bad = [(q + rng.normal(0, 60, q.shape), shape) for q, shape in views[:2]]
        dev.append(abs(pooled_focal(views[2:] + bad) - f))
    assert np.median(dev) < 0.01 and np.mean(np.array(dev) < 0.05) >= 0.85


def test_pooled_focal_without_information():
    assert pooled_focal([]) == PRIOR_F
    assert pooled_focal([tilted_a4(0, 0)] * 5) == PRIOR_F


def test_focal_error_grows_with_tilt():
    err = []
    for t in (0, 15, 30, 45):
        q, shape = tilted_a4(t, 0)
        r = aspect_ratio(q, shape, 0.90)
        err.append(abs(max(r, 1 / r) / np.sqrt(2) - 1))
    assert err[0] < 1e-6 and err == sorted(err) and err[-1] == pytest.approx(0.1045, abs=1e-3)


def test_scan_with_found_corners_and_focal():
    img = make_scene()
    base = scan(img)
    again = scan(img, found=D.detect_with_score(img))
    assert np.array_equal(base["warped"], again["warped"])
    other = scan(img, focal=1.0)["warped"]
    assert other.shape != base["warped"].shape or not np.array_equal(other, base["warped"])


def test_warp_interpolations_differ_only_in_sampling():
    img = make_scene()
    a, b = warp(img, GT), warp(img, GT, interp=cv2.INTER_NEAREST)
    assert a.shape == b.shape and not np.array_equal(a, b)


def test_common_background_keeps_color_cast():
    # Giấy ngả vàng đều: chia từng kênh đưa về trắng, chia chung giữ sắc vàng.
    img = np.full((400, 300, 3), (180, 215, 230), np.uint8)
    each, common = _normalize(img), _normalize(img, common=True)
    assert np.ptp(each[200, 150].astype(int)) <= 1
    assert np.ptp(common[200, 150].astype(int)) > 30


def test_degrade_is_reproducible_and_darker():
    page = np.full((400, 300, 3), 255, np.uint8)
    a = degrade(page, 0.4, (1, 1, 1), np.random.default_rng(1))
    b = degrade(page, 0.4, (1, 1, 1), np.random.default_rng(1))
    assert np.array_equal(a, b) and a.min() < 120 < a.max()


def test_tilt_matches_camera_model():
    for t in (10, 30, 45):
        q, shape = tilted_a4(t, 25)
        assert tilt(q, shape) == pytest.approx(t, abs=0.1)


def test_visible_iou_ignores_part_outside_frame():
    g = np.array([[-50, 10], [80, 10], [80, 90], [-50, 90]], float)
    p = g.copy()
    p[[0, 3], 0] = -20
    assert visible_iou(p, g, 100, 100) == pytest.approx(1.0)
    assert np.allclose(match_corners(np.roll(p, 1, axis=0), g), [30, 0, 0, 30])


def test_boot_is_by_document():
    rows = [dict(doc=d, ok=True) for d in "abcdefg" for _ in range(4)]
    lo, hi, n = boot(rows)
    assert n == 7 and hi == 100 and lo == pytest.approx(100 * 0.025 ** (1 / 7))
    rows[0]["ok"] = rows[1]["ok"] = False
    lo, hi, _ = boot(rows)
    assert lo < 100 * 26 / 28 < hi


def test_download_smartdoc_refuses_foreign_files(tmp_path):
    for name in ("letter/letter001_bg01_f0001.jpg", "letter/anh_cua_toi.jpg"):
        p = tmp_path / "raw" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert [p.name for p in foreign_files(tmp_path)] == ["anh_cua_toi.jpg"]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "download_smartdoc.py"), "--out", str(tmp_path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode != 0 and (tmp_path / "raw" / "letter" / "anh_cua_toi.jpg").exists()
