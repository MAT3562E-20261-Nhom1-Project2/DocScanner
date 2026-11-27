"""Kiểm tra src/warp.py bằng tờ giấy chiếu qua camera lỗ kim với tiêu cự và góc nghiêng biết trước."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.warp import aspect_ratio, estimate_focal, output_size, warp  # noqa: E402

IMG_W, IMG_H = 960, 1280


def rot(ax, ay, az):
    """Ma trận quay theo ba góc (độ) quanh trục x, y, z."""
    ax, ay, az = np.radians([ax, ay, az])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def project(w, h, f_rel, angles, dist=2.5, shift=(0.0, 0.0)):
    """Chiếu tờ giấy w x h (mét) qua camera lỗ kim, điểm chính ở tâm ảnh.

    f_rel là tiêu cự theo đơn vị cạnh dài ảnh, giống quy ước trong src/warp.py.
    Trả về 4 góc ảnh theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái.
    """
    f = f_rel * max(IMG_W, IMG_H)
    paper = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                      [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    pts = paper @ rot(*angles).T + [shift[0], shift[1], dist]
    return np.stack([f * pts[:, 0] / pts[:, 2] + IMG_W / 2,
                     f * pts[:, 1] / pts[:, 2] + IMG_H / 2], axis=1)


CASES = [
    ((0.210, 0.297), (35, 0, 0)),       # A4 dọc, ngả ra sau như chụp trên bàn
    ((0.210, 0.297), (25, 20, 8)),      # nghiêng cả hai chiều, xoay nhẹ
    ((0.297, 0.210), (-30, 15, -5)),    # A4 ngang
    ((0.080, 0.250), (40, -10, 3)),     # hoá đơn dài
    ((0.170, 0.240), (10, 35, 0)),      # sách, nghiêng ngang
]


@pytest.mark.parametrize("size,angles", CASES)
def test_ratio_exact_with_true_focal(size, angles):
    q = project(*size, 0.75, angles, dist=0.6)
    r = aspect_ratio(q, (IMG_H, IMG_W), focal=0.75)
    assert r == pytest.approx(size[0] / size[1], rel=1e-6)


@pytest.mark.parametrize("size,angles", CASES[1:])
def test_focal_recovered_when_perspective_strong(size, angles):
    q = project(*size, 0.75, angles, dist=0.6)
    assert estimate_focal(q, (IMG_H, IMG_W)) == pytest.approx(0.75, rel=1e-6)
    assert aspect_ratio(q, (IMG_H, IMG_W), focal="auto") == pytest.approx(size[0] / size[1], rel=1e-6)


@pytest.mark.parametrize("size,angles", CASES)
@pytest.mark.parametrize("f_true", [0.6, 0.9, 1.0])
def test_default_beats_naive(size, angles, f_true):
    """Camera thật có f khác mặc định thì tỉ lệ lệch đi, nhưng vẫn phải tốt hơn hẳn naive."""
    q = project(*size, f_true, angles, dist=0.6)
    true = size[0] / size[1]
    w, h = output_size(q, (IMG_H, IMG_W), "zhang")
    wn, hn = output_size(q, (IMG_H, IMG_W), "naive")
    err = abs(w / h - true) / true
    err_naive = abs(wn / hn - true) / true
    assert err < 0.6 * err_naive


def test_one_vanishing_point_has_no_focal():
    """Chỉ ngả ra sau thì hai cạnh ngang song song, 4 góc không đủ để suy ra f."""
    q = project(0.21, 0.297, 0.75, (35, 0, 0), dist=0.6)
    assert estimate_focal(q, (IMG_H, IMG_W)) is None


def test_fronto_parallel():
    """Chụp thẳng: phương trình không còn chứa f, phải ra đúng tỉ lệ chứ không chia cho 0."""
    q = np.array([[100, 200], [700, 200], [700, 1048.5], [100, 1048.5]], dtype=float)
    assert estimate_focal(q, (IMG_H, IMG_W)) is None
    assert aspect_ratio(q, (IMG_H, IMG_W)) == pytest.approx(600 / 848.5)
    assert aspect_ratio(q, (IMG_H, IMG_W), focal="auto") == pytest.approx(600 / 848.5)
    assert output_size(q, (IMG_H, IMG_W)) == (600, 848)


def test_one_pair_parallel():
    """Chỉ ngả ra sau, hai cạnh dọc không song song nhưng hai cạnh ngang thì song song."""
    q = project(0.21, 0.297, 0.75, (35, 0, 0), dist=0.6)
    assert aspect_ratio(q, (IMG_H, IMG_W)) == pytest.approx(0.21 / 0.297, rel=1e-6)


def make_scene():
    """Ảnh có một tờ giấy kẻ ô vuông chụp nghiêng, kèm 4 góc thật."""
    w, h, cell = 840, 1188, 84                       # A4, ô vuông 84px
    flat = np.full((h, w, 3), 255, np.uint8)
    for x in range(0, w + 1, cell):
        cv2.line(flat, (x, 0), (x, h), (0, 0, 0), 3)
    for y in range(0, h + 1, cell):
        cv2.line(flat, (0, y), (w, y), (0, 0, 0), 3)
    q = project(0.21, 0.297, 0.75, (35, 10, 5), dist=0.6)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, q.astype(np.float32))
    scene = cv2.warpPerspective(flat, M, (IMG_W, IMG_H), borderValue=(60, 90, 120))
    return scene, q


def test_warp_output_keeps_squares_square():
    scene, q = make_scene()
    out = warp(scene, q)
    h, w = out.shape[:2]
    assert w / h == pytest.approx(840 / 1188, rel=0.01)

    # Đo kích thước ô vuông trong ảnh ra theo hai chiều.
    dark = (cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) < 128)
    cols = np.flatnonzero(dark.mean(axis=0) > 0.5)
    rows = np.flatnonzero(dark.mean(axis=1) > 0.5)
    gx = np.diff(cols[np.r_[True, np.diff(cols) > 5]]).mean()
    gy = np.diff(rows[np.r_[True, np.diff(rows) > 5]]).mean()
    assert gx / gy == pytest.approx(1.0, rel=0.02)


def test_naive_stretches_text():
    scene, q = make_scene()
    h, w = warp(scene, q, method="naive").shape[:2]
    assert abs(w / h - 840 / 1188) / (840 / 1188) > 0.05


def test_input_not_modified():
    scene, q = make_scene()
    before, qb = scene.copy(), q.copy()
    warp(scene, q)
    assert np.array_equal(scene, before)
    assert np.array_equal(q, qb)


def test_corners_outside_frame():
    scene, _ = make_scene()
    q = np.array([[-80, -40], [1010, 30], [990, 1330], [-20, 1300]], dtype=float)
    out = warp(scene, q)
    assert out.ndim == 3 and out.dtype == np.uint8
    assert out[:5, :5].max() == 0             # góc nằm ngoài ảnh gốc thành màu đen


def test_accepts_list_and_float32():
    scene, q = make_scene()
    a = warp(scene, q.tolist())
    b = warp(scene, q.astype(np.float32))
    assert a.shape == b.shape


def test_grayscale_input():
    scene, q = make_scene()
    out = warp(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), q)
    assert out.ndim == 2


def test_bad_corners():
    scene, _ = make_scene()
    with pytest.raises(ValueError):
        warp(scene, [[0, 0], [1, 0], [1, 1]])
    with pytest.raises(ValueError):
        warp(scene, [[0, 0], [1, 0], [1, np.nan], [0, 1]])
    with pytest.raises(ValueError):
        warp(scene, np.zeros((4, 2)), method="abc")


def test_size_capped():
    """Góc ngoài khung rất xa thì ảnh ra không được phình to vô hạn."""
    q = np.array([[-5000, -5000], [6000, -5000], [6000, 7000], [-5000, 7000]], dtype=float)
    w, h = output_size(q, (IMG_H, IMG_W))
    assert max(w, h) <= 1.5 * IMG_H + 1
