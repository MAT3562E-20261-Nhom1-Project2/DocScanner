"""Kiểm tra src/detect.py trên ảnh tổng hợp có đáp án biết trước và trên một ảnh dev thật."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detect import detect  # noqa: E402


def make_scene(quad, size=(1200, 1600), seed=0):
    """Tờ giấy trắng có chữ, đặt trên nền gỗ nâu có nhiễu. quad theo toạ độ ảnh (x, y)."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = (40, 70, 120)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    img[mask > 0] = (235, 238, 240)
    # vài dòng chữ giả bên trong tờ giấy
    c = quad.mean(axis=0)
    for k in range(-6, 7):
        p1 = c + np.array([-120, 30 * k])
        p2 = c + np.array([120, 30 * k])
        cv2.line(img, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)), (30, 30, 30), 3)
    return img


def corner_err(pred, gt, size):
    """Độ lệch lớn nhất giữa các góc tương ứng, chia cho đường chéo ảnh."""
    return np.linalg.norm(pred - gt, axis=1).max() / np.hypot(*size)


def test_finds_tilted_paper():
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    pred = detect(make_scene(gt))
    assert pred is not None
    assert pred.shape == (4, 2)
    assert corner_err(pred, gt, (1200, 1600)) < 0.01


def test_corner_order_is_clockwise_from_top_left():
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    pred = detect(make_scene(gt))
    # góc 0 là góc có x+y nhỏ nhất, rồi đi theo chiều kim đồng hồ trên ảnh (y hướng xuống)
    assert np.argmin(pred.sum(axis=1)) == 0
    v1, v2 = pred[1] - pred[0], pred[2] - pred[1]
    assert v1[0] * v2[1] - v1[1] * v2[0] > 0


def test_corner_outside_frame_is_not_clamped():
    # góc dưới-trái của tờ giấy nằm ngoài khung ảnh
    gt = np.array([[250, 300], [1000, 280], [1060, 1450], [-80, 1520]], np.float64)
    pred = detect(make_scene(gt))
    assert pred is not None
    assert pred[3][0] < 0, "góc ngoài khung phải giữ toạ độ âm, không được ép về trong ảnh"
    assert corner_err(pred, gt, (1200, 1600)) < 0.02


def test_corner_hidden_by_hand_is_rebuilt():
    # một bàn tay màu da đè lên góc dưới-phải: góc phải dựng lại từ hai cạnh kề
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    img = make_scene(gt)
    cv2.ellipse(img, (900, 1380), (170, 110), 30, 0, 360, (120, 160, 215), -1)
    pred = detect(img)
    assert pred is not None
    assert corner_err(pred, gt, (1200, 1600)) < 0.02


def test_accepts_gray_and_bgra_input():
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    img = make_scene(gt)
    for x in (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)):
        pred = detect(x)
        assert pred is not None and corner_err(pred, gt, (1200, 1600)) < 0.02


def test_does_not_modify_input():
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    img = make_scene(gt)
    before = img.copy()
    detect(img)
    assert np.array_equal(img, before)


def test_coordinates_follow_original_resolution():
    # cùng một cảnh ở hai độ phân giải: toạ độ trả về phải tỉ lệ theo đúng ảnh gốc
    gt = np.array([[300, 260], [930, 330], [880, 1350], [220, 1270]], np.float64)
    img = make_scene(gt)
    big = cv2.resize(img, (2400, 3200), interpolation=cv2.INTER_LINEAR)
    pred = detect(big)
    assert corner_err(pred, gt * 2, (2400, 3200)) < 0.01


def test_real_dev_image():
    rel = "handwritten/D01_S1"                  # một ảnh thuộc tập dev
    path = ROOT / "data" / "raw" / f"{rel}.jpg"
    if not path.exists():                        # dữ liệu tải bằng scripts/download_data.py
        pytest.skip(f"chưa có {path}")
    img = cv2.imread(str(path))
    gt = np.array(json.loads((ROOT / "data" / "annotations" / f"{rel}.json")
                             .read_text(encoding="utf-8"))["corners"])
    pred = detect(img)
    a, b = pred.astype(np.float32), gt.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    iou = inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter)
    assert iou > 0.9
