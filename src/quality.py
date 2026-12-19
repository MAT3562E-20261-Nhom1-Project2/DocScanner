"""Kiểm tra ảnh ra (bước cuối của pipeline): có tờ giấy không, ảnh có mờ không.

    from src.quality import check
    res = check(bgr, corners, score, flat)
    res["status"]    # "ok", "warn" hoặc "reject"
    res["reasons"]   # lý do cảnh báo / từ chối
    res["p_doc"]     # xác suất ảnh có tờ giấy, theo hồi quy logistic trên doc_features
    res["sharpness"] # độ nét của ảnh đã nắn (phương sai Laplacian)

Tham số của bộ phân loại và các ngưỡng nằm trong src/quality_model.json, huấn luyện bằng
scripts/train_quality.py trên tập dev.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.detect import WORK, Feats, order_corners

MODEL = Path(__file__).with_name("quality_model.json")
FEATURES = ["score", "area", "max_cos", "in_L", "in_L_std", "in_chroma", "in_white", "in_ink",
            "out_ink", "in_edges", "out_edges", "delta_e", "border_sides"]
_model = None


def _masks(q, h, w):
    """Mặt nạ phần trong tứ giác (co vào 3%) và vành ngoài sát tứ giác (rộng khoảng 4%)."""
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round(q).astype(np.int32)], 1)
    k = max(3, round(0.03 * max(h, w))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    inner = cv2.erode(inside, ker)
    ring = cv2.subtract(cv2.dilate(inside, ker), inside)
    return inner.astype(bool), ring.astype(bool)


def doc_features(bgr, corners, score):
    """Đặc trưng mô tả tứ giác dò được và vùng bên trong nó, tính trên ảnh cạnh dài WORK."""
    h0, w0 = bgr.shape[:2]
    s = WORK / max(h0, w0)
    small = cv2.resize(bgr, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    F = Feats(small)
    h, w = F.h, F.w
    if corners is None:
        return dict(zip(FEATURES, [0.0] * len(FEATURES)))
    q = order_corners(np.asarray(corners, np.float64) * s)
    inner, ring = _masks(q, h, w)
    if inner.sum() < 50:
        inner = ring = np.zeros((h, w), bool)
    L, C = F.lab[..., 0], F.chroma
    v = np.roll(q, -1, axis=0) - q
    lens = np.linalg.norm(v, axis=1) + 1e-9
    cos = max(abs(np.dot(v[i], v[i - 1])) / (lens[i] * lens[i - 1]) for i in range(4))
    edges = F.edges > 0

    def mean(a, m):
        return float(a[m].mean()) if m.any() else 0.0

    li = np.median(F.lab[inner], 0) if inner.any() else np.zeros(3)
    lr = np.median(F.lab[ring], 0) if ring.any() else np.zeros(3)
    # Cạnh nằm sát mép ảnh (tờ giấy tràn khung, hoặc tứ giác chính là khung ảnh).
    on_border = 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        mid = (a + b) / 2
        if min(mid[0], mid[1], w - 1 - mid[0], h - 1 - mid[1]) < 0.02 * max(h, w):
            on_border += 1
    area = abs(cv2.contourArea(q.astype(np.float32))) / (h * w)
    return {
        "score": float(score),
        "area": float(min(area, 1.6)),
        "max_cos": float(cos),
        "in_L": mean(L, inner) / 255.0,
        "in_L_std": float(L[inner].std() / 255.0) if inner.any() else 0.0,
        "in_chroma": mean(C, inner) / 50.0,
        "in_white": mean((L - 2 * C) > 150, inner),
        "in_ink": mean(F.ink, inner),
        "out_ink": mean(F.ink, ring),
        "in_edges": mean(edges, inner),
        "out_edges": mean(edges, ring),
        "delta_e": float(np.linalg.norm(li - lr)) / 50.0,
        "border_sides": float(on_border),
    }


def sharpness(flat):
    """Phương sai Laplacian của ảnh xám đã nắn, co về cạnh dài 1000 px để so được giữa các ảnh."""
    g = flat if flat.ndim == 2 else cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    s = 1000.0 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def high_freq_ratio(flat, cutoff=0.15):
    """Tỉ lệ năng lượng phổ Fourier nằm ngoài vòng tần số thấp (bán kính cutoff * Nyquist)."""
    g = flat if flat.ndim == 2 else cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    s = 512.0 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(g - g.mean()))
    p = np.abs(f) ** 2
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    return float(p[r > cutoff].sum() / (p.sum() + 1e-9))


def load_model():
    global _model
    if _model is None:
        _model = json.loads(MODEL.read_text(encoding="utf-8"))
    return _model


def p_document(feats, model=None):
    """Xác suất ảnh có tờ giấy theo hồi quy logistic trên đặc trưng đã chuẩn hoá."""
    m = model or load_model()
    x = (np.array([feats[k] for k in m["features"]]) - m["mean"]) / m["std"]
    return float(1.0 / (1.0 + np.exp(-(x @ np.array(m["coef"]) + m["intercept"]))))


def check(bgr, corners, score, flat=None):
    """Trạng thái của một ảnh sau khi dò và nắn: ok, warn (cần xem lại) hoặc reject."""
    m = load_model()
    if corners is None:
        return {"status": "reject", "reasons": ["không dựng được tứ giác"], "p_doc": 0.0,
                "sharpness": None}
    p = p_document(doc_features(bgr, corners, score), m)
    reasons, status = [], "ok"
    if p < m["reject_below"]:
        status = "reject"
        reasons.append(f"có vẻ không có tờ giấy (p={p:.2f})")
    elif p < m["warn_below"]:
        status = "warn"
        reasons.append(f"không chắc có tờ giấy (p={p:.2f})")
    sharp = None
    if flat is not None:
        sharp = sharpness(flat)
        if sharp < m["blur_below"] and status == "ok":
            status = "warn"
        if sharp < m["blur_below"]:
            reasons.append(f"ảnh mờ (độ nét {sharp:.0f})")
    h, w = bgr.shape[:2]
    q = np.asarray(corners, np.float64)
    if np.any(q < [-0.01 * w, -0.01 * h]) or np.any(q > [1.01 * w, 1.01 * h]):
        reasons.append("góc nằm ngoài khung ảnh")
        if status == "ok":
            status = "warn"
    return {"status": status, "reasons": reasons, "p_doc": p, "sharpness": sharp}
