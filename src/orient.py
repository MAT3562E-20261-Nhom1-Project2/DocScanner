"""Xoay ảnh tờ giấy đã nắn về chiều đọc; xem docs/warp.md.

    from src.orient import orientation, rotate
    deg = orientation(flat)          # 0, 90, 180 hoặc 270: góc cần xoay theo chiều kim đồng hồ
    upright = rotate(flat, deg)

Hai bước:
1. Dòng chữ nằm ngang hay dọc (line_direction): dòng chữ nằm ngang làm hồ sơ chiếu theo hàng
   của ảnh mực dao động mạnh (dòng chữ xen khoảng trắng), hồ sơ theo cột thì phẳng hơn.
   Dọc thì xoay 90 độ cho dòng chữ nằm ngang.
2. Xuôi hay ngược 180 độ (is_upside_down), hai cách để so sánh:
   "profile": trong mỗi dòng chữ, phần mực nằm trên dải chữ thường (nét lên của b, d, h, chữ
       hoa, dấu tiếng Việt) nhiều hơn phần nằm dưới (nét xuống của g, p, y).
   "hog": HOG trên các mảnh 32 x 64 cắt dọc theo từng dòng chữ, phân loại xuôi/ngược bằng
       SVM tuyến tính huấn luyện sẵn (scripts/train_orient.py, trọng số trong
       src/orient_hog.npz). HOG không bất biến khi xoay nên phân biệt được chữ xuôi với chữ
       ngược.
"""
from pathlib import Path

import cv2
import numpy as np

from src.enhance import _normalize

ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
SIDE = 1000          # chuẩn hoá ảnh về cạnh dài này trước khi phân tích
PATCH = 64           # bề rộng mảnh ảnh cho HOG
LINE_H = 32          # dòng chữ được co về chiều cao này
MODEL = Path(__file__).with_name("orient_hog.npz")
_svm = None


def rotate(img, deg):
    """Xoay ảnh deg độ theo chiều kim đồng hồ (deg là bội của 90)."""
    deg = int(deg) % 360
    return img if deg == 0 else cv2.rotate(img, ROT[deg])


def _prepare(img):
    """(ảnh xám đã khử nền, mặt nạ mực) ở cỡ cạnh dài SIDE, bỏ 4% viền."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    m = (round(0.04 * gray.shape[0]), round(0.04 * gray.shape[1]))
    gray = _normalize(gray[m[0]:gray.shape[0] - m[0], m[1]:gray.shape[1] - m[1]])
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Mảng tối lớn (hình in, bóng) không phải chữ: bỏ thành phần liên thông quá lớn.
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big = np.zeros(n, bool)
    big[1:] = (st[1:, cv2.CC_STAT_HEIGHT] > 0.05 * SIDE) | (st[1:, cv2.CC_STAT_WIDTH] > 0.3 * SIDE)
    ink[big[lab]] = 0
    return gray, ink


def _profile_strength(p):
    """Độ dao động của hồ sơ chiếu: năng lượng sai phân so với bình phương trung bình."""
    p = cv2.GaussianBlur(p.astype(np.float32).reshape(-1, 1), (1, 5), 0).ravel()
    return float(np.mean(np.diff(p) ** 2) / (np.mean(p) ** 2 + 1e-9))


def line_direction(img):
    """True nếu dòng chữ nằm ngang. Kèm tỉ số độ dao động hàng / cột (lớn hơn 1 là ngang)."""
    _, ink = _prepare(img)
    r = _profile_strength(ink.mean(axis=1))
    c = _profile_strength(ink.mean(axis=0))
    return r >= c, r / max(c, 1e-9)


def _text_lines(ink):
    """Các dải hàng chứa một dòng chữ: (y0, y1) theo hồ sơ chiếu hàng."""
    p = ink.mean(axis=1)
    on = p > max(0.02, 0.15 * np.percentile(p, 95))
    lines, y = [], 0
    while y < len(on):
        if on[y]:
            y0 = y
            while y < len(on) and on[y]:
                y += 1
            if y - y0 >= 4:
                lines.append((y0, y))
        y += 1
    return lines


def profile_score(img):
    """Điểm xuôi chiều theo bất đối xứng trên/dưới của dòng chữ: dương là xuôi, âm là ngược.

    Ảnh phải có dòng chữ nằm ngang. Trong mỗi dòng, dải chữ thường là các hàng có mật độ mực
    từ một nửa cực đại của dòng trở lên; so mực phía trên dải với mực phía dưới dải.
    """
    _, ink = _prepare(img)
    total, weight = 0.0, 0.0
    for y0, y1 in _text_lines(ink):
        # Tách theo từng cột chữ: dùng cả dòng là đủ vì bất đối xứng cộng dồn theo chiều ngang.
        p = ink[y0:y1].mean(axis=1)
        core = np.nonzero(p >= 0.5 * p.max())[0]
        above, below = p[:core[0]].sum(), p[core[-1] + 1:].sum()
        w = p.sum()
        total += w * (above - below) / (above + below + 1e-6)
        weight += w
    return total / weight if weight else 0.0


def text_patches(img, max_patches=200, rng=None):
    """Các mảnh LINE_H x PATCH cắt dọc theo từng dòng chữ, dòng được co về cao LINE_H.

    Căn mảnh theo dòng chữ thì nét lên (phía trên) và nét xuống (phía dưới) luôn rơi vào cùng
    một vùng của mảnh, nên HOG mới thấy được sự bất đối xứng trên/dưới.
    """
    gray, ink = _prepare(img)
    out = []
    for y0, y1 in _text_lines(ink):
        h = y1 - y0
        if h < 6 or h > 80:
            continue
        pad = max(2, h // 4)
        a, b = y0 - pad, y1 + pad
        if a < 0 or b > gray.shape[0]:
            continue
        s = LINE_H / (b - a)
        w = max(PATCH, round(gray.shape[1] * s))
        band = cv2.resize(gray[a:b], (w, LINE_H), interpolation=cv2.INTER_AREA)
        bink = cv2.resize(ink[a:b].astype(np.float32), (w, LINE_H), interpolation=cv2.INTER_AREA)
        for x in range(0, w - PATCH + 1, PATCH // 2):
            if 0.08 <= bink[:, x:x + PATCH].mean() <= 0.6:
                out.append(band[:, x:x + PATCH])
    if len(out) > max_patches:
        rng = rng or np.random.default_rng(0)
        out = [out[i] for i in sorted(rng.choice(len(out), max_patches, replace=False))]
    return out


def hog_features(patches, chunk=1000):
    """HOG của từng mảnh LINE_H x PATCH (Dalal & Triggs): gradient sai phân trung tâm, 9 hướng
    không dấu trên 0-180 độ, ô 8x8 pixel, khối 2x2 ô trượt từng ô, chuẩn hoá L2-Hys."""
    nb, cell = 9, 8
    cy, cx = LINE_H // cell, PATCH // cell
    out = []
    for k in range(0, len(patches), chunk):
        P = np.stack(patches[k:k + chunk]).astype(np.float32)
        gx = np.zeros_like(P)
        gy = np.zeros_like(P)
        gx[:, :, 1:-1] = P[:, :, 2:] - P[:, :, :-2]
        gy[:, 1:-1, :] = P[:, 2:, :] - P[:, :-2, :]
        mag = np.hypot(gx, gy)
        b = (np.floor(np.mod(np.arctan2(gy, gx), np.pi) / (np.pi / nb)).astype(np.int64)) % nb
        n = len(P)
        # cộng độ lớn gradient vào nhóm hướng của từng ô
        cid = (np.arange(LINE_H)[:, None] // cell) * cx + np.arange(PATCH)[None, :] // cell
        idx = (np.arange(n)[:, None, None] * (cy * cx) + cid[None]) * nb + b
        hist = np.bincount(idx.ravel(), mag.ravel(), n * cy * cx * nb).reshape(n, cy, cx, nb)
        hist /= cell * cell
        blocks = np.concatenate([hist[:, i:cy - 1 + i, j:cx - 1 + j] for i in (0, 1) for j in (0, 1)], -1)
        v = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1e-10)
        v = np.minimum(v, 0.2)
        v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-10)
        out.append(v.reshape(n, -1))
    if not out:
        return np.zeros((0, (cy - 1) * (cx - 1) * 4 * nb), np.float32)
    return np.vstack(out).astype(np.float32)


def hog_score(img):
    """Điểm xuôi chiều theo HOG + SVM: trung bình giá trị quyết định trên các mảnh chữ."""
    global _svm
    if _svm is None:
        if not MODEL.exists():
            raise FileNotFoundError(f"chưa có {MODEL}, chạy scripts/train_orient.py")
        z = np.load(MODEL)
        _svm = (z["w"], float(z["b"]))
    patches = text_patches(img)
    if not patches:
        return 0.0
    w, b = _svm
    return float(np.mean(hog_features(patches) @ w + b))


def is_upside_down(img, method="hog"):
    """Ảnh có dòng chữ nằm ngang đang bị ngược 180 độ hay không."""
    score = hog_score(img) if method == "hog" else profile_score(img)
    return score < 0


def orientation(img, method="hog"):
    """Góc (0, 90, 180, 270) cần xoay theo chiều kim đồng hồ để chữ đứng thẳng."""
    horizontal, _ = line_direction(img)
    base = 0 if horizontal else 90
    return (base + (180 if is_upside_down(rotate(img, base), method) else 0)) % 360
