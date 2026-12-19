"""Tinh chỉnh 4 góc tờ giấy ở độ phân giải gốc, sau khi đã dò ở ảnh thu nhỏ.

    from src.subpix import refine_edges
    corners = refine_edges(bgr, corners)

Bộ dò làm việc trên ảnh cạnh dài 640 px, nên với ảnh 1920 px mỗi pixel lúc dò bằng 3 pixel
ảnh gốc. refine_edges khớp lại từng cạnh trên ảnh gốc:
1. Lấy mẫu dọc cạnh; tại mỗi điểm, lấy hồ sơ độ sáng theo pháp tuyến (nội suy song tuyến),
   tìm vị trí đạo hàm lớn nhất và nội suy parabol để có vị trí dưới pixel.
2. Khớp đường thẳng qua các điểm đó bằng RANSAC rồi bình phương nhỏ nhất.
3. Góc mới là giao điểm hai cạnh kề. Cạnh khớp không đủ tin cậy thì giữ nguyên.

Để so sánh còn có hai cách tinh chỉnh từng góc riêng lẻ: cv2.cornerSubPix (refine_subpix)
và cực đại đáp ứng Harris trong cửa sổ quanh góc (refine_harris).
"""
import cv2
import numpy as np

from src.detect import detect_with_score, intersect, lstsq_line, ransac_line


def _gray(bgr):
    g = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)


def _side_points(g, a, b, R, step=0.5):
    """Điểm biên dưới pixel dọc cạnh a -> b, tìm trong dải +-R pixel theo pháp tuyến."""
    h, w = g.shape
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    nrm = np.array([u[1], -u[0]])
    n = int(np.clip(L / 4, 20, 300))
    t = np.linspace(0.08, 0.92, n)
    base = a[None] + t[:, None] * (b - a)[None]
    d = np.arange(-R, R + step / 2, step, dtype=np.float32)
    mx = (base[:, 0:1] + d[None] * nrm[0]).astype(np.float32)
    my = (base[:, 1:2] + d[None] * nrm[1]).astype(np.float32)
    inside = (mx.min(1) >= 1) & (mx.max(1) <= w - 2) & (my.min(1) >= 1) & (my.max(1) <= h - 2)
    if inside.sum() < 10:
        return None
    prof = cv2.remap(g, mx[inside], my[inside], cv2.INTER_LINEAR)
    der = np.diff(prof, axis=1)
    # Bên trong và bên ngoài cạnh thường khác nhau theo cùng một chiều suốt dọc cạnh
    # (giấy sáng hơn nền hoặc ngược lại): chọn dấu đạo hàm có đỉnh mạnh hơn.
    peaks = [np.median(np.max(s * der, axis=1)) for s in (1, -1)]
    s = 1 if peaks[0] >= peaks[1] else -1
    der = s * der
    k = np.argmax(der, axis=1)
    strong = der[np.arange(len(k)), k] > max(2.0, 0.3 * np.max(peaks))
    k = np.clip(k, 1, der.shape[1] - 2)
    y0, y1, y2 = (der[np.arange(len(k)), k + o] for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    off = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    off = np.clip(off, -0.5, 0.5)
    # đạo hàm thứ k nằm giữa mẫu k và k+1
    dd = d[0] + (k + 0.5 + off) * step
    pts = base[inside] + dd[:, None] * nrm[None]
    return pts[strong], int(inside.sum())


def refine_edges(bgr, corners, R=None):
    """4 góc sau khi khớp lại từng cạnh trên ảnh gốc. R là nửa bề rộng dải tìm (pixel ảnh gốc)."""
    q = np.asarray(corners, np.float64)
    g = _gray(bgr)
    h, w = g.shape
    if R is None:
        R = max(4.0, 2.5 * max(h, w) / 640)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        res = _side_points(g, a, b, R)
        line = (a, u)
        if res is not None:
            pts, n = res
            if len(pts) >= max(10, 0.4 * n):
                r = ransac_line(pts, 1.0, np.random.default_rng(0), 100, 0.2 * np.linalg.norm(b - a))
                if r is not None and r[0].sum() >= 0.4 * n:
                    line = lstsq_line(pts[r[0]], a, u)
        lines.append(line)
    out = q.copy()
    for i in range(4):
        p = intersect(lines[i - 1], lines[i])
        if p is not None and np.linalg.norm(p - q[i]) < 2 * R:
            out[i] = p
    return out


def refine_subpix(bgr, corners, win=None):
    """Tinh chỉnh từng góc bằng cv2.cornerSubPix (vốn dành cho góc bàn cờ)."""
    g = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if win is None:
        win = max(3, round(2.5 * max(g.shape) / 640))
    pts = np.asarray(corners, np.float32).reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    h, w = g.shape
    ok = (pts[:, 0, 0] > win + 1) & (pts[:, 0, 0] < w - win - 2) & (pts[:, 0, 1] > win + 1) & (pts[:, 0, 1] < h - win - 2)
    if ok.any():
        sub = pts[ok].copy()
        cv2.cornerSubPix(g, sub, (win, win), (-1, -1), crit)
        pts[ok] = sub
    return pts.reshape(4, 2).astype(np.float64)


def refine_harris(bgr, corners, win=None):
    """Thay mỗi góc bằng điểm có đáp ứng Harris lớn nhất trong cửa sổ +-win quanh nó."""
    g = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    if win is None:
        win = max(4, round(2.5 * max(h, w) / 640))
    out = np.asarray(corners, np.float64).copy()
    for i, (x, y) in enumerate(out):
        x0, y0 = int(max(0, x - win - 3)), int(max(0, y - win - 3))
        x1, y1 = int(min(w, x + win + 4)), int(min(h, y + win + 4))
        if x1 - x0 < 7 or y1 - y0 < 7:
            continue
        patch = np.float32(g[y0:y1, x0:x1])
        R = cv2.cornerHarris(patch, 3, 3, 0.04)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        R[(np.abs(xx - x) > win) | (np.abs(yy - y) > win)] = -np.inf
        k = np.unravel_index(np.argmax(R), R.shape)
        if R[k] > 0:
            out[i] = (x0 + k[1], y0 + k[0])
    return out


def detect_refined(bgr):
    """Dò góc (src.detect) rồi khớp lại cạnh ở độ phân giải gốc: (corners, score)."""
    q, sc = detect_with_score(bgr)
    return (None, sc) if q is None else (refine_edges(bgr, q), sc)
