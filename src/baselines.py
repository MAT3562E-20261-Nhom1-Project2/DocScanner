"""Hai bộ dò góc đối chứng, cùng giao diện với src.detect.detect.

    from src.baselines import detect_contour, detect_hough
    corners = detect_contour(bgr)   # (4, 2) theo toạ độ ảnh gốc, hoặc None
    corners = detect_hough(bgr)

detect_contour: Canny rồi lấy các đường bao lớn nhất, chọn đường bao xấp xỉ được thành 4 đỉnh.
detect_hough:   Canny rồi biến đổi Hough, ghép 2 cặp đường thẳng gần song song thành tứ giác.

Cả hai làm trên ảnh xám thu nhỏ còn cạnh dài WORK pixel như bộ dò chính, để so cùng điều kiện.
"""
import cv2
import numpy as np

from src.detect import WORK, intersect, is_convex, order_corners

CANNY = (50, 150)       # ngưỡng trễ của Canny trên ảnh xám đã lọc Gauss
MIN_AREA = 0.02         # tứ giác nhỏ hơn 2% ảnh thì bỏ, cùng ngưỡng với bộ dò chính


def _prepare(bgr):
    """Ảnh xám thu nhỏ đã lọc Gauss 5x5, và hệ số thu nhỏ."""
    bgr = np.asarray(bgr)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    s = WORK / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return gray, s


def _valid(q, shape):
    """Tứ giác lồi, đủ lớn, không có góc nào quá xa khung ảnh."""
    h, w = shape
    if q is None or not np.all(np.isfinite(q)) or not is_convex(q):
        return False
    if np.any(q < [-0.5 * w, -0.5 * h]) or np.any(q > [1.5 * w, 1.5 * h]):
        return False
    return abs(cv2.contourArea(q.astype(np.float32))) > MIN_AREA * h * w


def detect_contour(bgr, top=5):
    """Canny + đường bao lớn nhất, theo cách làm quen thuộc của các ứng dụng quét đơn giản.

    Biên Canny được giãn 3x3 để nối nét đứt. Xét top đường bao có diện tích lớn nhất, lấy
    đường bao đầu tiên mà approxPolyDP (sai số 2% chu vi) cho đúng 4 đỉnh. Không có thì lấy
    hình chữ nhật xoay nhỏ nhất bao quanh đường bao lớn nhất.
    """
    gray, s = _prepare(bgr)
    edges = cv2.dilate(cv2.Canny(gray, *CANNY), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    for c in cnts[:top]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(approx) == 4:
            q = order_corners(approx.astype(np.float64))
            if _valid(q, gray.shape):
                return q / s
    q = order_corners(cv2.boxPoints(cv2.minAreaRect(cnts[0])).astype(np.float64))
    return q / s if _valid(q, gray.shape) else None


def _hough_lines(edges, dim, top=24):
    """Các đường thẳng mạnh nhất theo Hough chuẩn, dạng (rho, theta, phiếu), đã bỏ đường trùng."""
    res = cv2.HoughLinesWithAccumulator(edges, 1, np.pi / 180, max(30, int(0.12 * dim)))
    if res is None:
        return []
    res = res.reshape(-1, 3)
    res = res[np.argsort(-res[:, 2])]
    kept = []
    for rho, th, votes in res:
        # Đổi về dạng theta trong [0, pi), rho có dấu, để so hai đường cho đúng.
        dup = False
        for r2, t2, _ in kept:
            dt = abs(th - t2)
            if dt < np.radians(4) and abs(rho - r2) < 0.02 * dim:
                dup = True
            elif abs(dt - np.pi) < np.radians(4) and abs(rho + r2) < 0.02 * dim:
                dup = True
            if dup:
                break
        if not dup:
            kept.append((float(rho), float(th), float(votes)))
        if len(kept) >= top:
            break
    return kept


def detect_hough(bgr):
    """Canny + biến đổi Hough, ghép tứ giác từ hai cặp đường thẳng.

    Các đường mạnh nhất được chia thành hai nhóm hướng bằng K-means trên (cos 2θ, sin 2θ),
    vì hướng của đường thẳng chỉ xác định tới 180 độ. Mỗi nhóm lấy hai đường mạnh nhất cách
    nhau ít nhất 15% cạnh ảnh làm hai cạnh đối diện; 4 góc là giao điểm của các cạnh kề.
    """
    gray, s = _prepare(bgr)
    dim = max(gray.shape)
    lines = _hough_lines(cv2.Canny(gray, *CANNY), dim)
    if len(lines) < 4:
        return None
    th = np.array([t for _, t, _ in lines])
    feats = np.stack([np.cos(2 * th), np.sin(2 * th)], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    cv2.setRNGSeed(0)                    # k-means khởi tạo ngẫu nhiên: cố định để chạy lại ra y hệt
    _, lab, _ = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()

    def as_line(rho, t):
        n = np.array([np.cos(t), np.sin(t)])
        return rho * n, np.array([-n[1], n[0]])

    pairs = []
    for g in (0, 1):
        group = [lines[i] for i in range(len(lines)) if lab[i] == g]   # đã xếp theo số phiếu
        pair = None
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                (p1, d1), (p2, _) = as_line(*group[i][:2]), as_line(*group[j][:2])
                gap = abs((p2 - p1) @ np.array([-d1[1], d1[0]]))
                if gap >= 0.15 * dim:
                    pair = (as_line(*group[i][:2]), as_line(*group[j][:2]))
                    break
            if pair:
                break
        if pair is None:
            return None
        pairs.append(pair)
    (a1, a2), (b1, b2) = pairs
    pts = [intersect(x, y) for x, y in ((a1, b1), (a1, b2), (a2, b2), (a2, b1))]
    if any(p is None for p in pts):
        return None
    q = order_corners(np.array(pts))
    if not _valid(q, gray.shape):
        return None
    return q / s
