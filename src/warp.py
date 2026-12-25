"""Nắn tờ giấy từ 4 góc thành hình chữ nhật thẳng.

    from src.warp import warp
    flat = warp(bgr, corners)                   # tỉ lệ thật theo Zhang & He
    flat = warp(bgr, corners, method="naive")   # trung bình hai cạnh đối diện, để so sánh

Phần khó là chọn kích thước ảnh ra. Ảnh chụp nghiêng thì cạnh gần máy dài hơn cạnh xa,
lấy trung bình độ dài cạnh làm chữ bị kéo méo. Ở đây khôi phục tỉ lệ rộng/cao thật của
tờ giấy theo mô hình camera lỗ kim, xem docs/warp.md.
"""
import cv2
import numpy as np

# Tiêu cự, tính theo cạnh dài của ảnh. Camera chính điện thoại tương đương 26mm, cảm biến 4:3
# có cạnh dài tương đương 34.6mm, nên f = 26 / 34.6 = 0.75. Ảnh không có EXIF nên không đọc
# được f thật. Trên tập dev, f cố định cho tỉ lệ ổn định hơn f ước lượng từng ảnh, xem docs/warp.md.
PRIOR_F = 0.75

# Chế độ focal="auto": chỉ tin f ước lượng từ 4 góc khi nằm trong khoảng này. Ảnh chụp gần
# thẳng thì phối cảnh yếu, vài pixel sai ở góc đẩy f đi rất xa; lúc đó dùng PRIOR_F.
F_RANGE = (0.60, 1.10)

# Không phóng ảnh ra quá cỡ này so với cạnh dài ảnh gốc, tránh ảnh khổng lồ khi góc ngoài khung xa.
MAX_SCALE = 1.5


def _check(corners):
    """Đưa corners về mảng (4, 2) float64, báo ValueError nếu sai dạng hoặc có NaN/inf."""
    q = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError(f"corners phải là 4 điểm (x, y), nhận được shape {q.shape}")
    return q


def _side_lengths(q):
    """Độ dài 4 cạnh: trên, phải, dưới, trái."""
    return np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)


def _zhang_vectors(q, shape):
    """Hai vector n2, n3 trong bài Zhang & He (2007), đã đưa về toạ độ quanh tâm ảnh.

    Gốc toạ độ dời về tâm ảnh (coi là điểm chính) và chia cho cạnh dài, nên tiêu cự f
    cũng tính theo đơn vị cạnh dài. Bài báo đánh số m1..m4 là trên-trái, trên-phải,
    dưới-trái, dưới-phải, khác thứ tự dùng trong dự án (dưới-phải đứng trước dưới-trái).
    """
    h, w = shape[:2]
    s = float(max(h, w))
    p = (q - [w / 2.0, h / 2.0]) / s
    m1, m2, m4, m3 = np.hstack([p, np.ones((4, 1))])

    d2 = np.dot(np.cross(m2, m4), m3)
    d3 = np.dot(np.cross(m3, m4), m2)
    if abs(d2) < 1e-12 or abs(d3) < 1e-12:      # 3 góc thẳng hàng, tứ giác suy biến
        return None
    k2 = np.dot(np.cross(m1, m4), m3) / d2
    k3 = np.dot(np.cross(m1, m4), m2) / d3
    return k2 * m2 - m1, k3 * m3 - m1


def estimate_focal(corners, shape):
    """Tiêu cự suy ra từ 4 góc, theo đơn vị cạnh dài ảnh. None nếu không giải được.

    Tờ giấy chụp gần thẳng thì n2[2], n3[2] tiến về 0 và phương trình không còn chứa f.
    """
    n = _zhang_vectors(_check(corners), shape)
    if n is None:
        return None
    n2, n3 = n
    den = n2[2] * n3[2]
    if abs(den) < 1e-12:
        return None
    f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / den
    return float(np.sqrt(f2)) if f2 > 0 else None


def pooled_focal(views, default=PRIOR_F):
    """Tiêu cự chung của nhiều ảnh chụp bằng cùng một máy, không zoom.

    views: danh sách (corners, shape). Hai cạnh kề của tờ giấy vuông góc nhau cho mỗi ảnh một
    phương trình c_i * f^2 = -d_i với c_i = n2z * n3z và
    d_i = n2x * n3x + n2y * n3y. Lấy trung vị có trọng số của -d_i / c_i, trọng số căn |c_i|: ảnh
    chụp thẳng có c_i gần 0, không cho biết gì về f, nên gần như không có vai trò; còn tứ giác dò
    sai thường có c_i lớn giả tạo, lấy căn để nó không lấn át (so trọng số trên tập dev thì căn
    |c_i| ổn định hơn |c_i| khi dùng góc của bộ dò). Kết quả được chặn trong F_RANGE.
    """
    val, wgt = [], []
    for corners, shape in views:
        n = _zhang_vectors(_check(corners), shape)
        if n is None:
            continue
        n2, n3 = n
        # chuẩn hoá độ dài để tờ giấy to hay nhỏ trong ảnh có trọng số như nhau
        n2, n3 = n2 / np.linalg.norm(n2[:2]), n3 / np.linalg.norm(n3[:2])
        c, d = n2[2] * n3[2], n2[0] * n3[0] + n2[1] * n3[1]
        if abs(c) > 1e-9:
            val.append(-d / c)
            wgt.append(np.sqrt(abs(c)))
    if not val:
        return default
    val, wgt = np.array(val), np.array(wgt)
    i = np.argsort(val)
    cum = np.cumsum(wgt[i])
    f2 = val[i][np.searchsorted(cum, cum[-1] / 2)]
    if f2 <= 0:
        return default
    return float(np.clip(np.sqrt(f2), *F_RANGE))


def aspect_ratio(corners, shape, focal=PRIOR_F):
    """Tỉ lệ rộng/cao thật của tờ giấy.

    focal=số: dùng tiêu cự đó, theo đơn vị cạnh dài ảnh. Mặc định PRIOR_F.
    focal="auto": ước lượng f từ chính 4 góc như bài báo, không hợp lý thì về PRIOR_F.
    """
    q = _check(corners)
    n = _zhang_vectors(q, shape)
    if n is None:
        return _naive_ratio(q)
    n2, n3 = n

    if focal == "auto":
        f = estimate_focal(q, shape)
        if f is None or not (F_RANGE[0] <= f <= F_RANGE[1]):
            f = PRIOR_F
    else:
        f = float(focal)

    # A^-1 n với A = [[f,0,0],[0,f,0],[0,0,1]] vì điểm chính đã ở gốc.
    a = np.array([n2[0] / f, n2[1] / f, n2[2]])
    b = np.array([n3[0] / f, n3[1] / f, n3[2]])
    na, nb = float(a @ a), float(b @ b)
    if not (na > 0 and nb > 0 and np.isfinite(na) and np.isfinite(nb)):
        return _naive_ratio(q)
    return float(np.sqrt(na / nb))


def _naive_ratio(q):
    """Tỉ lệ rộng/cao lấy trung bình hai cạnh đối diện."""
    top, right, bottom, left = _side_lengths(q)
    return float((top + bottom) / max(left + right, 1e-9))


def output_size(corners, shape, method="zhang", ratio=None):
    """(rộng, cao) của ảnh ra, tính bằng pixel.

    naive: trung bình hai cạnh đối diện.
    zhang: tỉ lệ thật, còn độ lớn lấy theo cạnh dài nhất mỗi chiều để không làm mất chi
    tiết ở phía gần máy; chiều nào hụt so với tỉ lệ thì kéo dài chiều đó ra.
    ratio: tỉ lệ rộng/cao cho sẵn (ví dụ sau khi khớp về khổ giấy chuẩn), thay cho Zhang & He.
    """
    q = _check(corners)
    top, right, bottom, left = _side_lengths(q)
    if method == "naive":
        w, h = (top + bottom) / 2.0, (left + right) / 2.0
    elif method == "zhang":
        r = aspect_ratio(q, shape) if ratio is None else float(ratio)
        w, h = max(top, bottom), max(left, right)
        if w / max(h, 1e-9) < r:
            w = h * r
        else:
            h = w / r
    else:
        raise ValueError(f"method không hợp lệ: {method!r}, dùng 'zhang' hoặc 'naive'")

    limit = MAX_SCALE * max(shape[:2])
    k = min(1.0, limit / max(w, h))
    return max(1, int(round(w * k))), max(1, int(round(h * k)))


def warp(bgr, corners, method="zhang", ratio=None, interp=cv2.INTER_CUBIC):
    """Nắn tờ giấy thành hình chữ nhật thẳng.

    corners: 4 góc theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái, toạ độ ảnh gốc,
    được phép âm hoặc vượt khung. Phần nằm ngoài ảnh gốc sẽ thành màu đen.
    Ảnh đầu vào không bị sửa. Chưa xoay về chiều đọc (xem src/orient.py).
    ratio: tỉ lệ rộng/cao muốn có, mặc định tính theo method.
    interp: cách nội suy khi lấy mẫu ảnh gốc, so sánh trong scripts/interp_eval.py.
    """
    q = _check(corners)
    w, h = output_size(q, bgr.shape, method, ratio)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(bgr, M, (w, h), flags=interp,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
