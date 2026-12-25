"""Dò 4 góc tờ giấy trong ảnh chụp.

    from src.detect import detect
    corners = detect(bgr)   # (4, 2) theo toạ độ ảnh gốc, hoặc None

Các bước, chi tiết trong docs/detect.md:
1. Thu nhỏ ảnh còn cạnh dài WORK pixel và tính sẵn các đặc trưng (Feats).
2. Sinh tứ giác ứng viên từ ba nguồn: vùng (region_candidates), đường bao của biên
   Canny (edge_candidates) và đoạn thẳng theo hướng gradient (line_candidates).
3. Chấm điểm từng ứng viên (quad_score), khớp lại cạnh của các ứng viên tốt nhất bằng
   RANSAC và bình phương nhỏ nhất (refine), rồi áp luật "đường bao ngoài cùng".
"""
from itertools import combinations

import cv2
import numpy as np

WORK = 640          # cạnh dài của ảnh dùng để dò: đủ chi tiết mà vẫn nhanh
INTERIOR_AB = 10.0  # lệch sắc màu (a, b) tối đa giữa phía trong các cạnh của cùng tờ giấy
OUTER_MIN_L = 0.6   # phần nới thêm theo luật đường bao ngoài phải sáng ít nhất chừng này so với giấy

# Các tham số chọn theo kinh nghiệm trên tập dev; độ nhạy của từng tham số đo bằng
# scripts/sensitivity.py, bảng kết quả trong docs/detect.md.
MEDIAN_K = 7            # cạnh kernel lọc trung vị trên ảnh cạnh dài WORK
CANNY = (30, 90)        # hai ngưỡng của Canny
WHITE_C = 2.0           # độ trắng = L - WHITE_C * chroma
PALE_C = 4.0            # độ nhạt màu = 255 - PALE_C * chroma; cũng là hệ số khuếch đại chroma cho Canny
MASK_K = 7              # cạnh phần tử cấu trúc khi mở rồi đóng mặt nạ Otsu
EDGE_CLOSE = (3, 7)     # cạnh phần tử cấu trúc khi đóng ảnh biên Canny
INK_K = 9               # cạnh phần tử cấu trúc của phép black-hat tìm nét mực
KERNEL = cv2.MORPH_RECT # hình dạng các phần tử cấu trúc ở trên
GRAD_MIN = 7.0          # gradient tối thiểu để một điểm dọc cạnh được tính là có biên
DELTA_FULL = 14.0       # khoảng cách màu hai bên cạnh đủ để được điểm tối đa
COV_WEIGHT = 0.55       # trọng số của tỉ lệ điểm có biên, phần còn lại là khoảng cách màu
KEEP_REFINED = 0.93     # nhận tứ giác đã khớp lại nếu điểm không kém hơn chừng này lần
OUTER_SCORE = 0.85      # tứ giác bao ngoài phải đạt ít nhất chừng này lần điểm cao nhất

# Các lựa chọn chỉ để so sánh; bộ dò dùng giá trị ghi ở đây.
PREFILTER = "median"    # "median", "gauss" hoặc "none"
SPACE = "lab"           # "lab", "l" (chỉ kênh L) hoặc "gray" (ảnh xám)
CHROMA_PLANES = True    # dùng độ trắng, độ nhạt màu và Canny trên chroma
COLOR_GRAD = True       # gradient trên cả ba kênh Lab, không thì chỉ kênh L
REFINE_RANSAC = True    # khớp lại cạnh bằng RANSAC rồi bình phương nhỏ nhất, không thì chỉ bình phương nhỏ nhất


def order_corners(pts):
    """Sắp 4 điểm theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


class Feats:
    """Đặc trưng tính một lần trên ảnh đã thu nhỏ, dùng chung cho mọi bước.

    Gồm ảnh Lab, độ đậm màu (chroma), gradient Sobel trên 3 kênh Lab, biên Canny
    và mặt nạ nét chữ (ink).
    """

    def __init__(self, small, color_term=True, interior_term=True):
        self.h, self.w = small.shape[:2]
        # Có tính khoảng cách màu hai bên cạnh vào điểm cạnh hay không (để thử bỏ từng phần).
        self.color_term = color_term
        # Có phạt cạnh mà phía trong khác màu phía trong các cạnh khác hay không.
        self.interior_term = interior_term
        # Lọc trung vị xoá phần lớn nét chữ và đường kẻ mảnh (rộng vài pixel) mà ít làm nhoè
        # mép giấy thẳng. Góc nhọn và mép tương phản thấp vẫn có thể bị lệch một chút.
        if PREFILTER == "median":
            med = cv2.medianBlur(small, MEDIAN_K)
        elif PREFILTER == "gauss":
            med = cv2.GaussianBlur(small, (MEDIAN_K, MEDIAN_K), 0)
        else:
            med = small
        # Lab 8 bit của OpenCV: L nằm trong 0-255 (gấp 2,55 lần L* của CIE), a và b dời
        # thêm 128. Khoảng cách màu trên ảnh này vì thế coi trọng độ sáng hơn Delta E CIE76.
        lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB).astype(np.float32)
        if SPACE != "lab":
            if SPACE == "gray":
                lab[..., 0] = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
            lab[..., 1:] = 128
        self.lab = lab
        self.lab_ch = np.moveaxis(lab, -1, 0)
        self.chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)

        # Gradient màu: Sobel trên cả 3 kênh Lab, nên mép hoá đơn trắng trên nền
        # tím nhạt vẫn hiện ra dù độ sáng hai bên gần như bằng nhau.
        sm = cv2.GaussianBlur(lab, (0, 0), 1.2)
        channels = range(3) if COLOR_GRAD else (0,)
        self.gx = np.stack([cv2.Sobel(sm[..., c], cv2.CV_32F, 1, 0, ksize=3) for c in channels]) / 4
        self.gy = np.stack([cv2.Sobel(sm[..., c], cv2.CV_32F, 0, 1, ksize=3) for c in channels]) / 4

        gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
        self.gray = gray
        self.edges = cv2.Canny(gray, *CANNY)
        if CHROMA_PLANES:
            ch8 = np.clip(self.chroma * PALE_C, 0, 255).astype(np.uint8)
            self.edges = cv2.bitwise_or(self.edges, cv2.Canny(ch8, *CANNY))

        # Phép đóng lấp các nét tối nhỏ hơn kernel, nên ảnh sau phép đóng trừ ảnh gốc (black-hat)
        # giữ lại các cấu trúc tối và mảnh: chủ yếu là nét chữ, nhưng cũng có thể là vân gỗ,
        # đường kẻ hay nếp gấp. Vì vậy chỉ dùng mật độ tương đối giữa các vùng, xem
        # added_part_is_paper.
        g0 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        closed = cv2.morphologyEx(g0, cv2.MORPH_CLOSE, cv2.getStructuringElement(KERNEL, (INK_K, INK_K)))
        self.ink = cv2.subtract(closed, g0) > 20


def is_convex(q):
    """Tứ giác lồi khi tích có hướng của mọi cặp cạnh kề cùng dấu."""
    v = np.roll(q, -1, axis=0) - q
    w = np.roll(v, -1, axis=0)
    cr = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
    return bool(np.all(cr > 0) or np.all(cr < 0))


def contains(q, p, tol):
    """Mọi đỉnh của p nằm trong tứ giác lồi q, cho phép lệch ra ngoài tol pixel."""
    q = order_corners(q)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        e = (b - a) / np.linalg.norm(b - a)
        # q xếp theo chiều kim đồng hồ trên ảnh (y hướng xuống) nên phía trong nằm bên
        # phải mỗi cạnh, ở đó tích có hướng e x (p - a) dương.
        if np.any(e[0] * (p[:, 1] - a[1]) - e[1] * (p[:, 0] - a[0]) < -tol):
            return False
    return True


def ransac_line(pts, thr, rng, n_iter, min_len):
    """RANSAC cho đường thẳng: thử n_iter cặp điểm ngẫu nhiên, giữ đường có nhiều
    điểm nằm cách nó dưới thr pixel nhất. Trả về (mặt nạ inlier, điểm, hướng) hoặc None."""
    i, j = rng.integers(0, len(pts), (2, n_iter))
    d = pts[j] - pts[i]
    nd = np.linalg.norm(d, axis=1)
    keep = nd > min_len
    if not keep.any():
        return None
    i, d, nd = i[keep], d[keep], nd[keep]
    # Thử mọi cặp cùng lúc bằng một phép nhân ma trận thay vì một vòng lặp.
    nn = np.stack([d[:, 1], -d[:, 0]], 1) / nd[:, None]
    res = np.abs((pts[None, :, 0] - pts[i, 0][:, None]) * nn[:, 0:1]
                 + (pts[None, :, 1] - pts[i, 1][:, None]) * nn[:, 1:2])
    b = int(np.argmax((res < thr).sum(1)))
    return res[b] < thr, pts[i[b]], d[b] / nd[b]


def lstsq_line(pts, p, u):
    """Khớp lại đường thẳng qua pts (các inlier của RANSAC) bằng bình phương nhỏ nhất.

    Đặt trục t dọc đường gần đúng (p, u), d vuông góc với nó, thì đường gần nằm ngang và
    fit được d = m*t + c.
    """
    nrm = np.array([-u[1], u[0]])
    rel = pts - p
    t, d = rel @ u, rel @ nrm
    (m, c), *_ = np.linalg.lstsq(np.stack([t, np.ones_like(t)], 1), d, rcond=None)
    v = u + m * nrm
    return p + c * nrm, v / np.linalg.norm(v)


def contour_lines(pts, dim, max_lines=6):
    """Các cạnh thẳng của một đường bao: RANSAC tìm một đường, bỏ điểm của nó, tìm tiếp."""
    rng = np.random.default_rng(0)
    # Các điểm đường bao cách nhau 1 pixel, lấy thưa còn khoảng 400 điểm cho nhanh.
    step = max(1, len(pts) // 400)
    pts = pts[::step]
    lines = []
    min_pts = 0.08 * dim / step
    for _ in range(max_lines):
        if len(pts) < min_pts:
            break
        r = ransac_line(pts, 2.0, rng, 150, 0.05 * dim)
        if r is None or r[0].sum() < min_pts:
            break
        inl, p, u = r
        p, u = lstsq_line(pts[inl], p, u)
        lines.append((p, u, int(inl.sum()) * step))
        pts = pts[~inl]
    return lines


def quads_from_lines(lines, F, top=3):
    """Ghép 4 đường thành tứ giác: chia thành 2 cặp gần song song, góc là giao điểm của
    các đường kề nhau. Nhờ vậy góc bị tay che hay nằm ngoài khung vẫn dựng lại được."""
    found = []
    for combo in combinations(lines, 4):
        for (a1, a2), (b1, b2) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            A1, A2, B1, B2 = combo[a1], combo[a2], combo[b1], combo[b2]
            if abs(A1[1] @ A2[1]) < 0.7 or abs(B1[1] @ B2[1]) < 0.7:
                continue
            pts = [intersect(x[:2], y[:2]) for x, y in ((A1, B1), (A1, B2), (A2, B2), (A2, B1))]
            if any(p is None for p in pts):
                continue
            q = np.array(pts)
            if np.any(q < [-0.5 * F.w, -0.5 * F.h]) or np.any(q > [1.5 * F.w, 1.5 * F.h]):
                continue
            if not is_convex(q):
                continue
            found.append((sum(x[2] for x in combo), q))
    found.sort(key=lambda x: -x[0])
    return [q for _, q in found[:top]]


def quads_from_contour(cnt, out, F):
    """Thêm vào out các tứ giác dựng từ một đường bao.

    Gồm hai bộ 4 điểm cực trị và các tứ giác ghép từ cạnh thẳng tìm bằng RANSAC.
    """
    pts = cnt.reshape(-1, 2).astype(np.float64)
    if len(pts) < 20:
        return
    # 4 điểm cực trị: trên-trái có x+y nhỏ nhất, dưới-phải x+y lớn nhất, trên-phải x-y
    # lớn nhất, dưới-trái x-y nhỏ nhất. Thêm bộ trên/dưới/trái/phải nhất cho tờ giấy
    # xoay gần 45 độ, lúc đó bộ thứ nhất không còn đúng.
    x, y = pts[:, 0], pts[:, 1]
    s, d = x + y, x - y
    out.append(pts[[np.argmin(s), np.argmax(d), np.argmax(s), np.argmin(d)]])
    out.append(pts[[np.argmin(y), np.argmax(x), np.argmax(y), np.argmin(x)]])
    out.extend(quads_from_lines(contour_lines(pts, max(F.h, F.w)), F))


def region_candidates(F):
    """Ứng viên theo vùng.

    Ngưỡng Otsu trên độ sáng L, độ trắng (L trừ 2 lần chroma) và độ nhạt màu. Lấy cả
    mặt nạ lẫn phần bù, làm sạch bằng phép mở rồi phép đóng, xét 3 đường bao lớn nhất.
    """
    out = []
    L = F.lab[..., 0]
    whiteness = np.clip(L - WHITE_C * F.chroma, 0, 255)
    planes = [L, whiteness, np.clip(255 - PALE_C * F.chroma, 0, 255)] if CHROMA_PLANES else [L]
    k = cv2.getStructuringElement(KERNEL, (MASK_K, MASK_K))
    min_area = 0.02 * F.h * F.w
    for p in planes:
        p8 = cv2.GaussianBlur(p.astype(np.uint8), (5, 5), 0)
        _, m = cv2.threshold(p8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for mask in (m, 255 - m):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            # Lấy đủ mọi điểm của đường bao (CHAIN_APPROX_NONE) vì RANSAC cần nhiều điểm.
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
                if cv2.contourArea(c) > min_area:
                    quads_from_contour(c, out, F)
    return out


def edge_candidates(F):
    """Ứng viên theo biên: đóng ảnh biên Canny (kernel 3 và 7) để nối nét đứt, rồi xét
    8 đường bao có hình chữ nhật bao quanh lớn nhất."""
    out = []
    min_area = 0.02 * F.h * F.w
    for ksz in EDGE_CLOSE:
        e = cv2.morphologyEx(F.edges, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(KERNEL, (ksz, ksz)))
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        # Đường biên Canny thường hở nên diện tích bên trong không có nghĩa. Xếp theo
        # diện tích hình chữ nhật bao quanh các điểm của nó.
        cnts = [(float(np.prod(np.ptp(c.reshape(-1, 2), axis=0))), c) for c in cnts]
        cnts = [x for x in cnts if x[0] > min_area]
        cnts.sort(key=lambda x: x[0], reverse=True)
        for _, c in cnts[:8]:
            quads_from_contour(c, out, F)
    return out


def edge_segments(F, mag_thr=8.0, max_width=4.0):
    """Các đoạn thẳng trong ảnh, trả về mảng (n, 4) gồm x1, y1, x2, y2.

    Dọc một mép thẳng, mọi điểm có gradient cùng một hướng, kể cả khi mép mờ đến mức
    Canny bỏ sót. Nên: tính hướng gradient bằng Sobel, chia hướng thành 8 nhóm như HOG,
    mỗi nhóm tách thành các thành phần liên thông, thành phần nào dài và mảnh là một
    đoạn thẳng. Làm trên ảnh nửa kích thước cho nhanh, mép giấy đủ dài để không mất.
    """
    g = cv2.resize(F.gray, (F.w // 2, F.h // 2), interpolation=cv2.INTER_AREA)
    min_len = 0.03 * max(F.h, F.w) / 2
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    strong = np.hypot(gx, gy) > mag_thr
    ang = np.degrees(np.arctan2(gy, gx)) % 180
    rng = np.random.default_rng(0)
    segs = []
    # Chia nhóm hai lần, lần sau lệch nửa nhóm, để mép có hướng nằm đúng ranh giới
    # giữa hai nhóm không bị cắt vụn.
    for off in (0.0, 11.25):
        b = (((ang + off) % 180) // 22.5).astype(np.int32)
        for k in range(8):
            n, lab = cv2.connectedComponents((strong & (b == k)).astype(np.uint8), connectivity=8)
            ys, xs = np.nonzero(lab)
            ids = lab[ys, xs]
            # Trung bình và hiệp phương sai toạ độ của từng thành phần, tính một lượt cho tất cả.
            cnt = np.maximum(np.bincount(ids, minlength=n), 1)
            mx, my = np.bincount(ids, xs, n) / cnt, np.bincount(ids, ys, n) / cnt
            sxx = np.bincount(ids, xs * xs, n) / cnt - mx * mx
            syy = np.bincount(ids, ys * ys, n) / cnt - my * my
            sxy = np.bincount(ids, xs * ys, n) / cnt - mx * my
            # Hướng trải dài nhất là đường khớp bình phương nhỏ nhất theo khoảng cách
            # vuông góc. Điểm rải đều trên đoạn dài L thì phương sai dọc đoạn là L^2/12.
            half_tr = (sxx + syy) / 2
            root = np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
            length = np.sqrt(12 * (half_tr + root))
            width = np.sqrt(12 * np.maximum(half_tr - root, 0))
            th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
            # Nhãn 0 là nền, không có điểm nào nên length = 0 và tự bị loại.
            for i in np.nonzero(length >= min_len)[0]:
                u = np.array([np.cos(th[i]), np.sin(th[i])])
                c = np.array([mx[i], my[i]])
                if width[i] <= max_width:
                    segs.append([*(c - length[i] / 2 * u), *(c + length[i] / 2 * u)])
                    continue
                # Thành phần dày: mép giấy dính với chữ hay vật khác. RANSAC tách lấy
                # phần thẳng nhất, như khi khớp cạnh.
                if length[i] < 2 * min_len:
                    continue
                pts = np.stack([xs[ids == i], ys[ids == i]], 1).astype(np.float64)
                r = ransac_line(pts, 1.0, rng, 40, min_len / 2)
                if r is None or r[0].sum() < min_len:
                    continue
                p, u = lstsq_line(pts[r[0]], r[1], r[2])
                t = (pts[r[0]] - p) @ u
                if t.max() - t.min() >= min_len:
                    segs.append([*(p + t.min() * u), *(p + t.max() * u)])
    return 2.0 * np.array(segs, np.float64).reshape(-1, 4) + 0.5


def merge_segments(segs, dim):
    """Gom các đoạn thẳng nằm trên cùng một đường (bị ngón tay hay bóng cắt rời) thành một."""
    lines = []
    for x1, y1, x2, y2 in segs[np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))]:
        d = np.array([x2 - x1, y2 - y1])
        ln = np.linalg.norm(d)
        d = d / ln
        p = np.array([x1, y1])
        hit = None
        for L in lines:
            if abs(d @ L["n"]) < 0.06 and abs((p - L["p"]) @ L["n"]) < 0.012 * dim \
                    and abs((np.array([x2, y2]) - L["p"]) @ L["n"]) < 0.012 * dim:
                hit = L
                break
        if hit is None:
            lines.append({"p": p, "d": d, "n": np.array([-d[1], d[0]]), "iv": [], "len": 0.0})
            hit = lines[-1]
        t1 = (np.array([x1, y1]) - hit["p"]) @ hit["d"]
        t2 = (np.array([x2, y2]) - hit["p"]) @ hit["d"]
        hit["iv"].append((min(t1, t2), max(t1, t2)))
        hit["len"] += ln
    return lines


def covered(L, pa, pb):
    """Tỉ lệ đoạn [pa, pb] trên đường L có đoạn thẳng thật nằm đè lên."""
    ta, tb = sorted(((pa - L["p"]) @ L["d"], (pb - L["p"]) @ L["d"]))
    if tb - ta < 1:
        return 0.0
    tot, cur = 0.0, ta
    for a, b in sorted(L["iv"]):
        a, b = max(a, cur), min(b, tb)
        if b > a:
            tot += b - a
            cur = b
    return tot / (tb - ta)


def line_candidates(F):
    """Ứng viên theo đoạn thẳng.

    Gom đoạn thẳng thành tối đa 14 đường dài nhất, ghép 4 đường thành tứ giác có hai cặp
    cạnh đối gần song song. Chỉ giữ tứ giác mà mỗi cạnh có đoạn thẳng thật phủ ít nhất
    20% độ dài. Trả về tối đa 40 tứ giác tốt nhất.
    """
    dim = max(F.h, F.w)
    segs = edge_segments(F)
    segs = segs[np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) > 0.03 * dim]
    if not len(segs):
        return []
    lines = sorted(merge_segments(segs, dim), key=lambda L: -L["len"])
    lines = [L for L in lines if L["len"] > 0.08 * dim][:14]
    n = len(lines)
    if n < 4:
        return []

    X = {}
    for i in range(n):
        for j in range(i + 1, n):
            # hai đường cắt nhau dưới 25 độ thì không thể là hai cạnh kề của tờ giấy
            if abs(lines[i]["d"] @ lines[j]["d"]) > 0.9:
                continue
            p = intersect((lines[i]["p"], lines[i]["d"]), (lines[j]["p"], lines[j]["d"]))
            if p is not None and -0.5 * F.w < p[0] < 1.5 * F.w and -0.5 * F.h < p[1] < 1.5 * F.h:
                X[i, j] = X[j, i] = p

    found = []
    for combo in combinations(range(n), 4):
        a, b, c, d = combo
        for (a1, a2), (b1, b2) in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            # hai cạnh đối diện phải gần song song (lệch dưới khoảng 45 độ do phối cảnh)
            if abs(lines[a1]["d"] @ lines[a2]["d"]) < 0.7 or abs(lines[b1]["d"] @ lines[b2]["d"]) < 0.7:
                continue
            ks = [(a1, b1), (a1, b2), (a2, b2), (a2, b1)]
            if any(k not in X for k in ks):
                continue
            q = np.array([X[k] for k in ks])
            if not is_convex(q):
                continue
            area = abs(cv2.contourArea(q.astype(np.float32))) / (F.w * F.h)
            if not (0.03 < area < 1.6):
                continue
            cov = [covered(lines[a1], q[0], q[1]), covered(lines[b2], q[1], q[2]),
                   covered(lines[a2], q[2], q[3]), covered(lines[b1], q[3], q[0])]
            if min(cov) < 0.2:
                continue
            found.append((np.mean(cov) * min(cov) ** 0.5 * area ** 0.1, q))
    found.sort(key=lambda x: -x[0])
    return [q for _, q in found[:40]]


def sample(arr, xs, ys):
    """Giá trị của arr tại các điểm (xs, ys), làm tròn về pixel gần nhất và kẹp trong ảnh.

    arr là ảnh 2D, hoặc mảng 3D có trục kênh đứng đầu.
    """
    xi = np.clip(np.round(xs).astype(np.int32), 0, arr.shape[-1] - 1)
    yi = np.clip(np.round(ys).astype(np.int32), 0, arr.shape[-2] - 1)
    return arr[..., yi, xi]


def side_stats(a, b, F, nrm):
    """Đo cạnh a -> b của tứ giác, nrm là pháp tuyến hướng ra ngoài tứ giác.

    Trả về (cov, de): cov là tỉ lệ điểm dọc cạnh có gradient vuông góc đủ mạnh, de là
    khoảng cách màu Lab giữa hai bên cạnh. Trả về "border" nếu cạnh chạy dọc mép ảnh,
    None nếu phần lớn cạnh nằm ngoài ảnh.
    """
    L = np.linalg.norm(b - a)
    n = int(np.clip(L / 3, 16, 120))
    t = np.linspace(0.06, 0.94, n)
    px = a[0] + (b[0] - a[0]) * t
    py = a[1] + (b[1] - a[1]) * t
    nx, ny = nrm
    m = 3
    valid = (px > m) & (px < F.w - 1 - m) & (py > m) & (py < F.h - 1 - m)
    # Cạnh chạy dọc sát mép ảnh là mép khung chứ không phải mép giấy.
    edge_m = 6
    on_border = ((np.abs(px) < edge_m) | (np.abs(px - (F.w - 1)) < edge_m)
                 | (np.abs(py) < edge_m) | (np.abs(py - (F.h - 1)) < edge_m))
    if on_border.mean() > 0.5:
        return "border"
    if valid.sum() < 0.3 * n:
        return None
    px, py = px[valid], py[valid]

    # độ mạnh cạnh theo phương pháp tuyến, lấy max trong dải +-2px
    best = np.zeros(len(px), np.float32)
    for d in (-2, -1, 0, 1, 2):
        gx = sample(F.gx, px + nx * d, py + ny * d)
        gy = sample(F.gy, px + nx * d, py + ny * d)
        best = np.maximum(best, np.sqrt(((gx * nx + gy * ny) ** 2).sum(0)))
    cov = float((best > GRAD_MIN).mean())

    # màu hai bên mép: phía trong là giấy, phía ngoài là nền, phải khác nhau
    ins = np.concatenate([sample(F.lab_ch, px - nx * k, py - ny * k) for k in (4, 7)], 1)
    outs = np.concatenate([sample(F.lab_ch, px + nx * k, py + ny * k) for k in (4, 7)], 1)
    li, lo = np.median(ins, 1), np.median(outs, 1)
    return cov, float(np.linalg.norm(li - lo)), li


def quad_score(q, F):
    """Điểm của một tứ giác, 0 nghĩa là bị loại.

    Loại tứ giác lõm, có diện tích ngoài khoảng 2%-160% ảnh, có góc quá nhọn hoặc quá tù
    (|cos| > 0.82), dài quá 3.5 lần bề rộng, hoặc có từ 3 cạnh nằm dọc mép ảnh. Các tứ
    giác còn lại được chấm từng cạnh bằng side_stats.
    """
    q = order_corners(q)
    qf = q.astype(np.float32)
    if not is_convex(q):
        return 0.0
    area = abs(cv2.contourArea(qf)) / (F.w * F.h)
    if not (0.02 < area < 1.6):
        return 0.0
    v = np.roll(q, -1, axis=0) - q
    lens = np.linalg.norm(v, axis=1)
    cosang = np.array([abs(np.dot(v[i], -v[i - 1])) / (lens[i] * lens[i - 1] + 1e-9)
                       for i in range(4)])
    if cosang.max() > 0.82:
        return 0.0

    # Tờ giấy dài nhất hay gặp (hoá đơn) cũng chỉ dài khoảng 2.6 lần bề rộng.
    # Dải hẹp kẹp giữa mép giấy và mép bàn thì gấp 5-6 lần.
    ar = max(lens[0] + lens[2], lens[1] + lens[3]) / min(lens[0] + lens[2], lens[1] + lens[3])
    if ar > 3.5:
        return 0.0

    c = q.mean(axis=0)
    sides = []
    inner = {}
    n_border = 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / lens[i]
        nrm = np.array([d[1], -d[0]])
        if np.dot((a + b) / 2 - c, nrm) < 0:
            nrm = -nrm
        st = side_stats(a, b, F, nrm)
        # Cạnh nằm dọc mép ảnh hoặc ra ngoài khung: không kiểm chứng được, cho điểm
        # trung bình. Tờ giấy bị khung cắt mất một mép là chuyện thường.
        if st == "border":
            n_border += 1
            sides.append(0.3)
            continue
        if st is None:
            sides.append(0.35)
            continue
        cov, de, inner[i] = st
        sides.append(COV_WEIGHT * cov + (1 - COV_WEIGHT) * min(de / DELTA_FULL, 1.0)
                     if F.color_term else cov)
    # Phía trong của cả 4 cạnh đều là giấy nên phải cùng sắc màu. Cạnh nào mà phía trong
    # khác hẳn phía trong các cạnh còn lại thì có lẽ đã lấy nhầm mép bàn bên ngoài tờ giấy.
    if F.interior_term and len(inner) >= 3:
        for i, li in inner.items():
            ref = np.median([v for j, v in inner.items() if j != i], 0)
            if np.linalg.norm(li[1:] - ref[1:]) > INTERIOR_AB:
                sides[i] *= 0.5
    # Từ 3 cạnh trở lên nằm dọc mép ảnh thì đó là cái khung chứ không phải tờ giấy.
    if n_border >= 3:
        return 0.0
    # Chấm theo cạnh yếu thứ hai thay vì yếu nhất: tay che hay giấy trắng đặt trên nền
    # trắng thường chỉ làm khuất một cạnh, không nên vì thế mà loại cả tứ giác.
    srt = np.sort(sides)
    base = 0.5 * srt.mean() + 0.2 * srt[0] + 0.3 * srt[1]
    return float(base * (1 - 0.35 * cosang.max()) * min(area / 0.15, 1.0) ** 0.25)


def fit_side(a, b, F):
    """Khớp lại cạnh a -> b trên các điểm biên Canny trong một dải hẹp quanh nó.

    Trả về đường (điểm, hướng) sau RANSAC và bình phương nhỏ nhất, hoặc None nếu không
    đủ điểm.
    """
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    nrm = np.array([u[1], -u[0]])
    r = max(6.0, 0.025 * max(F.h, F.w))
    # chỉ lấy điểm cạnh trong hình chữ nhật bao quanh dải, khỏi duyệt cả ảnh
    box = np.array([a - nrm * r, a + nrm * r, b - nrm * r, b + nrm * r])
    x0, y0 = np.maximum(np.floor(box.min(axis=0)).astype(int), 0)
    x1, y1 = np.ceil(box.max(axis=0)).astype(int) + 1
    x1, y1 = min(x1, F.w), min(y1, F.h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    ey, ex = np.nonzero(F.edges[y0:y1, x0:x1])
    ex, ey = ex + x0, ey + y0
    rx, ry = ex - a[0], ey - a[1]
    t = (rx * u[0] + ry * u[1]) / L
    dist = rx * nrm[0] + ry * nrm[1]
    sel = (t > 0.04) & (t < 0.96) & (np.abs(dist) < r)
    if sel.sum() < 15:
        return None
    px, py = ex[sel].astype(np.float64), ey[sel].astype(np.float64)

    # Chỉ giữ điểm có hướng gradient vuông góc với cạnh, loại nét chữ và mép bàn tay: tỉ lệ
    # năng lượng gradient nằm theo pháp tuyến, cộng bình phương trên các kênh như side_stats.
    # Không cộng thẳng gradient các kênh vì L tăng mà a giảm thì chúng triệt tiêu nhau.
    gx, gy = sample(F.gx, px, py), sample(F.gy, px, py)
    along = ((gx * nrm[0] + gy * nrm[1]) ** 2).sum(0)
    ok = np.sqrt(along / ((gx ** 2 + gy ** 2).sum(0) + 1e-6)) > 0.85
    px, py = px[ok], py[ok]
    if len(px) < max(15, 0.2 * L):
        return None

    # RANSAC chọn đường có nhiều điểm nằm sát nhất, nên ngón tay hay bóng cắt ngang
    # cạnh chỉ là vài điểm lạc, không kéo lệch được đường.
    pts = np.stack([px, py], 1)
    if not REFINE_RANSAC:
        return lstsq_line(pts, a, u)
    r = ransac_line(pts, 1.5, np.random.default_rng(0), 80, 0.1 * L)
    if r is None or r[0].sum() < max(15, 0.25 * L):
        return None
    return lstsq_line(pts[r[0]], a, u)


def intersect(l1, l2):
    """Giao điểm của hai đường dạng (điểm, hướng), None nếu hai đường gần song song."""
    (p, r), (q, s) = l1, l2
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-6:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    return p + t * r


def refine(q, F):
    """Khớp lại 4 cạnh của q bằng fit_side, góc mới là giao điểm của các cạnh kề.

    Cạnh không khớp được thì giữ nguyên. Nếu có góc dịch đi quá 12% cạnh dài ảnh thì
    trả về q cũ.
    """
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ln = fit_side(a, b, F)
        if ln is None:
            ln = (a, (b - a) / np.linalg.norm(b - a))
        lines.append(ln)
    out = []
    for i in range(4):
        p = intersect(lines[i - 1], lines[i])
        if p is None:
            return q
        out.append(p)
    out = np.array(out)
    # đường khớp sai thì góc nhảy rất xa: giữ tứ giác cũ cho an toàn
    if np.abs(out - q).max() > 0.12 * max(F.h, F.w):
        return q
    return out


def dedupe(cands, F):
    """Bỏ các ứng viên gần trùng nhau (4 góc lệch nhau dưới 1% cạnh ảnh) cho đỡ tốn công chấm."""
    tol = 0.01 * max(F.h, F.w)
    kept = []
    for q in cands:
        q = order_corners(q)
        if not np.all(np.isfinite(q)):
            continue
        if all(np.abs(q - k).max() > tol for k in kept):
            kept.append(q)
    return kept


def added_part_is_paper(p, q, F):
    """Phần q có thêm so với p trông giống giấy hơn là giống nền."""
    mp = np.zeros((F.h, F.w), np.uint8)
    mq = np.zeros((F.h, F.w), np.uint8)
    cv2.fillPoly(mp, [np.round(p).astype(np.int32)], 255)
    cv2.fillPoly(mq, [np.round(q).astype(np.int32)], 255)
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    added = cv2.erode(cv2.bitwise_and(mq, cv2.bitwise_not(mp)), k3)
    inner = cv2.erode(mp, k3, iterations=2)
    ring = cv2.bitwise_and(cv2.dilate(mq, k3, iterations=3), cv2.bitwise_not(cv2.dilate(mq, k3)))
    if cv2.countNonZero(added) < 30 or cv2.countNonZero(inner) < 30 or cv2.countNonZero(ring) < 30:
        return False
    ca = np.median(F.lab[added > 0][:, 1:], 0)
    ci = np.median(F.lab[inner > 0][:, 1:], 0)
    cr = np.median(F.lab[ring > 0][:, 1:], 0)
    # Cách 1, so sắc màu a, b: phần giấy nằm trong bóng đổ bị tối đi nhưng gần như
    # không đổi sắc màu. Không so độ sáng L: nền rất tối thì một bàn tay hay mảng tường
    # sáng vừa vừa cũng thành "gần giấy hơn nền".
    by_ab = np.linalg.norm(ca - ci) < np.linalg.norm(ca - cr)
    # Nhưng mặt bàn gỗ tối hay nền đen gần như không có sắc màu, a, b sát giấy trắng: bóng
    # đổ làm giấy tối đi chứ không tối tới mức chỉ còn dưới 60% độ sáng phần giữa tờ giấy.
    la, li_ = (float(np.median(F.lab[m > 0][:, 0])) for m in (added, inner))
    by_ab = by_ab and la > OUTER_MIN_L * li_
    # Cách 2: phần thêm vào vẫn có chữ in dày như giữa tờ giấy, còn nền thì trơn.
    # Cần cho hoá đơn bị gấp: đoạn dưới nếp gấp nghiêng khỏi đèn nên tối hơn cả nền,
    # và nền tím nhạt lại gần màu giấy nên so màu không phân biệt được.
    ink_a, ink_i, ink_r = (float(F.ink[m > 0].mean()) for m in (added, inner, ring))
    by_ink = ink_a > 0.5 * ink_i and ink_a > 4 * ink_r + 0.01
    return bool(by_ab or by_ink)


def moved_sides(p, q, dim):
    """Chỉ số các cạnh của p không nằm trùng cạnh nào của q."""
    out = []
    for i in range(4):
        a, b = p[i], p[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        mid = (a + b) / 2
        same = False
        for j in range(4):
            c, d = q[j], q[(j + 1) % 4]
            v = (d - c) / np.linalg.norm(d - c)
            if abs(u @ v) > 0.998 and abs((mid - c) @ np.array([-v[1], v[0]])) < 0.015 * dim:
                same = True
                break
        if not same:
            out.append(i)
    return out


def along_short_side(p, i, q):
    """Cạnh thứ i của p có cùng phương với cặp cạnh ngắn của q không.

    Xét theo q (tờ giấy đầy đủ) chứ không theo p, vì p có khi chỉ là một mẩu ngắn của
    tờ hoá đơn, bề ngang còn dài hơn bề dọc.
    """
    v = np.roll(q, -1, axis=0) - q
    lens = np.linalg.norm(v, axis=1)
    a, b = (0, 2) if lens[0] + lens[2] < lens[1] + lens[3] else (1, 3)
    d = v[a] / lens[a] - v[b] / lens[b]          # hai cạnh đối ngược chiều nhau
    d /= np.linalg.norm(d)
    u = (p[(i + 1) % 4] - p[i]) / np.linalg.norm(p[(i + 1) % 4] - p[i])
    return abs(u @ d) > 0.9


def detect(bgr):
    """Trả về 4 góc tờ giấy theo toạ độ ảnh gốc, thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái.

    Chỉ trả về None khi không dựng được tứ giác hợp lệ nào. Ảnh không có tờ giấy vẫn có
    thể nhận về một tứ giác (ô gạch, khuôn mặt...).
    """
    quad, _ = detect_with_score(bgr)
    return quad


SOURCES = ("region", "edge", "line")


def detect_with_score(bgr, sources=SOURCES, use_refine=True, use_outer=True, color_term=True,
                      interior_term=True):
    """Như detect, trả về thêm điểm quad_score của chính tứ giác được trả về: (corners, score).

    Không dựng được tứ giác nào thì trả về (None, 0.0).
    Các tham số còn lại chỉ để thử bỏ từng phần của bộ dò, mặc định dùng đủ:
    sources là các nguồn ứng viên, use_refine là bước khớp lại cạnh, use_outer là luật
    đường bao ngoài cùng, color_term là khoảng cách màu hai bên cạnh trong điểm cạnh,
    interior_term là phép so sắc màu phía trong giữa các cạnh.
    """
    bgr = np.asarray(bgr)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    h, w = bgr.shape[:2]
    s = WORK / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    F = Feats(small, color_term, interior_term)
    make = {"region": region_candidates, "edge": edge_candidates, "line": line_candidates}
    cands = [q for name in sources for q in make[name](F)]
    scored = []
    for q in dedupe(cands, F):
        sc = quad_score(q, F)
        if sc > 0:
            scored.append((sc, order_corners(q)))
    if not scored:
        return None, 0.0
    scored.sort(key=lambda x: -x[0])

    # Tinh chỉnh vài ứng viên đầu bảng rồi chấm lại: có khi ứng viên hạng 2 sau khi
    # khớp lại 4 đường thẳng mới là tứ giác đúng.
    pool = []
    for sc, q in scored[:6 if use_refine else 0]:
        ref = order_corners(refine(q, F))
        rs = quad_score(ref, F)
        # bản đã khớp đường thẳng chính xác hơn về vị trí, nên vẫn ưu tiên nó
        # khi điểm chỉ kém bản gốc một chút
        pool.append((ref, max(rs, sc)) if rs >= KEEP_REFINED * sc else (q, sc))
    if not use_refine:
        pool = [(q, sc) for sc, q in scored[:6]]
    pool.sort(key=lambda x: -x[1])
    best, bs = pool[0]

    # Tờ giấy là đường bao ngoài cùng: bảng kẻ, mã vạch, nếp gấp đều nằm bên trong nó.
    # Có tứ giác to hơn ôm trọn cái đang chọn mà điểm không kém nhiều thì lấy cái to.
    ba = abs(cv2.contourArea(best.astype(np.float32)))
    for q, sc in pool[1:] if use_outer else []:
        if sc < OUTER_SCORE * bs:
            break
        qa = abs(cv2.contourArea(q.astype(np.float32)))
        if qa < 1.08 * ba:
            continue
        # Phải chung ít nhất 2 cạnh: tờ giấy kéo dài qua nếp gấp vẫn giữ nguyên 3 cạnh,
        # còn mặt bàn hay tấm khăn bên dưới thì chẳng chung cạnh nào với tờ giấy.
        # Và chỉ được đẩy cạnh ngắn ra: hoá đơn dài và hẹp nên hay bị gấp ngang thân,
        # phần bị khuất làm nó dài thêm. Đẩy cạnh dài ra thường là lấy luôn cả xấp
        # trang phía gáy sách, trong khi nhãn chỉ tính trang trên cùng.
        moved = moved_sides(best, q, max(F.h, F.w))
        if contains(q, best, 0.01 * max(F.h, F.w)) and 1 <= len(moved) <= 2 \
                and all(along_short_side(best, i, q) for i in moved) \
                and added_part_is_paper(best, q, F):
            best, ba = q, qa
    # Điểm dùng để xếp hạng ở trên có thể là của bản chưa khớp lại hoặc của tứ giác bên trong,
    # nên chấm lại đúng tứ giác được trả về.
    return best / s, quad_score(best, F)
