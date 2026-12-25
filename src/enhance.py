"""Làm sạch ảnh đã nắn phẳng; xem docs/enhance.md.

    clean = enhance(flat)                       # giảm bóng, giữ ảnh màu
    binary = enhance(flat, method="adaptive")   # ảnh đen trắng
    binary = enhance(flat, method="sauvola", clean=True)
    out = enhance(flat, method="auto")          # tự chọn giữ màu hay ảnh xám
"""
import cv2
import numpy as np


def _check(bgr):
    """Báo ValueError nếu ảnh không phải uint8 dạng (H, W) hoặc (H, W, 3)."""
    if not isinstance(bgr, np.ndarray):
        raise ValueError("Ảnh phải là np.ndarray uint8, ảnh xám hoặc BGR")
    if bgr.dtype != np.uint8:
        raise ValueError("Ảnh phải có dtype uint8 (0–255)")
    if bgr.ndim not in (2, 3) or (bgr.ndim == 3 and bgr.shape[2] != 3):
        raise ValueError("Ảnh phải có shape (H, W) hoặc (H, W, 3) BGR")
    if not bgr.size:
        raise ValueError("Ảnh không được rỗng")


def _normalize(bgr, common=False):
    """Chia ảnh cho nền ước lượng được để khử bóng và ám màu, giữ nguyên kích thước và số kênh.

    common=True: chia cả ba kênh cho cùng một nền ước lượng trên ảnh xám. Cách này chỉ khử
    bóng, không khử ám màu; dùng để so sánh trong scripts/enhance_quality.py.
    """
    # Ước lượng trên ảnh nhỏ để chi phí không tăng quá nhanh với ảnh độ phân giải cao.
    h, w = bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(_gray(bgr) if common else bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    k = min(51, max(3, round(min(small.shape[:2]) * 0.035) | 1))
    # Phép đóng lấp các nét chữ tối; làm mờ tiếp để lấy nền và ánh sáng thay vì nét chữ.
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), k / 2,
                                  borderType=cv2.BORDER_REPLICATE)
    # Chia từng kênh còn khử được nền vàng/xám. Chặn mẫu số để vùng hình in tối lớn
    # không bị coi hoàn toàn là nền và biến thành trắng. Đổi lại, bóng rất đậm còn sót.
    channels = 1 if small.ndim == 2 else 3
    paper = np.percentile(background.reshape(-1, channels), 90, axis=0).astype(np.float32)
    floor = np.maximum(paper * 0.55, 1.0)
    if channels == 1:
        floor = float(floor[0])
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    denominator = np.maximum(background.astype(np.float32), floor)
    if bgr.ndim == 3 and channels == 1:
        denominator = denominator[..., None]
    normalized = bgr.astype(np.float32) * 255.0 / denominator
    # Tăng nhẹ độ đậm của chữ, giữ điểm trắng cố định; không ngưỡng hoá chữ mờ.
    return np.clip(255.0 - 1.4 * (255.0 - normalized), 0, 255).astype(np.uint8)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _block(gray):
    """Cỡ cửa sổ cho ngưỡng cục bộ: số lẻ, khoảng 7% cạnh ngắn, trong khoảng 31-91 px."""
    return min(91, max(31, round(min(gray.shape) * 0.07) | 1))


def _clahe(gray, clip=2.0, tiles=8):
    """Cân bằng histogram thích nghi có giới hạn tương phản (CLAHE)."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def otsu(gray):
    """Ngưỡng Otsu toàn cục: một ngưỡng cho cả trang."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


def sauvola(gray, block=None, k=0.2, r=128.0):
    """Ngưỡng Sauvola: T = m * (1 + k * (s / r - 1)), m và s là trung bình và độ lệch chuẩn
    trong cửa sổ block x block quanh mỗi điểm, tính bằng lọc hộp (tương đương ảnh tích phân).

    Vùng nền phẳng có s nhỏ nên ngưỡng hạ xuống dưới m, vân giấy và nhiễu nhẹ không bị
    tô đen như ngưỡng trung bình cục bộ.
    """
    block = block or _block(gray)
    g = gray.astype(np.float32)
    m = cv2.boxFilter(g, -1, (block, block), borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(g * g, -1, (block, block), borderType=cv2.BORDER_REFLECT)
    sd = np.sqrt(np.maximum(m2 - m * m, 0))
    t = m * (1 + k * (sd / r - 1))
    return np.where(g > t, 255, 0).astype(np.uint8)


def despeckle(binary, min_area=None):
    """Xoá các đốm đen nhỏ (thành phần liên thông dưới min_area pixel) trên ảnh nhị phân.

    Mặc định min_area tỉ lệ với diện tích ảnh: nhỏ hơn nhiều so với dấu chấm của chữ.
    """
    if min_area is None:
        min_area = max(4, round(binary.size * 4e-6))
    ink = (binary == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    out = binary.copy()
    out[small[lab]] = 255
    return out


def colorfulness(bgr):
    """Tỉ lệ điểm ảnh có màu rõ (độ đậm màu trong Lab trên 18) sau khi khử nền."""
    if bgr.ndim == 2:
        return 0.0
    lab = cv2.cvtColor(_normalize(bgr), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    return float((chroma > 18).mean())


def dark_area(bgr):
    """Tỉ lệ diện tích trang bị phủ bởi mảng tối lớn (hình in, ảnh), không tính nét chữ.

    Phép mở bằng phần tử 15x15 trên mặt nạ điểm tối xoá nét chữ mảnh, chỉ giữ mảng lớn.
    """
    g = _gray(_normalize(bgr))
    scale = min(1.0, 800.0 / max(g.shape))
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dark = (g < 140).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    return float(dark.mean())


# Chế độ tự chọn: trang có mực màu hoặc hình in thì giữ màu, trang chữ thuần thì ảnh xám đã
# chuẩn hoá nền. Không chọn ảnh đen trắng vì trên tập dev, nhị phân hoá trước làm OCR kém đi
# (scripts/ocr_eval.py): Tesseract tự nhị phân hoá tốt hơn trên ảnh xám sạch nền.
AUTO_COLOR = 0.02
AUTO_DARK = 0.03

METHODS = ("normalize", "normalize_gray", "clahe", "gray", "otsu", "adaptive", "sauvola",
           "clahe_otsu", "normalize_otsu", "normalize_sauvola", "auto")
BINARY = ("otsu", "adaptive", "sauvola", "clahe_otsu", "normalize_otsu", "normalize_sauvola")


def enhance(bgr, method="normalize", clean=False):
    """Nhận ảnh giấy đã nắn phẳng, trả về ảnh uint8 mới, không sửa đầu vào.

    Giữ màu:
      normalize (mặc định): ước lượng nền và chia ảnh cho nền; giữ shape/kênh màu.
      clahe: CLAHE trên kênh L của Lab, giữ nguyên a, b.
    Ảnh xám (H, W):
      gray: chỉ đổi sang ảnh xám. normalize_gray: chuẩn hoá nền trên ảnh xám.
    Đen trắng (H, W), chỉ 0 và 255:
      otsu: ngưỡng Otsu toàn cục. adaptive: ngưỡng Gauss cục bộ. sauvola: ngưỡng Sauvola.
      clahe_otsu: CLAHE rồi Otsu. normalize_otsu / normalize_sauvola: chuẩn hoá nền rồi ngưỡng.
    auto: normalize nếu trang có mực màu hoặc hình in, không thì normalize_gray.
    clean=True: xoá đốm đen nhỏ trên ảnh đen trắng (despeckle).
    Không phục hồi được chữ bị tay che hoặc chi tiết đã mất do nhoè/cháy sáng.
    """
    _check(bgr)
    if method == "auto":
        method = ("normalize" if colorfulness(bgr) > AUTO_COLOR or dark_area(bgr) > AUTO_DARK
                  else "normalize_gray")
    if method == "normalize":
        return _normalize(bgr)
    if method == "clahe":
        if bgr.ndim == 2:
            return _clahe(bgr)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[..., 0] = _clahe(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if method == "gray":
        return _gray(bgr).copy()
    if method == "normalize_gray":
        return _normalize(_gray(bgr))
    if method == "otsu":
        out = otsu(_gray(bgr))
    elif method == "adaptive":
        gray = _gray(bgr)
        out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, _block(gray), 7)
    elif method == "sauvola":
        out = sauvola(_gray(bgr))
    elif method == "clahe_otsu":
        out = otsu(_clahe(_gray(bgr)))
    elif method == "normalize_otsu":
        out = otsu(_normalize(_gray(bgr)))
    elif method == "normalize_sauvola":
        out = sauvola(_normalize(_gray(bgr)))
    else:
        raise ValueError(f"method không hợp lệ: {method!r}, dùng một trong {', '.join(METHODS)}")
    return despeckle(out) if clean else out
