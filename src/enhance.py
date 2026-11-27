"""Làm sạch ảnh đã nắn phẳng; xem docs/enhance.md.

    clean = enhance(flat)                     # giảm bóng, giữ ảnh màu
    binary = enhance(flat, method="adaptive") # ảnh đen trắng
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


def _normalize(bgr):
    """Chia ảnh cho nền ước lượng được để khử bóng và ám màu, giữ nguyên kích thước và số kênh."""
    # Ước lượng trên ảnh nhỏ để chi phí không tăng quá nhanh với ảnh độ phân giải cao.
    h, w = bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    k = min(51, max(3, round(min(small.shape[:2]) * 0.035) | 1))
    # Phép đóng lấp các nét chữ tối; làm mờ tiếp để lấy nền và ánh sáng thay vì nét chữ.
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), k / 2,
                                  borderType=cv2.BORDER_REPLICATE)
    # Chia từng kênh còn khử được nền vàng/xám. Chặn mẫu số để vùng hình in tối lớn
    # không bị coi hoàn toàn là nền và biến thành trắng. Đổi lại, bóng rất đậm còn sót.
    channels = 1 if bgr.ndim == 2 else 3
    paper = np.percentile(background.reshape(-1, channels), 90, axis=0).astype(np.float32)
    floor = np.maximum(paper * 0.55, 1.0)
    if bgr.ndim == 2:
        floor = float(floor[0])
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    denominator = np.maximum(background.astype(np.float32), floor)
    normalized = bgr.astype(np.float32) * 255.0 / denominator
    # Tăng nhẹ độ đậm của chữ, giữ điểm trắng cố định; không ngưỡng hoá chữ mờ.
    return np.clip(255.0 - 1.4 * (255.0 - normalized), 0, 255).astype(np.uint8)


def enhance(bgr, method="normalize"):
    """Nhận ảnh giấy đã nắn phẳng, trả về ảnh uint8 mới, không sửa đầu vào.

    normalize (mặc định): ước lượng nền và chia ảnh cho nền; giữ shape/kênh màu.
    adaptive: ngưỡng Gaussian cục bộ trên ảnh xám gốc; trả về (H, W), chỉ 0 và 255.
    Không phục hồi được chữ bị tay che hoặc chi tiết đã mất do nhoè/cháy sáng.
    """
    _check(bgr)
    if method == "normalize":
        return _normalize(bgr)
    if method == "adaptive":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        block = min(91, max(31, round(min(gray.shape) * 0.07) | 1))
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, 7)
    raise ValueError(f"method không hợp lệ: {method!r}, dùng 'normalize' hoặc 'adaptive'")
