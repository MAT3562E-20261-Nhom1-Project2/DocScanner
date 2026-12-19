"""Nhận họ khổ giấy từ tỉ lệ cạnh đo được, và kích thước ảnh ra theo khổ giấy chuẩn.

    from src.papersize import snap_ratio, page_pixels
    name, r = snap_ratio(1.40)        # ("A", 1.4142...): khớp về họ A (ISO 216)
    name, r = snap_ratio(2.60)        # (None, 2.6): hoá đơn, giữ tỉ lệ đo được
    w, h = page_pixels("A4", 300)     # (2480, 3508)

A3, A4, A5 cùng tỉ lệ căn 2, nên một ảnh không cho biết kích thước tuyệt đối: chỉ nhận ra
họ tỉ lệ, còn khổ cụ thể do người dùng chọn.
"""
import math

# tỉ lệ cạnh dài / cạnh ngắn
FAMILIES = {"A": math.sqrt(2.0), "Letter": 11.0 / 8.5, "Legal": 14.0 / 8.5}
# Sai lệch tương đối tối đa để khớp, chọn trên tập dev (scripts/papersize_eval.py).
TOLERANCE = 0.02
# kích thước (mm) theo chiều dọc
SIZES_MM = {"A3": (297.0, 420.0), "A4": (210.0, 297.0), "A5": (148.0, 210.0),
            "B5": (176.0, 250.0), "Letter": (215.9, 279.4), "Legal": (215.9, 355.6)}
FAMILY_OF = {"A3": "A", "A4": "A", "A5": "A", "B5": "A", "Letter": "Letter", "Legal": "Legal"}


def snap_ratio(r, tol=TOLERANCE):
    """Khớp tỉ lệ rộng/cao r về họ khổ giấy gần nhất nếu lệch dưới tol.

    Trả về (tên họ hoặc None, tỉ lệ rộng/cao sau khi khớp), giữ nguyên chiều dọc/ngang.
    """
    long = max(r, 1.0 / r)
    name, ref = min(FAMILIES.items(), key=lambda kv: abs(long / kv[1] - 1))
    if abs(long / ref - 1) > tol:
        return None, r
    return name, ref if r >= 1 else 1.0 / ref


def page_pixels(paper, dpi, landscape=False):
    """(rộng, cao) pixel của khổ giấy ở độ phân giải dpi."""
    w, h = (round(v / 25.4 * dpi) for v in SIZES_MM[paper])
    return (h, w) if landscape else (w, h)
