"""Ghép ba bước thành một: dò 4 góc, nắn phẳng, làm sạch.

    from src.scan import scan
    out = scan(bgr)
    out["corners"]   # (4, 2) hoặc None nếu không thấy tờ giấy
    out["warped"]    # ảnh đã nắn, None nếu không thấy
    out["enhanced"]  # ảnh đã làm sạch, None nếu không thấy
"""
from src.detect import detect
from src.enhance import enhance
from src.warp import warp


def scan(bgr, method="normalize"):
    """Chạy cả pipeline trên một ảnh BGR. method là cách làm sạch, xem src/enhance.py."""
    corners = detect(bgr)
    if corners is None:
        return {"corners": None, "warped": None, "enhanced": None}
    warped = warp(bgr, corners)
    return {"corners": corners, "warped": warped, "enhanced": enhance(warped, method)}
