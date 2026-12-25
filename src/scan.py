"""Ghép các bước thành một: dò 4 góc, nắn phẳng, xoay chiều đọc, làm sạch, kiểm tra.

    from src.scan import scan
    out = scan(bgr)
    out["corners"]   # (4, 2) hoặc None nếu không thấy tờ giấy
    out["warped"]    # ảnh đã nắn (và đã xoay nếu orient=True), None nếu không thấy
    out["enhanced"]  # ảnh đã làm sạch, None nếu không thấy
    out["rotation"]  # góc đã xoay theo chiều kim đồng hồ (0 nếu orient=False)
    out["paper"]     # họ khổ giấy đã khớp ("A", "Letter", "Legal") hoặc None
    out["check"]     # kết quả src.quality.check nếu check=True

Mặc định chạy dò (kèm khớp lại cạnh ở độ phân giải gốc, src/subpix.py; subpix=False để bỏ),
nắn, làm sạch. Các bước thêm bật bằng tham số:
    orient=True      xoay về chiều đọc (src/orient.py)
    snap=True        khớp tỉ lệ về họ khổ giấy chuẩn nếu đủ gần (src/papersize.py)
    paper="A4", dpi  ảnh ra đúng kích thước khổ giấy ở dpi cho trước (ngầm bật snap)
    check=True       kiểm tra có tờ giấy và độ nét (src/quality.py)
    focal=f          tiêu cự (theo cạnh dài ảnh) khi khôi phục tỉ lệ, ví dụ tiêu cự chung của
                     nhiều ảnh cùng máy (src.warp.pooled_focal); mặc định PRIOR_F
    found=(corners, score)  dùng lại kết quả detect_with_score đã có, khỏi dò lại
"""
import cv2

from src.detect import detect_with_score
from src.enhance import enhance
from src.warp import PRIOR_F, aspect_ratio, warp


def scan(bgr, method="normalize", orient=False, snap=False, paper=None, dpi=300, check=False,
         subpix=True, focal=PRIOR_F, found=None):
    """Chạy cả pipeline trên một ảnh BGR. method là cách làm sạch, xem src/enhance.py."""
    corners, score = detect_with_score(bgr) if found is None else found
    if corners is not None and subpix:
        from src.subpix import refine_edges
        corners = refine_edges(bgr, corners)
    out = {"corners": corners, "warped": None, "enhanced": None, "rotation": 0, "paper": None,
           "check": None}
    if corners is None:
        if check:
            from src.quality import check as run_check
            out["check"] = run_check(bgr, None, 0.0)
        return out

    ratio = aspect_ratio(corners, bgr.shape, focal)
    if snap or paper:
        from src.papersize import snap_ratio
        out["paper"], ratio = snap_ratio(ratio)      # không khớp khổ nào thì ratio giữ nguyên
    warped = warp(bgr, corners, ratio=ratio)

    if orient:
        from src.orient import orientation, rotate
        out["rotation"] = orientation(warped)
        warped = rotate(warped, out["rotation"])

    if paper and out["paper"]:
        from src.papersize import page_pixels
        size = page_pixels(paper, dpi, landscape=warped.shape[1] > warped.shape[0])
        inter = cv2.INTER_AREA if size[0] < warped.shape[1] else cv2.INTER_CUBIC
        warped = cv2.resize(warped, size, interpolation=inter)

    out["warped"] = warped
    out["enhanced"] = enhance(warped, method)
    if check:
        from src.quality import check as run_check
        out["check"] = run_check(bgr, corners, score, warped)
    return out
