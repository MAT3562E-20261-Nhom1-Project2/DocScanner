"""Đo các đại lượng liên quan tới kích thước phần tử cấu trúc của bộ dò, trên ảnh 640 px.

    python scripts/morph_stats.py

    nét chữ       bề dày nét trong trang giấy (hai lần khoảng cách lớn nhất tới mép nét của từng
                  thành phần trên mặt nạ black-hat), so với phần tử của phép black-hat và phép đóng
    chỗ đứt       các đoạn dài trên 6 px không có điểm biên Canny dọc cạnh giấy theo nhãn: phép đóng
                  bằng phần tử 7 x 7 chỉ nối được khoảng hở tới 6 px, nên đây là các chỗ nó để lại
    đáp ứng black-hat trong giấy và ngoài giấy: tỉ lệ điểm bật lên, để xem nó có riêng cho chữ không
Chạy trên ảnh tự chụp dev, góc nhãn.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import load_items, run_pool, utf8_output  # noqa: E402
from src.detect import WORK, Feats  # noqa: E402

NEAR = 3        # điểm biên cách cạnh nhãn tối đa bấy nhiêu px thì coi là thuộc cạnh


def gaps(edges, a, b):
    """Độ dài (px) các đoạn liên tiếp dọc cạnh ab không có điểm biên nào ở gần."""
    h, w = edges.shape
    n = max(2, int(round(np.linalg.norm(b - a))))
    p = a + (b - a) * np.linspace(0.04, 0.96, n)[:, None]
    x, y = np.round(p).astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = np.ones(n, bool)                      # phần ngoài khung không tính là chỗ đứt
    hit[inside] = edges[y[inside], x[inside]] > 0
    out, run = [], 0
    for v in hit:
        if v:
            if run:
                out.append(run)
            run = 0
        else:
            run += 1
    return out + ([run] if run else [])


def work(it):
    bgr = cv2.imread(it["path"])
    s = WORK / max(bgr.shape[:2])
    F = Feats(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    q = np.asarray(it["corners"], float) * s
    page = np.zeros((F.h, F.w), np.uint8)
    cv2.fillConvexPoly(page, np.round(q).astype(np.int32), 1)
    inner = cv2.erode(page, np.ones((15, 15), np.uint8))
    outer = 1 - cv2.dilate(page, np.ones((15, 15), np.uint8))
    ink = (F.ink > 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(ink * inner, connectivity=8)
    dist = cv2.distanceTransform(ink * inner, cv2.DIST_L2, 5)
    width = np.zeros(n)
    np.maximum.at(width, lab.ravel(), dist.ravel())
    near = cv2.dilate(F.edges, np.ones((2 * NEAR + 1,) * 2, np.uint8))
    g = [v for i in range(4) for v in gaps(near, q[i], q[(i + 1) % 4])]
    # vùng gần điểm biên đã nới NEAR px về mỗi phía, nên chỗ đứt còn thấy ở đây dài hơn 2 * NEAR
    g = [v + 2 * NEAR for v in g]
    rate = lambda m: float(ink[m > 0].mean()) if m.sum() > 500 else np.nan
    return dict(cat=it["cat"], width=(2 * width[1:] - 1).tolist(), gaps=g, inside=rate(inner), outside=rate(outer))


def main():
    utf8_output()
    rows = run_pool(work, load_items("selfcap", "dev"), every=10 ** 6)
    w = np.array([v for r in rows for v in r["width"]])
    print(f"{len(rows)} ảnh tự chụp dev, cạnh dài {WORK} px")
    print(f"bề dày nét ({len(w)} nét): trung vị {np.median(w):.1f} px, 95% dưới {np.percentile(w, 95):.1f} px, "
          f"dưới 7 px: {100 * np.mean(w < 7):.1f}%")
    g = np.array([v for r in rows for v in r["gaps"]])
    per = np.array([len(r["gaps"]) for r in rows])
    print(f"chỗ đứt dài trên {2 * NEAR} px trên 4 cạnh giấy: trung bình {per.mean():.1f} chỗ mỗi ảnh, "
          f"{np.mean(per == 0):.0%} ảnh không có; độ dài trung vị {np.median(g):.0f} px, "
          f"25% dài nhất trên {np.percentile(g, 75):.0f} px")
    print("tỉ lệ điểm bật lên của black-hat (trung vị), trong giấy và ngoài giấy:")
    for cat in [*sorted({r["cat"] for r in rows}), None]:
        rs = [r for r in rows if cat is None or r["cat"] == cat]
        a, b = (np.array([r[k] for r in rs]) for k in ("inside", "outside"))
        print(f"  {cat or 'tất cả':<16}{100 * np.nanmedian(a):6.1f}% {100 * np.nanmedian(b):6.1f}%   "
              f"ngoài giấy nhiều hơn trong giấy ở {100 * np.nanmean(np.where(np.isnan(b), np.nan, b > a)):.0f}% số ảnh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
