"""Đo độ lệch của các điểm bên trong trang sau khi nắn, không chỉ ở 4 góc.

    python scripts/page_distortion.py

Ghép điểm đặc trưng ORB giữa ảnh nắn và ảnh phẳng tham chiếu (SmartDoc: bản gốc tài liệu; ảnh tự
chụp: ảnh nắn từ góc nhãn của tư thế S1 cùng tờ, như scripts/warp_quality.py). Hai ảnh được đặt
chồng lên nhau chỉ bằng phép co giãn theo hai chiều, rồi đo với từng cặp điểm:
    lệch         khoảng cách tới đúng vị trí trên trang, theo phần trăm bề rộng trang; gộp lỗi
                 góc, lỗi phối cảnh, cong giấy và méo ống kính. Lỗi tỉ lệ cạnh không nằm trong
                 số này vì đã đo riêng.
    phần dư      khoảng cách còn lại sau khi cho phép thêm một phép đồng nhất tốt nhất. Phép
                 đồng nhất bù được mọi lỗi góc, nên phần dư chỉ còn cong giấy, méo ống kính và
                 sai số định vị điểm đặc trưng.
Cặp điểm phải qua phép thử tỉ số và có phần dư dưới 2% bề rộng trang (loại cặp ghép nhầm).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, run_pool, utf8_output  # noqa: E402
from scripts.warp_quality import MIN_INLIERS, RATIO, _gray, features, tasks_for  # noqa: E402
from src.warp import warp  # noqa: E402

GATE = 0.02
_ref = {}


def rect(shape):
    h, w = shape
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


def move(M, p):
    return cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)


def work(task):
    data, path, corners, ref_key, ref_path, ref_corners, source = task
    if corners is None:
        return None
    a = _gray(warp(cv2.imread(path), corners))
    if ref_key not in _ref:
        img = cv2.imread(ref_path)
        g = _gray(img if data == "smartdoc" else warp(img, ref_corners))
        _ref[ref_key] = (g.shape, features(g, "orb"))
    shape_b, (kb, db) = _ref[ref_key]
    ka, da = features(a, "orb")
    if da is None or len(ka) < 4:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    if H is None or mask.sum() < MIN_INLIERS:
        return None
    ca, cb = rect(a.shape), rect(shape_b)
    # ảnh nắn có thể đang nằm ngang hoặc ngược so với tham chiếu: chọn vòng góc khớp nhất
    k = min(range(4), key=lambda i: np.linalg.norm(move(H, np.roll(ca, i, axis=0)) - cb))
    S = cv2.getPerspectiveTransform(np.roll(ca, k, axis=0), cb)
    width = min(shape_b)
    left = np.linalg.norm(move(H, pa) - pb, axis=1) / width
    keep = left < GATE
    shift = np.linalg.norm(move(S, pa) - pb, axis=1)[keep] / width
    pos = pb[keep] / [shape_b[1], shape_b[0]]
    inner = np.all((pos > 0.2) & (pos < 0.8), axis=1)
    return dict(data=data, source=source, path=path, n=int(keep.sum()),
                shift=100 * float(np.median(shift)), shift95=100 * float(np.percentile(shift, 95)),
                center=100 * float(np.median(shift[inner])) if inner.sum() >= 10 else float("nan"),
                edge=100 * float(np.median(shift[~inner])) if (~inner).sum() >= 10 else float("nan"),
                left=100 * float(np.median(left[keep])), left95=100 * float(np.percentile(left[keep], 95)))


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Độ lệch bên trong trang sau khi nắn")
    ap.add_argument("--every", type=int, default=10, help="lấy 1/every ảnh SmartDoc")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    print("trung vị trên các ảnh ghép được; đơn vị % bề rộng trang")
    print(f"{'':<30}{'n':>5}{'ghép được':>11}{'điểm':>6}{'lệch tv':>9}{'lệch 95%':>10}{'giữa trang':>12}"
          f"{'rìa trang':>11}{'phần dư tv':>12}{'phần dư 95%':>13}")
    for data in ("selfcap", "smartdoc"):
        tasks = tasks_for(data, args.every if data == "smartdoc" else 1,
                          ROOT / "outputs" / "compare" / f"{data}_dev" / "detect+subpix")
        res = run_pool(work, tasks, args.workers, every=10 ** 6, chunksize=4)
        cats = ["mọi ảnh"] + (sorted({Path(t[1]).parent.name for t in tasks}) if data == "selfcap" else [])
        for source in ("nhãn", "bộ dò"):
            for cat in cats:
                idx = [i for i, t in enumerate(tasks) if t[6] == source
                       and cat in ("mọi ảnh", Path(t[1]).parent.name)]
                rs = [res[i] for i in idx if res[i] is not None]
                med = {k: np.nanmedian([r[k] for r in rs]) for k in
                       ("n", "shift", "shift95", "center", "edge", "left", "left95")}
                name = f"{data}, {source}" + ("" if cat == "mọi ảnh" else f", {cat[:9]}")
                print(f"{name:<30}{len(idx):>5}{len(rs) / len(idx):>11.1%}{med['n']:>6.0f}{med['shift']:>9.2f}"
                      f"{med['shift95']:>10.2f}{med['center']:>12.2f}{med['edge']:>11.2f}{med['left']:>12.2f}"
                      f"{med['left95']:>13.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
