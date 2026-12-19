"""Đo chất lượng ảnh nắn bằng ghép điểm đặc trưng, không cần nhãn góc của ảnh đang đo.

    python scripts/warp_quality.py                    # cả hai bộ dữ liệu, tập dev
    python scripts/warp_quality.py --data smartdoc --every 5

Ý tưởng: nếu ảnh nắn hoàn hảo thì nó chỉ khác ảnh phẳng tham chiếu bởi phép co giãn (và xoay
bội 90 độ). Ghép điểm đặc trưng giữa hai ảnh, ước lượng phép chiếu H bằng RANSAC, đưa 4 góc
ảnh nắn qua H rồi đo khoảng cách tới 4 góc ảnh tham chiếu, tính theo phần trăm cạnh rộng của
ảnh tham chiếu. Sai số này gộp lỗi dò góc, lỗi tỉ lệ cạnh và lỗi của chính H.
    SmartDoc   tham chiếu là ảnh gốc của tài liệu (bản PDF in ra).
    tự chụp    không có ảnh gốc; tham chiếu là ảnh nắn từ góc nhãn của tư thế S1, đo S2-S4.
So hai bộ đặc trưng ORB (nhị phân, khoảng cách Hamming) và SIFT (khoảng cách Euclid), cùng
phép thử tỉ số của Lowe (0,75) và RANSAC ngưỡng 3 px. Ghép coi là thành công khi có ít nhất
MIN_INLIERS cặp điểm khớp.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATASETS, ROOT, load_items, run_pool, utf8_output  # noqa: E402
from src.warp import warp  # noqa: E402

SIDE = 1200
RATIO = 0.75
MIN_INLIERS = 20
FEATS = ("orb", "sift")
_ref_cache = {}


def _gray(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = SIDE / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def features(gray, kind):
    if kind == "orb":
        det = cv2.ORB_create(nfeatures=4000, fastThreshold=10)
    else:
        det = cv2.SIFT_create(nfeatures=4000)
    return det.detectAndCompute(gray, None)


def match(fa, fb, kind):
    """H đưa toạ độ ảnh a sang ảnh b, số cặp sau phép thử tỉ số, số cặp khớp RANSAC."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return None, 0, 0
    norm = cv2.NORM_HAMMING if kind == "orb" else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < 4:
        return None, len(good), 0
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return H, len(good), int(mask.sum()) if mask is not None else 0


def corner_residual(H, shape_a, shape_b):
    """Sai số góc (% cạnh rộng ảnh b) sau khi đưa 4 góc ảnh a qua H; lấy thứ tự vòng tốt nhất."""
    ha, wa = shape_a
    hb, wb = shape_b
    ca = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    cb = np.float64([[0, 0], [wb, 0], [wb, hb], [0, hb]])
    m = cv2.perspectiveTransform(ca, H).reshape(4, 2).astype(np.float64)
    best = min(np.linalg.norm(np.roll(m, k, axis=0) - cb, axis=1).mean() for k in range(4))
    return 100.0 * best / min(wb, hb)


def _reference(key, loader):
    if key not in _ref_cache:
        g = _gray(loader())
        _ref_cache[key] = (g.shape, {k: features(g, k) for k in FEATS})
    return _ref_cache[key]


def work(task):
    data, path, corners, ref_key, ref_path, ref_corners, source = task
    if corners is None:
        return [{"source": source, "feat": k, "ok": False, "err": None, "inl": 0, "ms": 0} for k in FEATS]
    a = _gray(warp(cv2.imread(path), corners))
    if data == "smartdoc":
        shape_b, fb = _reference(ref_key, lambda: cv2.imread(ref_path))
    else:
        shape_b, fb = _reference(ref_key, lambda: warp(cv2.imread(ref_path), ref_corners))
    out = []
    for k in FEATS:
        t0 = time.perf_counter()
        H, n_good, n_inl = match(features(a, k), fb[k], k)
        ms = 1000 * (time.perf_counter() - t0)
        ok = H is not None and n_inl >= MIN_INLIERS
        err = corner_residual(H, a.shape, shape_b) if ok else None
        out.append({"source": source, "feat": k, "ok": ok, "err": err, "inl": n_inl, "ms": ms})
    return out


def tasks_for(data, every, preds_dir, split="dev"):
    items = load_items(data, split, every)
    tasks = []
    if data == "smartdoc":
        models = DATASETS["smartdoc"] / "models"
        for it in items:
            ref = str(models / it["cat"] / f"{it['doc']}.png")
            pred = _pred(preds_dir, it)
            tasks.append((data, it["path"], it["corners"], it["doc"], ref, None, "nhãn"))
            tasks.append((data, it["path"], pred, it["doc"], ref, None, "bộ dò"))
        return tasks
    s1 = {it["doc"]: it for it in items if it["group"] == "S1"}
    for it in items:
        if it["group"] == "S1" or it["doc"] not in s1:
            continue
        r = s1[it["doc"]]
        tasks.append((data, it["path"], it["corners"], r["key"], r["path"], r["corners"], "nhãn"))
        tasks.append((data, it["path"], _pred(preds_dir, it), r["key"], r["path"], r["corners"], "bộ dò"))
    # Sắp theo tài liệu để mỗi tiến trình dùng lại đặc trưng của ảnh tham chiếu.
    return sorted(tasks, key=lambda t: t[3])


def _pred(preds_dir, it):
    p = preds_dir / it["cat"] / (Path(it["key"]).stem + ".json")
    if not p.exists():
        return None
    c = json.loads(p.read_text(encoding="utf-8"))["corners"]
    return None if c is None else np.asarray(c, np.float64)


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Đo chất lượng ảnh nắn bằng ghép điểm đặc trưng")
    ap.add_argument("--data", nargs="+", default=["selfcap", "smartdoc"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--every", type=int, default=5, help="lấy 1/every ảnh SmartDoc")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    out_rows = []
    for data in args.data:
        preds = ROOT / "outputs" / "compare" / f"{data}_{args.split}" / "detect"
        tasks = tasks_for(data, args.every if data == "smartdoc" else 1, preds, args.split)
        print(f"\n{data}: {len(tasks) // 2} ảnh, góc từ nhãn và từ bộ dò")
        res = [r for rs in run_pool(work, tasks, args.workers, every=100, chunksize=4) for r in rs]
        agg = defaultdict(list)
        for r in res:
            agg[(r["source"], r["feat"])].append(r)
        print(f"{'góc từ':<8}{'đặc trưng':<11}{'ghép được':>10}{'sai số tv':>11}{'sai số tb':>11}"
              f"{'< 1%':>8}{'< 2%':>8}{'cặp khớp':>10}{'ms':>7}")
        for (src, feat), rs in agg.items():
            ok = [r for r in rs if r["ok"]]
            e = np.array([r["err"] for r in ok]) if ok else np.array([np.nan])
            row = {"data": data, "source": src, "feat": feat, "n": len(rs),
                   "matched": round(100 * len(ok) / len(rs), 1),
                   "err_median": round(float(np.median(e)), 3), "err_mean": round(float(np.mean(e)), 3),
                   "under1": round(100 * float(np.mean(e < 1)), 1), "under2": round(100 * float(np.mean(e < 2)), 1),
                   "inliers": round(float(np.mean([r["inl"] for r in rs])), 1),
                   "ms": round(float(np.mean([r["ms"] for r in rs])), 0)}
            out_rows.append(row)
            print(f"{src:<8}{feat:<11}{row['matched']:>9.1f}%{row['err_median']:>10.2f}%{row['err_mean']:>10.2f}%"
                  f"{row['under1']:>7.1f}%{row['under2']:>7.1f}%{row['inliers']:>10.0f}{row['ms']:>7.0f}")
    dst = ROOT / "outputs" / f"warp_quality_{args.split}.csv"
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nghi vào {dst}\n(< 1%, < 2%: tỉ lệ trong số ảnh ghép được)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
