"""So các cách tinh chỉnh góc ở độ phân giải gốc (src/subpix.py), trên tập dev.

    python scripts/refine_eval.py
    python scripts/refine_eval.py --data smartdoc --every 5

Đầu vào là góc của bộ dò đã ghi sẵn bởi scripts/compare_detectors.py (thư mục detect), để
chỉ đo riêng bước tinh chỉnh. Báo sai số góc trung bình và trung vị (% đường chéo ảnh), IoU
và tỉ lệ đạt, tách riêng các ảnh bộ dò đã đạt (IoU >= 0,9): tinh chỉnh chỉ có ý nghĩa khi
tứ giác đã đúng chỗ.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, run_pool, score_quad, utf8_output  # noqa: E402
from src.subpix import refine_edges, refine_harris, refine_subpix  # noqa: E402

METHODS = {"không": None, "khớp cạnh": refine_edges, "cornerSubPix": refine_subpix,
           "Harris": refine_harris}


def work(task):
    path, pred, lab = task
    img = cv2.imread(path)
    out = {}
    for name, fn in METHODS.items():
        t0 = time.perf_counter()
        q = pred if fn is None else fn(img, pred)
        ms = 1000 * (time.perf_counter() - t0)
        iou, cerr, _ = score_quad(q, lab)
        out[name] = (iou, cerr, ms)
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="So các cách tinh chỉnh góc")
    ap.add_argument("--data", default="selfcap")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    preds = ROOT / "outputs" / "compare" / f"{args.data}_dev" / "detect"
    tasks = []
    for it in load_items(args.data, "dev", args.every):
        p = preds / it["cat"] / (Path(it["key"]).stem + ".json")
        c = json.loads(p.read_text(encoding="utf-8"))["corners"]
        if c is not None:
            tasks.append((it["path"], np.asarray(c, np.float64), it))
    res = run_pool(work, tasks, args.workers, every=200, chunksize=4)
    base_ok = np.array([r["không"][0] >= 0.9 for r in res])
    print(f"\n{len(res)} ảnh, {base_ok.sum()} ảnh bộ dò đã đạt")
    print(f"{'cách':<14}{'đạt %':>8}{'IoU tb':>8}{'góc tb %':>10}{'góc tv %':>10}"
          f"{'góc tb % (ảnh đạt)':>20}{'tốt hơn':>9}{'ms':>6}")
    base_err = np.array([r["không"][1] for r in res])
    for name in METHODS:
        iou = np.array([r[name][0] for r in res])
        err = np.array([r[name][1] for r in res])
        ms = np.mean([r[name][2] for r in res])
        better = np.mean(err[base_ok] < base_err[base_ok] - 1e-9)
        print(f"{name:<14}{100 * np.mean(iou >= 0.9):>8.1f}{iou.mean():>8.3f}{err.mean():>10.3f}"
              f"{np.median(err):>10.3f}{err[base_ok].mean():>20.3f}{100 * better:>8.1f}%{ms:>6.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
