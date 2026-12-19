"""So sánh các bộ dò góc trên cùng dữ liệu và cùng thước đo.

    python scripts/compare_detectors.py --data selfcap --split dev
    python scripts/compare_detectors.py --data smartdoc --split dev --methods canny-contour hough detect
    python scripts/compare_detectors.py --data selfcap --ablation      # bỏ từng phần của bộ dò

Phương pháp:
    canny-contour   Canny + đường bao lớn nhất (đối chứng 1, src/baselines.py)
    hough           Canny + Hough, tứ giác từ hai cặp đường thẳng (đối chứng 2)
    detect          bộ dò của dự án (src/detect.py)
    detect+subpix   bộ dò, rồi khớp lại cạnh ở độ phân giải gốc (src/subpix.py)
Thí nghiệm bỏ từng phần (--ablation): chi-vung, chi-bien, chi-doan (một nguồn ứng viên),
bo-khop-lai (không khớp lại cạnh), bo-bao-ngoai (không có luật đường bao ngoài cùng),
bo-mau (điểm cạnh không tính khoảng cách màu hai bên), bo-trong (không so sắc màu phía
trong giữa các cạnh).

Ghi dự đoán từng ảnh vào <out>/<phương pháp>/ (cùng định dạng scripts/run_all.py, chấm lại
được bằng scripts/eval.py), bảng tổng hợp vào <out>/summary.csv và kết quả từng ảnh vào
<out>/per_image.csv.
"""
import argparse
import csv
import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, pct, run_pool, score_quad, utf8_output  # noqa: E402

METHODS = {
    "canny-contour": ("src.baselines", "detect_contour", {}),
    "hough": ("src.baselines", "detect_hough", {}),
    "detect": ("src.detect", "detect_with_score", {}),
    "detect+subpix": ("src.subpix", "detect_refined", {}),
}
ABLATION = {
    "chi-vung": ("src.detect", "detect_with_score", {"sources": ("region",)}),
    "chi-bien": ("src.detect", "detect_with_score", {"sources": ("edge",)}),
    "chi-doan": ("src.detect", "detect_with_score", {"sources": ("line",)}),
    "bo-khop-lai": ("src.detect", "detect_with_score", {"use_refine": False}),
    "bo-bao-ngoai": ("src.detect", "detect_with_score", {"use_outer": False}),
    "bo-mau": ("src.detect", "detect_with_score", {"color_term": False}),
    "bo-trong": ("src.detect", "detect_with_score", {"interior_term": False}),
}
ALL = {**METHODS, **ABLATION}
_cache = {}


def get_fn(name):
    if name not in _cache:
        mod, fn, kw = ALL[name]
        f = getattr(importlib.import_module(mod), fn)
        _cache[name] = (f, kw)
    return _cache[name]


def as_quad(ret):
    if isinstance(ret, tuple):
        ret = ret[0]
    if ret is None:
        return None
    q = np.asarray(ret, np.float64).reshape(-1, 2)
    return q if q.shape == (4, 2) and np.all(np.isfinite(q)) else None


def work(task):
    """Chạy mọi phương pháp trên một ảnh: {tên: (tứ giác hoặc None, ms)}."""
    path, names, transform = task
    bgr = cv2.imread(path)
    if transform is not None:
        bgr = transform(bgr)
    out = {}
    for name in names:
        f, kw = get_fn(name)
        t0 = time.perf_counter()
        q = as_quad(f(bgr, **kw))
        out[name] = (None if q is None else q.tolist(), (time.perf_counter() - t0) * 1000)
    return out


def summarize(rows, names, key):
    """{phương pháp: {nhóm: tỉ lệ đạt}} theo khoá key ('group' hoặc 'cat')."""
    res = {}
    for n in names:
        g = defaultdict(list)
        for r in rows:
            if r["method"] == n:
                g[r[key]].append(r["iou"] >= 0.9)
        res[n] = {k: float(np.mean(v)) for k, v in sorted(g.items())}
    return res


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="So sánh các bộ dò góc trên cùng bộ dữ liệu")
    ap.add_argument("--data", default="selfcap", help="selfcap, smartdoc hoặc đường dẫn")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(ALL))
    ap.add_argument("--ablation", action="store_true", help="thêm các thí nghiệm bỏ từng phần")
    ap.add_argument("--every", type=int, default=1, help="lấy 1 trong mỗi every ảnh")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="mặc định outputs/compare/<data>_<split>")
    args = ap.parse_args()

    names = list(dict.fromkeys(args.methods + (list(ABLATION) if args.ablation else [])))
    items = load_items(args.data, args.split, args.every)
    out = args.out or ROOT / "outputs" / "compare" / f"{Path(str(args.data)).name}_{args.split}"
    print(f"{len(items)} ảnh, phương pháp: {', '.join(names)}")
    results = run_pool(work, [(it["path"], names, None) for it in items], args.workers)

    rows = []
    for it, res in zip(items, results):
        for n in names:
            q, ms = res[n]
            iou, cerr, ji = score_quad(q, it)
            rows.append(dict(method=n, image=it["key"], cat=it["cat"], group=it["group"],
                             iou=iou, corner=cerr, ji=ji, ms=ms, found=q is not None))
            dst = out / n / it["cat"] / (Path(it["key"]).stem + ".json")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps({"image": it["key"], "width": it["width"],
                                       "height": it["height"], "corners": q,
                                       "source": n, "ms": round(ms, 1)}), encoding="utf-8")

    summary = []
    print(f"\n{'phương pháp':<15}{'n':>6}{'đạt %':>8}{'IoU tb':>8}{'IoU tv':>8}{'góc %':>8}"
          f"{'JI':>8}{'không ra':>10}{'ms':>7}")
    for n in names:
        rs = [r for r in rows if r["method"] == n]
        iou = np.array([r["iou"] for r in rs])
        cerr = np.array([r["corner"] for r in rs])
        ji = np.array([r["ji"] for r in rs])
        s = dict(method=n, n=len(rs), pass_rate=float((iou >= 0.9).mean()),
                 iou_mean=float(iou.mean()), iou_median=float(np.median(iou)),
                 corner=float(np.nanmean(cerr)) if np.isfinite(cerr).any() else float("nan"),
                 ji=float(np.nanmean(ji)) if np.isfinite(ji).any() else float("nan"),
                 none=sum(not r["found"] for r in rs), ms=float(np.mean([r["ms"] for r in rs])))
        summary.append(s)
        print(f"{n:<15}{s['n']:>6}{pct(s['pass_rate']):>8}{s['iou_mean']:>8.3f}"
              f"{s['iou_median']:>8.3f}{s['corner']:>8.2f}{s['ji']:>8.3f}{s['none']:>10}"
              f"{s['ms']:>7.0f}")

    for key, title in (("group", "tỉ lệ đạt (%) theo mức khó / nền"), ("cat", "tỉ lệ đạt (%) theo nhóm")):
        tab = summarize(rows, names, key)
        groups = list(next(iter(tab.values())))
        print(f"\n{title}")
        print(f"{'':<15}" + "".join(f"{g[:12]:>13}" for g in groups))
        for n in names:
            print(f"{n:<15}" + "".join(f"{pct(tab[n][g]):>13}" for g in groups))
            summary[names.index(n)].update({f"{key}:{g}": tab[n][g] for g in groups})

    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nghi vào {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
