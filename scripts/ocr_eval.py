"""Đo độ dễ đọc bằng OCR: tỉ lệ lỗi ký tự (CER) và lỗi từ (WER) của Tesseract.

    python scripts/ocr_eval.py                       # góc nhãn: chỉ đo bước làm sạch
    python scripts/ocr_eval.py --corners detect      # góc bộ dò và tự xoay chiều đọc: cả pipeline

Dùng các tờ có văn bản chuẩn trong labels/ocr_reference.json (A4 in tiếng Việt và hoá đơn
tiếng Anh, tập dev), mỗi tờ ở cả 4 mức S1-S4. Với mỗi ảnh:
    goc       ảnh chụp, chưa nắn (Tesseract tự đoán hướng trang)
    nan       ảnh đã nắn, xoay về chiều đọc theo labels/orientation_selfcap.json (góc nhãn)
              hoặc theo src.orient.orientation (góc bộ dò)
    <method>  ảnh đã nắn rồi làm sạch bằng src.enhance (xem METHODS)
Mọi ảnh được phóng 2 lần (nội suy bậc ba) trước khi đưa vào Tesseract, vì chữ trong ảnh
1280 px chỉ cao khoảng 8-10 px, thấp hơn cỡ chữ Tesseract đọc tốt.
Cần Tesseract và dữ liệu ngôn ngữ, xem scripts/tess.py.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, run_pool, utf8_output  # noqa: E402
from scripts.tess import cer, ocr, setup, wer  # noqa: E402
from src.detect import detect  # noqa: E402
from src.enhance import enhance  # noqa: E402
from src.orient import orientation, rotate  # noqa: E402
from src.warp import warp  # noqa: E402

REF = ROOT / "labels" / "ocr_reference.json"
ORIENT = ROOT / "labels" / "orientation_selfcap.json"
METHODS = ["goc", "nan", "gray", "normalize", "normalize_gray", "clahe", "otsu", "adaptive",
           "sauvola", "clahe_otsu", "normalize_otsu", "normalize_sauvola",
           "adaptive+clean", "sauvola+clean", "normalize_otsu+clean", "auto"]


def prepare(img, method):
    if method == "nan":
        return img
    name, _, opt = method.partition("+")
    return enhance(img, name, clean=opt == "clean")


def work(task):
    it, corners, methods, lang, ref, rot = task
    bgr = cv2.imread(it["path"])
    out = {}
    flat = None
    if corners is not None:
        flat = warp(bgr, corners)
        flat = rotate(flat, orientation(flat) if rot is None else rot)
    for m in methods:
        if m == "goc":
            img, psm = bgr, 1          # tự nhận hướng trang và bố cục
        elif flat is None:
            out[m] = (1.0, 1.0)        # không dò được tờ giấy: coi như không đọc được gì
            continue
        else:
            img, psm = prepare(flat, m), 3
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        text = ocr(big, lang, psm)
        out[m] = (cer(ref, text), wer(ref, text))
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Đo CER/WER của Tesseract trên ảnh trước và sau khi quét")
    ap.add_argument("--corners", default="label", choices=["label", "detect"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="mặc định outputs/ocr_<corners>.csv")
    args = ap.parse_args()

    refs = json.loads(REF.read_text(encoding="utf-8"))
    orient = json.loads(ORIENT.read_text(encoding="utf-8"))["dev"]
    items = [it for it in load_items("selfcap", "dev") if f"{it['cat']}/{it['doc']}" in refs["docs"]]
    print(f"{len(items)} ảnh của {len(refs['docs'])} tờ, góc {args.corners}, "
          f"{len(args.methods)} cách")
    tasks = []
    for it in items:
        if args.corners == "label":
            corners = it["corners"]
        else:
            corners = detect(cv2.imread(it["path"]))
        tasks.append((it, corners, args.methods, refs["lang"][it["cat"]],
                      refs["docs"][f"{it['cat']}/{it['doc']}"],
                      orient[it["key"]] if args.corners == "label" else None))
    setup(sorted(set(t[3] for t in tasks)))      # tải dữ liệu ngôn ngữ còn thiếu một lần
    results = run_pool(work, tasks, args.workers, every=10, chunksize=1)

    rows = []
    for it, res in zip(items, results):
        for m in args.methods:
            c, w = res[m]
            rows.append(dict(method=m, image=it["key"], cat=it["cat"], group=it["group"],
                             cer=c, wer=w))

    groups = sorted({r["group"] for r in rows})
    cats = sorted({r["cat"] for r in rows})
    print(f"\n{'cách':<22}{'CER %':>8}{'WER %':>8}" + "".join(f"{g:>8}" for g in groups)
          + "".join(f"{c[:10]:>12}" for c in cats))
    summary = []
    for m in args.methods:
        rs = [r for r in rows if r["method"] == m]
        by_g = {g: np.mean([r["cer"] for r in rs if r["group"] == g]) for g in groups}
        by_c = {c: np.mean([r["cer"] for r in rs if r["cat"] == c]) for c in cats}
        s = dict(method=m, cer=float(np.mean([r["cer"] for r in rs])),
                 wer=float(np.mean([r["wer"] for r in rs])),
                 **{f"cer:{g}": float(v) for g, v in by_g.items()},
                 **{f"cer:{c}": float(v) for c, v in by_c.items()})
        summary.append(s)
        print(f"{m:<22}{100 * s['cer']:>8.1f}{100 * s['wer']:>8.1f}"
              + "".join(f"{100 * by_g[g]:>8.1f}" for g in groups)
              + "".join(f"{100 * by_c[c]:>12.1f}" for c in cats))

    out = args.out or ROOT / "outputs" / f"ocr_{args.corners}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with out.with_name(out.stem + "_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nghi vào {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
