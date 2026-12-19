"""Đánh giá bước xoay về chiều đọc (src/orient.py) và so với chế độ nhận hướng của Tesseract.

    python scripts/orient_eval.py                     # ảnh tự chụp, tập dev
    python scripts/orient_eval.py --data smartdoc --split test --every 5

Ảnh nắn từ góc nhãn được xoay về chiều đứng thẳng (theo labels/orientation_selfcap.json với
ảnh tự chụp; ảnh SmartDoc nắn từ nhãn đã đứng thẳng), rồi xoay thêm 0, 90, 180, 270 độ để có
đủ 4 hướng. Mỗi cách đoán góc cần xoay; báo độ chính xác 4 hướng, độ chính xác bước ngang/dọc
và độ chính xác bước xuôi/ngược khi đã biết đúng ngang/dọc.
    profile   hồ sơ chiếu + bất đối xứng trên/dưới của dòng chữ
    hog       hồ sơ chiếu + HOG và SVM tuyến tính
    tesseract chế độ OSD (--psm 0) của Tesseract
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, run_pool, utf8_output  # noqa: E402
from src.orient import hog_score, line_direction, profile_score, rotate  # noqa: E402
from src.warp import warp  # noqa: E402

ORIENT = ROOT / "labels" / "orientation_selfcap.json"


def work(task):
    path, corners, rot, with_osd = task
    upright = rotate(warp(cv2.imread(path), corners), rot)
    out = []
    for k in (0, 90, 180, 270):
        img = rotate(upright, k)
        truth = (360 - k) % 360
        horiz, ratio = line_direction(img)
        base = 0 if horiz else 90
        flat = rotate(img, base)
        res = {"truth": truth, "dir_ok": horiz == (k in (0, 180)), "ratio": ratio}
        # Bước xuôi/ngược đo riêng trên ảnh đã nằm ngang đúng (dùng nhãn), để không lẫn lỗi bước 1.
        level = rotate(img, 0 if k in (0, 180) else 90)
        level_up = (k == 0) or (k == 270)        # sau khi xoay 90 thì ảnh k=270 đứng thẳng
        for name, fn in (("profile", profile_score), ("hog", hog_score)):
            s_flat = fn(flat)
            res[name] = (base + (180 if s_flat < 0 else 0)) % 360
            res[name + "_flip_ok"] = (fn(level) >= 0) == level_up
        if with_osd:
            from scripts.tess import osd
            r, _ = osd(img)
            res["tesseract"] = r if r is not None else -1
        out.append(res)
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Đánh giá xoay về chiều đọc")
    ap.add_argument("--data", default="selfcap")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-tesseract", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    items = load_items(args.data, args.split, args.every)
    if args.data == "selfcap":
        orient = json.loads(ORIENT.read_text(encoding="utf-8"))
        if args.split not in orient:
            raise SystemExit(f"chưa có nhãn chiều đọc cho tập {args.split}")
        rots = [orient[args.split][it["key"]] for it in items]
    else:
        rots = [0] * len(items)
    tasks = [(it["path"], it["corners"], r, not args.no_tesseract) for it, r in zip(items, rots)]
    if not args.no_tesseract:
        from scripts.tess import setup
        setup(["osd"])                                  # tải dữ liệu còn thiếu một lần
    print(f"{len(items)} ảnh x 4 hướng")
    res = [r for rs in run_pool(work, tasks, args.workers, every=50, chunksize=1) for r in rs]
    cats = [it["cat"] for it in items for _ in range(4)]

    names = ["profile", "hog"] + ([] if args.no_tesseract else ["tesseract"])
    print(f"\nngang/dọc đúng (hồ sơ chiếu): {np.mean([r['dir_ok'] for r in res]):.1%}")
    for n in ("profile", "hog"):
        print(f"xuôi/ngược đúng khi đã biết ngang/dọc, {n}: "
              f"{np.mean([r[n + '_flip_ok'] for r in res]):.1%}")
    print(f"\n{'cách':<12}{'đúng 4 hướng':>14}" + "".join(f"{c[:11]:>13}" for c in sorted(set(cats))))
    for n in names:
        ok = np.array([r[n] == r["truth"] for r in res])
        by = defaultdict(list)
        for c, o in zip(cats, ok):
            by[c].append(o)
        print(f"{n:<12}{ok.mean():>14.1%}" + "".join(f"{np.mean(by[c]):>13.1%}" for c in sorted(by)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
