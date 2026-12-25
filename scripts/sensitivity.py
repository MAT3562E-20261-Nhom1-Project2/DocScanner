"""Đo vai trò của không gian màu, bộ lọc, phần tử cấu trúc và độ nhạy tham số của bộ dò góc.

    python scripts/sensitivity.py --table mau                      # ảnh xám, kênh L, Lab
    python scripts/sensitivity.py --table loc                      # không lọc, Gauss, trung vị
    python scripts/sensitivity.py --table hinhthai                 # kích thước, hình dạng phần tử cấu trúc
    python scripts/sensitivity.py --table khoplai                  # khớp lại cạnh có và không có RANSAC
    python scripts/sensitivity.py --table thamso                   # tăng giảm từng tham số
    python scripts/sensitivity.py --table mau --data smartdoc --every 10

Mỗi cấu hình đổi một vài hằng số ở đầu src/detect.py, các hằng số khác giữ nguyên, rồi chạy
lại toàn bộ bộ dò trên cùng tập ảnh. Chỉ chạy trên tập dev. Mục đích là xem kết quả phụ thuộc
vào lựa chọn đó tới đâu, không phải để tìm lại tham số. Kết quả ghi vào
outputs/sensitivity/<bảng>_<bộ dữ liệu>.csv (tổng hợp) và ..._per_image.csv.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, run_pool, score_quad, utf8_output  # noqa: E402
from src import detect as D  # noqa: E402

RECT, ELLIPSE = cv2.MORPH_RECT, cv2.MORPH_ELLIPSE
REGION = {"sources": ("region",)}

# tên cấu hình -> (hằng số đổi trong src.detect, tham số của detect_with_score)
TABLES = {
    "mau": {
        "chỉ vùng, ảnh xám": ({"SPACE": "gray", "CHROMA_PLANES": False}, REGION),
        "chỉ vùng, kênh L": ({"SPACE": "l", "CHROMA_PLANES": False}, REGION),
        "chỉ vùng, Lab": ({}, REGION),
        "đủ nguồn, ảnh xám": ({"SPACE": "gray", "CHROMA_PLANES": False}, {}),
        "đủ nguồn, kênh L": ({"SPACE": "l", "CHROMA_PLANES": False}, {}),
        "Lab, bỏ chroma": ({"CHROMA_PLANES": False}, {}),
        "Lab, gradient chỉ L": ({"COLOR_GRAD": False}, {}),
        "Lab đầy đủ": ({}, {}),
    },
    "loc": {
        "không lọc": ({"PREFILTER": "none"}, {}),
        "Gauss 3": ({"PREFILTER": "gauss", "MEDIAN_K": 3}, {}),
        "Gauss 5": ({"PREFILTER": "gauss", "MEDIAN_K": 5}, {}),
        "Gauss 7": ({"PREFILTER": "gauss", "MEDIAN_K": 7}, {}),
        "trung vị 3": ({"MEDIAN_K": 3}, {}),
        "trung vị 5": ({"MEDIAN_K": 5}, {}),
        "trung vị 7": ({}, {}),
        "trung vị 9": ({"MEDIAN_K": 9}, {}),
    },
    "hinhthai": {
        "vuông, mặt nạ 3": ({"MASK_K": 3}, {}),
        "vuông, mặt nạ 7": ({}, {}),
        "vuông, mặt nạ 11": ({"MASK_K": 11}, {}),
        "vuông, mặt nạ 15": ({"MASK_K": 15}, {}),
        "ellipse, mặt nạ 7": ({"KERNEL": ELLIPSE}, {}),
        "đóng biên 3": ({"EDGE_CLOSE": (3,)}, {}),
        "đóng biên 7": ({"EDGE_CLOSE": (7,)}, {}),
        "đóng biên 5, 11": ({"EDGE_CLOSE": (5, 11)}, {}),
        "black-hat 5": ({"INK_K": 5}, {}),
        "black-hat 15": ({"INK_K": 15}, {}),
        "chỉ vùng, vuông 3": ({"MASK_K": 3}, REGION),
        "chỉ vùng, vuông 7": ({}, REGION),
        "chỉ vùng, vuông 11": ({"MASK_K": 11}, REGION),
        "chỉ vùng, vuông 15": ({"MASK_K": 15}, REGION),
        "chỉ vùng, ellipse 7": ({"KERNEL": ELLIPSE}, REGION),
        "chỉ vùng, không mở/đóng": ({"MASK_K": 1}, REGION),
    },
    "khoplai": {
        "không khớp lại": ({}, {"use_refine": False}),
        "bình phương nhỏ nhất": ({"REFINE_RANSAC": False}, {}),
        "RANSAC + bình phương nhỏ nhất": ({}, {}),
    },
    "thamso": {
        "mặc định": ({}, {}),
        "Canny 15/45": ({"CANNY": (15, 45)}, {}),
        "Canny 20/60": ({"CANNY": (20, 60)}, {}),
        "Canny 45/135": ({"CANNY": (45, 135)}, {}),
        "Canny 60/180": ({"CANNY": (60, 180)}, {}),
        "độ trắng 1": ({"WHITE_C": 1.0}, {}),
        "độ trắng 3": ({"WHITE_C": 3.0}, {}),
        "độ trắng 4": ({"WHITE_C": 4.0}, {}),
        "nhạt màu 2": ({"PALE_C": 2.0}, {}),
        "nhạt màu 6": ({"PALE_C": 6.0}, {}),
        "nhạt màu 8": ({"PALE_C": 8.0}, {}),
        "gradient 3,5": ({"GRAD_MIN": 3.5}, {}),
        "gradient 10,5": ({"GRAD_MIN": 10.5}, {}),
        "gradient 14": ({"GRAD_MIN": 14.0}, {}),
        "khoảng cách màu 7": ({"DELTA_FULL": 7.0}, {}),
        "khoảng cách màu 21": ({"DELTA_FULL": 21.0}, {}),
        "khoảng cách màu 28": ({"DELTA_FULL": 28.0}, {}),
        "trọng số biên 0,35": ({"COV_WEIGHT": 0.35}, {}),
        "trọng số biên 0,45": ({"COV_WEIGHT": 0.45}, {}),
        "trọng số biên 0,65": ({"COV_WEIGHT": 0.65}, {}),
        "trọng số biên 0,75": ({"COV_WEIGHT": 0.75}, {}),
        "bao ngoài 0,75": ({"OUTER_SCORE": 0.75}, {}),
        "bao ngoài 0,80": ({"OUTER_SCORE": 0.80}, {}),
        "bao ngoài 0,90": ({"OUTER_SCORE": 0.90}, {}),
        "bao ngoài 0,95": ({"OUTER_SCORE": 0.95}, {}),
    },
}


def run_config(bgr, constants, kwargs):
    """Chạy bộ dò với vài hằng số bị đổi, rồi trả các hằng số về như cũ."""
    old = {k: getattr(D, k) for k in constants}
    try:
        for k, v in constants.items():
            setattr(D, k, v)
        t0 = time.perf_counter()
        q, _ = D.detect_with_score(bgr, **kwargs)
        return q, 1000 * (time.perf_counter() - t0)
    finally:
        for k, v in old.items():
            setattr(D, k, v)


def work(task):
    lab, table = task
    bgr = cv2.imread(lab["path"])
    out = []
    for name, (constants, kwargs) in TABLES[table].items():
        q, ms = run_config(bgr, constants, kwargs)
        iou, corner, _ = score_quad(q, lab)
        out.append(dict(config=name, image=lab["key"], cat=lab["cat"], group=lab["group"],
                        iou=iou, corner=corner, ms=ms))
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Vai trò từng lựa chọn và độ nhạy tham số của bộ dò")
    ap.add_argument("--table", nargs="+", default=list(TABLES), choices=list(TABLES))
    ap.add_argument("--data", default="selfcap", choices=["selfcap", "smartdoc"])
    ap.add_argument("--every", type=int, default=1, help="lấy 1 trong mỗi every ảnh")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    items = load_items(args.data, "dev", args.every)
    out = ROOT / "outputs" / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    for table in args.table:
        rows = [r for rs in run_pool(work, [(it, table) for it in items], args.workers, every=10 ** 6)
                for r in rs]
        groups = sorted({r["group"] for r in rows})
        cats = sorted({r["cat"] for r in rows}) if args.data == "selfcap" else []
        print(f"\nbảng {table}, {args.data} dev, {len(items)} ảnh; cột nhóm là tỉ lệ đạt (%)")
        print(f"{'cấu hình':<31}{'đạt %':>7}{'IoU tb':>8}{'góc %':>7}{'ms':>6}"
              + "".join(f"{g[-9:]:>11}" for g in groups + cats))
        summary = []
        for name in TABLES[table]:
            rs = [r for r in rows if r["config"] == name]
            iou = np.array([r["iou"] for r in rs])
            s = dict(config=name, n=len(rs), pass_rate=100 * float((iou >= 0.9).mean()),
                     iou=float(iou.mean()), corner=float(np.nanmean([r["corner"] for r in rs])),
                     ms=float(np.mean([r["ms"] for r in rs])))
            for key, vals in (("group", groups), ("cat", cats)):
                for v in vals:
                    s[v] = 100 * float(np.mean([r["iou"] >= 0.9 for r in rs if r[key] == v]))
            summary.append(s)
            print(f"{name:<31}{s['pass_rate']:>7.1f}{s['iou']:>8.3f}{s['corner']:>7.2f}{s['ms']:>6.0f}"
                  + "".join(f"{s[g]:>11.1f}" for g in groups + cats), flush=True)
        for suffix, data in (("", summary), ("_per_image", rows)):
            with (out / f"{table}_{args.data}{suffix}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"\nghi vào {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
