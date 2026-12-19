"""Thử độ bền của các bộ dò góc khi ảnh bị làm xấu có kiểm soát.

    python scripts/robustness.py                      # ảnh tự chụp, dev
    python scripts/robustness.py --data smartdoc --every 10

Mỗi ảnh dev được làm xấu theo từng kiểu, từng mức (có seed cố định), rồi chạy ba bộ dò:
Canny + đường bao, Hough và bộ dò của nhóm. Với phép xoay thì nhãn góc được xoay theo.
Báo tỉ lệ đạt (IoU >= 0,9) theo mức; ghi bảng vào outputs/robustness_<data>.csv.

Các kiểu làm xấu (mức 0 là ảnh gốc):
    gauss      nhiễu Gauss, độ lệch chuẩn sigma (thang 0-255)
    salt       nhiễu muối tiêu, tỉ lệ điểm ảnh bị hỏng
    poisson    nhiễu Poisson (nhiễu lượng tử ánh sáng), ảnh tối đi k lần trước khi lấy mẫu
    blur       mờ Gauss, sigma tính theo phần nghìn cạnh dài
    motion     mờ chuyển động ngang, độ dài vệt theo phần trăm cạnh dài
    jpeg       nén JPEG ở chất lượng q
    dark       tối đi theo gamma (giá trị lớn hơn 1 là tối hơn)
    scale      thu nhỏ ảnh, cạnh dài còn bao nhiêu pixel
    rotate     xoay ảnh quanh tâm (độ), giữ nguyên khung, nhãn xoay theo
"""
import argparse
import csv
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, run_pool, utf8_output  # noqa: E402
from scripts.eval import quad_iou  # noqa: E402
from src.baselines import detect_contour, detect_hough  # noqa: E402
from src.detect import detect  # noqa: E402

LEVELS = {
    "gauss": [0, 10, 20, 35, 50],
    "salt": [0, 0.01, 0.03, 0.06, 0.10],
    "poisson": [0, 4, 8, 16, 32],
    "blur": [0, 2, 4, 6, 10],
    "motion": [0, 1, 2, 4, 6],
    "jpeg": [100, 50, 25, 10, 5],
    "dark": [1.0, 1.5, 2.0, 3.0, 4.0],
    "scale": [0, 960, 640, 480, 320],
    "rotate": [0, 5, 15, 30, 45],
}
DETECTORS = {"canny-contour": detect_contour, "hough": detect_hough, "detect": detect}


def degrade(img, corners, kind, level, rng):
    """Ảnh đã làm xấu và nhãn góc tương ứng (đổi theo khi thu nhỏ hoặc xoay)."""
    q = np.asarray(corners, np.float64)
    if kind == "gauss" and level:
        img = np.clip(img + rng.normal(0, level, img.shape), 0, 255).astype(np.uint8)
    elif kind == "salt" and level:
        img = img.copy()
        m = rng.random(img.shape[:2])
        img[m < level / 2] = 0
        img[(m >= level / 2) & (m < level)] = 255
    elif kind == "poisson" and level:
        lam = img.astype(np.float64) / level
        img = np.clip(rng.poisson(lam) * level, 0, 255).astype(np.uint8)
    elif kind == "blur" and level:
        img = cv2.GaussianBlur(img, (0, 0), level / 1000 * max(img.shape[:2]))
    elif kind == "motion" and level:
        n = max(3, round(level / 100 * max(img.shape[:2])))
        k = np.zeros((n, n), np.float32)
        k[n // 2, :] = 1.0 / n
        img = cv2.filter2D(img, -1, k)
    elif kind == "jpeg" and level < 100:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, level])[1],
                           cv2.IMREAD_COLOR)
    elif kind == "dark" and level != 1.0:
        lut = (255 * (np.arange(256) / 255.0) ** level).astype(np.uint8)
        img = cv2.LUT(img, lut)
    elif kind == "scale" and level:
        s = level / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            q = q * s
    elif kind == "rotate" and level:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), level, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        q = np.hstack([q, np.ones((4, 1))]) @ M.T
    return img, q


def work(task):
    path, corners, key, kinds = task
    base = cv2.imread(path)
    out = []
    for kind in kinds:
        for li, level in enumerate(LEVELS[kind]):
            if li == 0 and kind != kinds[0]:
                continue                       # ảnh gốc chỉ chạy một lần
            rng = np.random.default_rng(zlib.crc32(f"{key}/{kind}/{level}".encode()))
            img, q = degrade(base, corners, kind, level, rng)
            for name, fn in DETECTORS.items():
                pred = fn(img)
                iou = quad_iou(pred, q) if pred is not None else 0.0
                out.append(("goc" if li == 0 else kind, level, name, iou))
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Thử độ bền các bộ dò góc")
    ap.add_argument("--data", default="selfcap")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--kinds", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    items = load_items(args.data, "dev", args.every)
    tasks = [(it["path"], it["corners"], it["key"], args.kinds) for it in items]
    print(f"{len(items)} ảnh, {len(args.kinds)} kiểu làm xấu, {len(DETECTORS)} bộ dò")
    rows = [r for rs in run_pool(work, tasks, args.workers, every=10, chunksize=1) for r in rs]

    agg = {}
    for kind, level, name, iou in rows:
        agg.setdefault((kind, level, name), []).append(iou)
    base = {n: np.mean(np.array(agg[("goc", LEVELS[args.kinds[0]][0], n)]) >= 0.9) for n in DETECTORS}
    out_rows = []
    print(f"\ntỉ lệ đạt (%), IoU >= 0,9; ảnh gốc: " +
          ", ".join(f"{n} {100 * v:.1f}" for n, v in base.items()))
    print(f"{'kiểu':<9}{'mức':>8}" + "".join(f"{n:>15}" for n in DETECTORS))
    for kind in args.kinds:
        for level in LEVELS[kind][1:]:
            vals = {n: np.array(agg[(kind, level, n)]) for n in DETECTORS}
            print(f"{kind:<9}{level:>8}" + "".join(f"{100 * np.mean(v >= 0.9):>15.1f}" for v in vals.values()))
            for n, v in vals.items():
                out_rows.append({"kind": kind, "level": level, "method": n, "n": len(v),
                                 "pass": round(100 * np.mean(v >= 0.9), 2),
                                 "iou_mean": round(float(v.mean()), 4)})
    for n in DETECTORS:
        v = np.array(agg[("goc", LEVELS[args.kinds[0]][0], n)])
        out_rows.insert(0, {"kind": "goc", "level": 0, "method": n, "n": len(v),
                            "pass": round(100 * np.mean(v >= 0.9), 2), "iou_mean": round(float(v.mean()), 4)})
    dst = ROOT / "outputs" / f"robustness_{args.data}.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nghi vào {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
