"""So các cách nội suy khi nắn: láng giềng gần nhất, song tuyến, bậc ba, Lanczos.

    python scripts/interp_eval.py             # ảnh tổng hợp có đáp án
    python scripts/interp_eval.py --ocr       # thêm CER trên ảnh tự chụp dev, góc nhãn

Ảnh tổng hợp: chiếu bản gốc của các tờ SmartDoc dev vào khung ảnh 1280x960 bằng một camera
lỗ kim nghiêng 0, 25 và 45 độ (chiếu ở độ phân giải gấp 3 rồi thu nhỏ như cảm biến thật),
nắn lại từ đúng 4 góc rồi so với bản gốc co về cùng kích thước: PSNR trên cả trang và độ nét
(phương sai Laplacian) so với bản gốc.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATASETS, load_items, run_pool, utf8_output  # noqa: E402
from src.warp import output_size, warp  # noqa: E402

INTERPS = {"láng giềng gần nhất": cv2.INTER_NEAREST, "song tuyến": cv2.INTER_LINEAR,
           "bậc ba": cv2.INTER_CUBIC, "Lanczos": cv2.INTER_LANCZOS4}
TILTS = (0, 25, 45)
W, H, SS, F = 1280, 960, 3, 0.75


def project(tilt, spin=10.0, dist=1.9):
    """4 góc tờ A4 (cạnh dài 1) trong khung W x H, camera tiêu cự F * W, giấy nghiêng tilt độ."""
    a, b = math.radians(tilt), math.radians(spin)
    x, y = 0.5 / math.sqrt(2), 0.5
    P = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]])
    Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    P = P @ Rz.T @ Rx.T + [0, 0, dist * F * W / H]
    return P[:, :2] / P[:, 2:] * F * W + [W / 2, H / 2]


def work(path):
    ref = cv2.imread(path)
    out = []
    for tilt in TILTS:
        q = project(tilt)
        h, w = ref.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, (q * SS).astype(np.float32))
        big = cv2.warpPerspective(ref, M, (W * SS, H * SS), flags=cv2.INTER_AREA, borderValue=(90, 110, 120))
        photo = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
        size = output_size(q, photo.shape)
        want = cv2.resize(ref, size, interpolation=cv2.INTER_AREA)
        sharp = cv2.Laplacian(cv2.cvtColor(want, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        for name, inter in INTERPS.items():
            t0 = time.perf_counter()
            flat = warp(photo, q, interp=inter)
            ms = 1000 * (time.perf_counter() - t0)
            err = np.mean((flat[4:-4, 4:-4].astype(np.float32) - want[4:-4, 4:-4]) ** 2)
            g = cv2.Laplacian(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            out.append((tilt, name, 10 * math.log10(255 ** 2 / err), g / sharp, ms))
    return out


def ocr_work(task):
    from scripts.tess import cer, ocr
    from src.enhance import enhance
    from src.orient import rotate
    it, lang, ref, rot = task
    bgr = cv2.imread(it["path"])
    out = {}
    for name, inter in INTERPS.items():
        img = enhance(rotate(warp(bgr, it["corners"], interp=inter), rot), "normalize_gray")
        out[name] = cer(ref, ocr(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), lang, 3))
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="So các cách nội suy khi nắn")
    ap.add_argument("--ocr", action="store_true", help="đo thêm CER trên ảnh tự chụp dev (cần Tesseract)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    base = DATASETS["smartdoc"]
    docs = sorted(json.loads((base / "split.json").read_text(encoding="utf-8"))["dev"])
    rows = [r for rs in run_pool(work, [str(base / "models" / f"{d}.png") for d in docs],
                                 args.workers, chunksize=1) for r in rs]
    print(f"{len(docs)} ảnh gốc, giấy nghiêng {', '.join(map(str, TILTS))} độ")
    print(f"{'nội suy':<22}" + "".join(f"{'PSNR ' + str(t):>10}" for t in TILTS)
          + "".join(f"{'nét ' + str(t):>9}" for t in TILTS) + f"{'ms':>7}")
    for name in INTERPS:
        def m(i, t=None):
            return np.mean([r[i] for r in rows if r[1] == name and (t is None or r[0] == t)])
        print(f"{name:<22}" + "".join(f"{m(2, t):>10.2f}" for t in TILTS)
              + "".join(f"{m(3, t):>9.2f}" for t in TILTS) + f"{m(4):>7.1f}")
    if args.ocr:
        from scripts.ocr_eval import ORIENT, REF
        from scripts.tess import setup
        refs = json.loads(REF.read_text(encoding="utf-8"))
        orient = json.loads(ORIENT.read_text(encoding="utf-8"))["dev"]
        tasks = [(it, refs["lang"][it["cat"]], refs["docs"][f"{it['cat']}/{it['doc']}"], orient[it["key"]])
                 for it in load_items("selfcap", "dev") if f"{it['cat']}/{it['doc']}" in refs["docs"]]
        setup(sorted({t[1] for t in tasks}))
        res = run_pool(ocr_work, tasks, args.workers, chunksize=1)
        print(f"\nCER trên {len(tasks)} ảnh tự chụp dev, góc nhãn, chuẩn hoá nền trên ảnh xám")
        for name in INTERPS:
            print(f"{name:<22}{100 * np.mean([r[name] for r in res]):>8.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
