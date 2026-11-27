"""Chạy một bộ dò góc trên bộ dữ liệu, ghi mỗi ảnh một file json dự đoán.

    python scripts/run_all.py --detector src.detect:detect --out outputs/preds/<ten>

Bộ dò là hàm bất kỳ nhận ảnh BGR và trả về 4 góc, hoặc (4 góc, điểm). Chấm điểm kết quả
bằng scripts/eval.py.
"""
import argparse
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]


def load_detector(spec):
    """Nhận "goi.module:ham" hoặc "duong/dan.py:ham" rồi trả về chính hàm đó."""
    mod_part, _, fn_name = spec.partition(":")
    if not fn_name:
        raise SystemExit("--detector phải có dạng module:ham, ví dụ src.detect:detect")

    if mod_part.endswith(".py"):
        path = Path(mod_part)
        if not path.is_absolute():
            path = ROOT / path
        s = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        sys.path.insert(0, str(ROOT))
        mod = importlib.import_module(mod_part)
    return getattr(mod, fn_name)


def as_quad(ret):
    """Bộ dò có thể trả về tứ giác, hoặc (tứ giác, điểm tin cậy). Nhận cả hai."""
    if isinstance(ret, tuple):
        ret = ret[0]
    if ret is None:
        return None
    q = np.asarray(ret, dtype=np.float64).reshape(-1, 2)
    return q if q.shape == (4, 2) else None


def wanted(split_file, which):
    """Tập mã tài liệu ("<nhom>/<ma>") của split cần chạy, None nghĩa là lấy tất cả."""
    if which == "all":
        return None
    d = json.loads(Path(split_file).read_text(encoding="utf-8"))
    return set(d[which])


def main():
    ap = argparse.ArgumentParser(
        description="Chạy một bộ dò góc trên cả bộ ảnh rồi ghi json dự đoán")
    ap.add_argument("--detector", required=True, help="module:ham, ví dụ src.detect:detect")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="thư mục bộ dữ liệu có raw/, annotations/ và split.json")
    ap.add_argument("--images", type=Path, default=None, help="mặc định <data>/raw")
    ap.add_argument("--split-file", type=Path, default=None, help="mặc định <data>/split.json")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--category", default=None)
    args = ap.parse_args()
    args.images = args.images or args.data / "raw"
    args.split_file = args.split_file or args.data / "split.json"

    if args.split == "test":
        print("ĐANG CHẠY TRÊN TẬP TEST. Chỉ dùng ở lần đo cuối cùng.\n")

    detect = load_detector(args.detector)
    docs = wanted(args.split_file, args.split)
    root = args.images / args.category if args.category else args.images

    files = []
    # Tên ảnh bắt đầu bằng mã tài liệu: D11_S3.jpg là tờ D11 chụp ở mức khó S3.
    for p in sorted(root.rglob("*.jpg")):
        cat, doc = p.parent.name, p.stem.split("_")[0]
        if docs is None or f"{cat}/{doc}" in docs:
            files.append(p)

    print(f"{len(files)} ảnh, bộ dò {args.detector}")
    found, times = 0, []
    for n, p in enumerate(files, 1):
        bgr = cv2.imread(str(p))
        t0 = time.perf_counter()
        quad = as_quad(detect(bgr))
        ms = (time.perf_counter() - t0) * 1000.0
        times.append(ms)
        found += quad is not None

        h, w = bgr.shape[:2]
        dst = args.out / p.parent.name / (p.stem + ".json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps({
            "image": f"{p.parent.name}/{p.name}",
            "width": w,
            "height": h,
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in quad]
            if quad is not None else None,
            "source": args.detector,
            "ms": round(ms, 1),
        }, indent=2), encoding="utf-8")
        if n % 250 == 0 or (len(files) < 500 and n % 25 == 0):
            print(f"  {n}/{len(files)}")

    t = np.array(times)
    print(f"\ntìm được tứ giác {found}/{len(files)}")
    print(f"thời gian mỗi ảnh: trung bình {t.mean():.0f}ms, trung vị {np.median(t):.0f}ms, "
          f"chậm nhất {t.max():.0f}ms")
    print(f"ghi vào {args.out}")
    data = "" if args.data.resolve() == (ROOT / "data").resolve() else f" --data {args.data}"
    print(f"chấm điểm: python scripts/eval.py {args.out}{data} --split {args.split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
