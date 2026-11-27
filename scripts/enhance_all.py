"""So sánh hai cách làm sạch trên tập dev.

    python scripts/enhance_all.py             # 16 ảnh mẫu, 4 nhóm x 4 mức khó
    python scripts/enhance_all.py --all-dev   # đủ tập dev

Ảnh nắn từ góc nhãn tay để đánh giá riêng phần enhance, không lẫn lỗi bộ dò. Mỗi ảnh được
làm sạch bằng cả normalize và adaptive, kết quả ghi vào <out>/<cách>/<nhom>/<ten anh>.png.
Thêm --csv <file> để ghi thời gian từng ảnh.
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

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.enhance import enhance  # noqa: E402
from src.warp import warp  # noqa: E402

METHODS = ("normalize", "adaptive")


def dev_items(split_file, corners_dir):
    """Lập đường dẫn từ danh sách dev trước khi mở bất kỳ ảnh/nhãn nào.

    Chỉ liệt kê tên file nhãn của tài liệu dev. Mức khó lấy luôn từ tên:
    D11_S3 là mức S3.
    """
    docs = json.loads(Path(split_file).read_text(encoding="utf-8"))["dev"]
    items = []
    for doc in sorted(docs):
        category, doc_id = doc.split("/")
        for p in sorted((Path(corners_dir) / category).glob(f"{doc_id}_*.json")):
            items.append(dict(image=f"{category}/{p.stem}.jpg", category=category,
                              doc=doc_id, group=p.stem.split("_")[1]))
    return items


def comparison_items(items):
    """Chọn ảnh mẫu để so sánh: mỗi nhóm đủ các mức khó, mỗi mức lấy một tài liệu khác nhau
    nếu có đủ tài liệu. Tài liệu có nhiều ảnh ở cùng một mức thì lấy ảnh ở giữa."""
    selected = []
    for category in sorted({it["category"] for it in items}):
        groups = sorted({it["group"] for it in items if it["category"] == category})
        for idx, group in enumerate(groups):
            candidates = [it for it in items if it["category"] == category
                          and it["group"] == group]
            docs = sorted({it["doc"] for it in candidates})
            frames = [it for it in candidates if it["doc"] == docs[idx % len(docs)]]
            selected.append(frames[len(frames) // 2])
    return selected


def read_image(path):
    """Đọc ảnh màu. Dùng imdecode để đọc được cả đường dẫn có dấu trên Windows."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return image


def write_image(path, image):
    """Ghi ảnh theo đuôi file. Dùng imencode để ghi được cả đường dẫn có dấu trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Không mã hoá được ảnh: {path}")
    encoded.tofile(path)


def main():
    ap = argparse.ArgumentParser(description="So sánh hai cách làm sạch ảnh trên tập dev")
    ap.add_argument("--all-dev", action="store_true", help="xử lý đủ tập dev thay vì 16 ảnh mẫu")
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="thư mục bộ dữ liệu có raw/, annotations/ và split.json")
    ap.add_argument("--split-file", type=Path, default=None, help="mặc định <data>/split.json")
    ap.add_argument("--images", type=Path, default=None, help="mặc định <data>/raw")
    ap.add_argument("--corners", type=Path, default=None, help="mặc định <data>/annotations")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "enhanced")
    ap.add_argument("--csv", type=Path, default=None, help="ghi thời gian từng ảnh ra csv")
    args = ap.parse_args()
    args.split_file = args.split_file or args.data / "split.json"
    args.images = args.images or args.data / "raw"
    args.corners = args.corners or args.data / "annotations"
    all_items = dev_items(args.split_file, args.corners)
    items = all_items if args.all_dev else comparison_items(all_items)
    rows = []
    print(f"Xử lý {len(items)} ảnh dev, ghi vào {args.out}", flush=True)
    for n, it in enumerate(items, 1):
        rel = Path(it["image"])
        annotation = json.loads((args.corners / rel.with_suffix(".json")).read_text(
            encoding="utf-8"))
        if annotation["corners"] is None:
            raise ValueError(f"Không có góc nhãn tay: {rel}")
        flat = warp(read_image(args.images / rel), annotation["corners"])
        for method in METHODS:
            t0 = time.perf_counter()
            clean = enhance(flat, method=method)
            ms = (time.perf_counter() - t0) * 1000
            write_image(args.out / method / rel.with_suffix(".png"), clean)
            rows.append(dict(image=it["image"], category=it["category"], group=it["group"],
                             method=method, width=flat.shape[1], height=flat.shape[0],
                             ms=round(ms, 2)))
        if n % 20 == 0 or n == len(items):
            print(f"  {n}/{len(items)}", flush=True)

    # In tách theo nhóm và mức khó, không gộp mất các trường hợp khó.
    print("\nThời gian trung vị (ms) theo nhóm / mức khó / cách làm sạch:")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["category"], row["group"], row["method"])].append(row["ms"])
    for (category, group, method), times in sorted(groups.items()):
        print(f"  {category:16} {group:5} {method:10} {np.median(times):7.2f}")
    for method in METHODS:
        times = [row["ms"] for row in rows if row["method"] == method]
        print(f"  {'tất cả':16} {'':5} {method:10} {np.median(times):7.2f}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Thời gian từng ảnh: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
