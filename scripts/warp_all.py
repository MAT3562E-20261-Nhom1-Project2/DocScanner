"""Nắn phẳng cả tập ảnh từ 4 góc và đo độ méo tỉ lệ.

    python scripts/warp_all.py                                  nắn tập dev từ nhãn tay
    python scripts/warp_all.py --corners outputs/preds/<ten>    nắn từ góc bộ dò tìm được
    python scripts/warp_all.py --method naive --out outputs/scans_naive

Ảnh đã nắn ghi vào <out>/<nhom>/<ten anh>.jpg. Thêm --csv <file> để ghi tỉ lệ từng ảnh theo
hai cách tính.

Đo độ méo bằng hai cách, không cần thêm nhãn:
    - Nhóm printed_a4 ghi kích thước thật trong nhãn (A4, model_size), nên đo sai số tỉ lệ trực tiếp.
    - Mọi ảnh của cùng một tờ giấy phải ra cùng một tỉ lệ, đo hệ số biến thiên (CV) trong mỗi tài liệu.
"""
import argparse
import csv
import json
import sys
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
from src.warp import output_size, warp  # noqa: E402


def long_ratio(w, h):
    """Cạnh dài / cạnh ngắn, để giấy nằm ngang hay dọc so được với nhau."""
    return max(w, h) / max(min(w, h), 1)


def load_items(corners_dir, split_file, which, gt_dir):
    """Đọc các file góc thuộc split, kèm mã tài liệu, mức khó và tỉ lệ thật lấy từ nhãn."""
    docs = None
    if which != "all":
        docs = set(json.loads(Path(split_file).read_text(encoding="utf-8"))[which])
    items = []
    for jp in sorted(Path(corners_dir).rglob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        cat, name = d["image"].split("/")
        # File dự đoán không mang thông tin tài liệu, lấy từ nhãn cùng tên.
        gp = Path(gt_dir) / cat / (Path(name).stem + ".json")
        gt = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else d
        doc, group = gt["doc"], gt["group"]
        if docs is not None and f"{cat}/{doc}" not in docs:
            continue
        # Tỉ lệ thật của tờ giấy, từ kích thước tờ giấy ghi trong nhãn.
        size = gt.get("model_size")
        true = long_ratio(*size) if size else None
        items.append(dict(rel=d["image"], cat=cat, doc=doc, group=group, true=true,
                          corners=d["corners"]))
    return items


def report(rows, key):
    """In sai số so với tỉ lệ giấy thật theo mức khó, và CV của tỉ lệ trong từng tài liệu."""
    a4 = defaultdict(list)
    per_doc = defaultdict(list)
    for r in rows:
        per_doc[(r["cat"], r["doc"])].append(r[key])
        if r["true"]:
            a4[r["group"]].append(100 * abs(r[key] - r["true"]) / r["true"])
    all_a4 = [v for vs in a4.values() for v in vs]
    cv_doc = defaultdict(list)
    for (cat, _), v in per_doc.items():
        if len(v) > 1:
            cv_doc[cat].append(100 * np.std(v) / np.mean(v))
    line = f"  {key:<6} sai tỉ lệ trung bình {np.mean(all_a4):5.2f}%  trung vị {np.median(all_a4):5.2f}%  |"
    line += "".join(f" {k} {np.mean(v):4.1f}%" for k, v in sorted(a4.items()))
    print(line)
    print(f"  {'':<6} CV trong tài liệu: " + "  ".join(
        f"{c} {np.mean(v):.2f}%" for c, v in sorted(cv_doc.items()))
        + f"  | chung {np.mean([x for v in cv_doc.values() for x in v]):.2f}%")


def main():
    ap = argparse.ArgumentParser(description="Nắn phẳng cả tập ảnh từ 4 góc")
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="thư mục bộ dữ liệu có raw/, annotations/ và split.json")
    ap.add_argument("--corners", type=Path, default=None,
                    help="thư mục json góc, nhãn tay hoặc dự đoán của bộ dò; "
                         "mặc định <data>/annotations")
    ap.add_argument("--images", type=Path, default=None, help="mặc định <data>/raw")
    ap.add_argument("--out", type=Path, default=None,
                    help="mặc định outputs/scans (zhang) hoặc outputs/scans_naive")
    ap.add_argument("--split-file", type=Path, default=None, help="mặc định <data>/split.json")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--method", default="zhang", choices=["zhang", "naive"])
    ap.add_argument("--csv", type=Path, default=None, help="ghi tỉ lệ từng ảnh ra csv")
    args = ap.parse_args()
    gt_dir = args.data / "annotations"
    args.corners = args.corners or gt_dir
    args.images = args.images or args.data / "raw"
    args.split_file = args.split_file or args.data / "split.json"

    if args.split == "test":
        print("ĐANG CHẠY TRÊN TẬP TEST. Chỉ dùng ở lần đo cuối cùng.\n")
    out = args.out or ROOT / "outputs" / ("scans" if args.method == "zhang" else "scans_naive")

    items = load_items(args.corners, args.split_file, args.split, gt_dir)
    print(f"{len(items)} ảnh, cách tính {args.method}, ghi vào {out}")

    rows, skipped = [], []
    for n, it in enumerate(items, 1):
        if it["corners"] is None:
            skipped.append(it["rel"])
            continue
        bgr = cv2.imread(str(args.images / it["rel"]))
        if bgr is None:
            skipped.append(it["rel"])
            continue
        q = np.asarray(it["corners"], dtype=np.float64)
        flat = warp(bgr, q, method=args.method)

        dst = out / it["cat"] / (Path(it["rel"]).stem + ".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), flat, [cv2.IMWRITE_JPEG_QUALITY, 95])

        wz, hz = output_size(q, bgr.shape, "zhang")
        wn, hn = output_size(q, bgr.shape, "naive")
        rows.append(dict(it, zhang=long_ratio(wz, hz), naive=long_ratio(wn, hn),
                         w=flat.shape[1], h=flat.shape[0]))
        if n % (250 if len(items) > 500 else 25) == 0:
            print(f"  {n}/{len(items)}")

    if skipped:
        print(f"bỏ qua {len(skipped)} ảnh không có góc hoặc không đọc được: {', '.join(skipped)}")
    if not rows:
        return 1

    print(f"\nđã nắn {len(rows)} ảnh")
    print("tỉ lệ cạnh dài/cạnh ngắn (A4 thật = 1.414), càng nhỏ càng tốt:")
    report(rows, "naive")
    report(rows, "zhang")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "cat", "group", "naive", "zhang", "w", "h"])
            w.writeheader()
            for r in rows:
                w.writerow(dict(image=r["rel"], cat=r["cat"], group=r["group"],
                                naive=round(r["naive"], 4), zhang=round(r["zhang"], 4),
                                w=r["w"], h=r["h"]))
        print(f"\ntỉ lệ từng ảnh: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
