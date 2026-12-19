"""Chấm tứ giác dự đoán so với nhãn gán tay.

    python scripts/eval.py outputs/preds/<ten> --split dev
    python scripts/eval.py outputs/preds/<ten> --split dev --csv outputs/eval_dev.csv

In IoU, lỗi góc (phần trăm đường chéo ảnh), tỉ lệ đạt (IoU >= 0.90) và thời gian, tách theo
nhóm tài liệu và theo mức khó, kèm 10 ảnh tệ nhất.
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


def load_split(path, which):
    """Tập mã tài liệu ("<nhom>/<ma>") thuộc dev, test hoặc cả hai (all)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if which == "all":
        return set(d["dev"]) | set(d["test"])
    return set(d[which])


def _area(p):
    """Diện tích đa giác theo công thức shoelace."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_convex(subject, clip):
    """Phần giao của đa giác subject với đa giác lồi clip (thuật toán Sutherland-Hodgman).

    Không dùng cv2.intersectConvexConvex vì hàm đó trả sai khi hai đa giác có cạnh trùng
    nhau (hai tứ giác giống hệt chỉ cho IoU 1/3).
    """
    x, y = clip[:, 0], clip[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) < 0:     # đưa về ngược chiều kim đồng hồ
        clip = clip[::-1]
    out = [np.asarray(p, np.float64) for p in subject]
    for i in range(len(clip)):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % len(clip)]
        e = b - a

        def side(p):
            return e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        pts, out = out, []
        for j in range(len(pts)):
            cur, prev = pts[j], pts[j - 1]
            sc, sp = side(cur), side(prev)
            if sc >= -1e-9:
                if sp < -1e-9:
                    out.append(prev + (cur - prev) * (sp / (sp - sc)))
                out.append(cur)
            elif sp >= -1e-9:
                out.append(prev + (cur - prev) * (sp / (sp - sc)))
    return np.array(out) if len(out) >= 3 else None


def quad_iou(a, b):
    """IoU của hai tứ giác dạng (4, 2)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if cv2.isContourConvex(a.astype(np.float32)) and cv2.isContourConvex(b.astype(np.float32)):
        inter = _clip_convex(a, b)
        ia = _area(inter) if inter is not None else 0.0
        ua, ub = _area(a), _area(b)
        return float(ia / max(ua + ub - ia, 1e-9))

    # Tứ giác lõm thì công thức lồi sai, tô mặt nạ trên lưới 1000x1000 cho chắc.
    pts = np.vstack([a, b])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    s = 999.0 / max(float((hi - lo).max()), 1e-9)
    ma, mb = np.zeros((1000, 1000), np.uint8), np.zeros((1000, 1000), np.uint8)
    cv2.fillPoly(ma, [np.round((a - lo) * s).astype(np.int32)], 255)
    cv2.fillPoly(mb, [np.round((b - lo) * s).astype(np.int32)], 255)
    return float(np.count_nonzero(ma & mb) / max(np.count_nonzero(ma | mb), 1))


def corner_error(pred, gt):
    """Khoảng cách trung bình 4 góc.

    Thử đủ 8 cách ghép (4 phép xoay vòng, 2 chiều) rồi lấy nhỏ nhất, để một tứ giác
    đặt đúng chỗ nhưng đánh số bắt đầu từ góc khác không bị phạt oan. Ảnh chụp nghiêng
    gần 45 độ rất hay rơi vào trường hợp này.
    """
    best = None
    for q in (pred, pred[::-1]):
        for k in range(4):
            d = float(np.linalg.norm(np.roll(q, k, axis=0) - gt, axis=1).mean())
            best = d if best is None else min(best, d)
    return best


def read_pred(path):
    """Đọc một file dự đoán, trả về (corners hoặc None, ms, ghi chú khi không có góc)."""
    if not path.exists():
        return None, float("nan"), "thiếu file"
    d = json.loads(path.read_text(encoding="utf-8"))
    ms = float(d.get("ms", float("nan")))
    c = d.get("corners")
    if c is None:
        return None, ms, "không có góc"
    c = np.asarray(c, dtype=np.float64)
    if c.shape != (4, 2):
        return None, ms, f"{len(c)} góc"
    return c, ms, ""


def mean_nan(v):
    """Trung bình bỏ qua NaN; NaN nếu không còn giá trị nào."""
    v = np.array([x for x in v if not np.isnan(x)], dtype=float)
    return v.mean() if len(v) else float("nan")


def table(title, groups, iou_ok):
    """In một bảng kết quả, mỗi dòng là một khoá của groups."""
    print(f"\n{title}")
    print(f"{'':<16}{'n':>5}{'IoU tb':>9}{'IoU tv':>9}{'góc %đc':>10}{'đạt':>8}{'hỏng':>7}{'ms':>7}")
    for key in sorted(groups):
        rows = groups[key]
        iou = np.array([r["iou"] for r in rows])
        cer = mean_nan([r["corner"] for r in rows])
        ms = mean_nan([r["ms"] for r in rows])
        nfail = sum(1 for r in rows if r["note"])
        print(f"{str(key):<16}{len(rows):>5}{iou.mean():>9.3f}{np.median(iou):>9.3f}{cer:>10.2f}"
              f"{(iou >= iou_ok).mean():>8.1%}{nfail:>7}{ms:>7.0f}")


def main():
    ap = argparse.ArgumentParser(description="Chấm tứ giác dự đoán so với nhãn người gán")
    ap.add_argument("preds", type=Path,
                    help="thư mục json dự đoán, cùng cấu trúc với <data>/annotations")
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="thư mục bộ dữ liệu có annotations/ và split.json")
    ap.add_argument("--gt", type=Path, default=None, help="mặc định <data>/annotations")
    ap.add_argument("--split-file", type=Path, default=None, help="mặc định <data>/split.json")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--iou-ok", type=float, default=0.90)
    ap.add_argument("--csv", type=Path, default=None, help="ghi kết quả từng ảnh ra csv")
    args = ap.parse_args()
    args.gt = args.gt or args.data / "annotations"
    args.split_file = args.split_file or args.data / "split.json"

    if args.split == "test":
        print("ĐANG CHẤM TRÊN TẬP TEST. Chỉ chạy ở lần đo cuối, đừng dùng để chỉnh tham số.\n")

    docs = load_split(args.split_file, args.split)
    rows = []
    for jp in sorted(args.gt.rglob("*.json")):
        gt = json.loads(jp.read_text(encoding="utf-8"))
        rel = gt["image"]
        cat, name = rel.split("/")
        # Nhãn ghi sẵn mã tài liệu (để lọc theo split) và mức khó S1..S4 (để tách bảng).
        doc, group = gt["doc"], gt["group"]
        if f"{cat}/{doc}" not in docs:
            continue

        g = np.asarray(gt["corners"], dtype=np.float64)
        diag = float(np.hypot(gt["width"], gt["height"]))
        pred, ms, note = read_pred(args.preds / cat / (Path(name).stem + ".json"))
        if pred is None:
            rows.append(dict(image=rel, cat=cat, group=group, iou=0.0,
                             corner=float("nan"), ms=ms, note=note))
            continue
        # Lỗi góc quy về phần trăm đường chéo ảnh, để ảnh 4032px và ảnh 1280px so được với nhau.
        rows.append(dict(image=rel, cat=cat, group=group, iou=quad_iou(pred, g),
                         corner=100.0 * corner_error(pred, g) / diag, ms=ms, note=""))

    if not rows:
        print("Không có ảnh nào khớp split, kiểm tra lại --split-file.")
        return 1

    iou = np.array([r["iou"] for r in rows])
    nmiss = sum(1 for r in rows if r["note"])
    print(f"tập {args.split}: {len(rows)} ảnh, {nmiss} ảnh không có dự đoán")
    print(f"IoU trung bình {iou.mean():.3f}, trung vị {np.median(iou):.3f}")
    print(f"lỗi góc trung bình {mean_nan([r['corner'] for r in rows]):.2f}% đường chéo")
    print(f"đạt (IoU >= {args.iou_ok:.2f}): {(iou >= args.iou_ok).mean():.1%}")
    ms = [r["ms"] for r in rows]
    if not np.isnan(mean_nan(ms)):
        print(f"thời gian mỗi ảnh: trung bình {mean_nan(ms):.0f}ms, "
              f"chậm nhất {np.nanmax(ms):.0f}ms")

    by_cat, by_group = defaultdict(list), defaultdict(list)
    for r in rows:
        by_cat[r["cat"]].append(r)
        by_group[r["group"]].append(r)
    table("theo nhóm tài liệu", by_cat, args.iou_ok)
    table("theo mức khó", by_group, args.iou_ok)

    print("\n10 ảnh tệ nhất")
    for r in sorted(rows, key=lambda r: r["iou"])[:10]:
        print(f"   {r['image']:<34} IoU {r['iou']:.3f}  góc {r['corner']:.2f}%  {r['note']}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "cat", "group", "iou", "corner", "ms",
                                              "note"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nchi tiết từng ảnh: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
