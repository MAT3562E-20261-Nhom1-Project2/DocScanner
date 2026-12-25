"""Phân tích kết quả dò góc theo thuộc tính đo được của ảnh, và khoảng tin cậy theo tờ.

    python scripts/analyze_groups.py                       # dev, kết quả trong outputs/compare
    python scripts/analyze_groups.py --split test          # sau lần đo cuối trên tập test

Đọc kết quả từng ảnh do scripts/compare_detectors.py ghi (không chạy lại bộ dò). Mức S1-S4 gộp
nhiều điều kiện chụp, nên ở đây dùng thêm các thuộc tính tính được từ 4 góc nhãn:
    diện tích     phần khung hình mà tờ giấy chiếm
    độ nghiêng    góc giữa pháp tuyến tờ giấy và trục máy ảnh (mô hình lỗ kim, f = 0,75)
    góc bị cắt    có góc nằm ngoài khung hình hay không
Với ảnh có góc bị cắt, báo thêm IoU chỉ trên phần nằm trong khung hình, và lỗi góc tách riêng
góc trong khung và góc ngoài khung (góc ngoài khung được gán nhãn theo ước đoán).
Khoảng tin cậy 95% lấy mẫu lại theo tờ tài liệu (bootstrap theo cụm), vì các ảnh cùng một tờ
không độc lập với nhau.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, utf8_output  # noqa: E402
from scripts.eval import _area, _clip_convex, quad_iou  # noqa: E402
from src.warp import PRIOR_F, _zhang_vectors  # noqa: E402


def tilt(corners, shape, f=PRIOR_F):
    """Độ nghiêng (độ) của tờ giấy so với mặt phẳng ảnh."""
    n = _zhang_vectors(np.asarray(corners, float), shape)
    if n is None:
        return float("nan")
    r1, r2 = (np.array([v[0] / f, v[1] / f, v[2]]) for v in n)
    nor = np.cross(r1, r2)
    return float(np.degrees(np.arccos(min(1.0, abs(nor[2]) / np.linalg.norm(nor)))))


def visible_iou(p, g, w, h):
    """IoU sau khi cắt cả hai tứ giác theo khung ảnh."""
    frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    a, b = _clip_convex(np.asarray(p, float), frame), _clip_convex(np.asarray(g, float), frame)
    if a is None or b is None:
        return 0.0
    inter = _clip_convex(a, b)
    ia = _area(inter) if inter is not None else 0.0
    return float(ia / max(_area(a) + _area(b) - ia, 1e-9))


def match_corners(p, g):
    """Khoảng cách từng góc nhãn tới góc dự đoán tương ứng, theo cách ghép tốt nhất."""
    best = min((np.roll(q, k, axis=0) for q in (p, p[::-1]) for k in range(4)),
               key=lambda q: np.linalg.norm(q - g, axis=1).sum())
    return np.linalg.norm(best - g, axis=1)


def boot(rows, n=4000):
    """Khoảng tin cậy 95% của tỉ lệ đạt, lấy mẫu lại theo tờ."""
    docs = sorted({r["doc"] for r in rows})
    ok = np.array([sum(r["ok"] for r in rows if r["doc"] == d) for d in docs], float)
    cnt = np.array([sum(r["doc"] == d for r in rows) for d in docs], float)
    pick = np.random.default_rng(0).integers(0, len(docs), (n, len(docs)))
    if ok.sum() == cnt.sum():
        # Mọi ảnh đều đạt thì lấy mẫu lại luôn ra 100%: dùng cận Clopper-Pearson trên số tờ.
        return 100 * 0.025 ** (1 / len(docs)), 100.0, len(docs)
    rate = 100 * ok[pick].sum(1) / cnt[pick].sum(1)
    return np.percentile(rate, 2.5), np.percentile(rate, 97.5), len(docs)


def load(data, method, base, split="dev"):
    """Chấm lại các dự đoán đã lưu; ảnh chưa có dự đoán (khi chỉ dò trên một phần ảnh) được bỏ qua và báo số lượng."""
    rows, items = [], load_items(data, split)
    for it in items:
        p = base / f"{data}_{split}" / method / it["cat"] / (Path(it["key"]).stem + ".json")
        if not p.is_file():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))["corners"]
        g, w, h = np.array(it["corners"], float), it["width"], it["height"]
        iou = 0.0 if c is None else quad_iou(c, g)
        out = (g < 0).any(1) | (g[:, 0] > w - 1) | (g[:, 1] > h - 1)
        d = np.full(4, np.nan) if c is None else 100 * match_corners(np.array(c, float), g) / np.hypot(w, h)
        rows.append(dict(key=it["key"], doc=f"{it['cat']}/{it['doc']}", cat=it["cat"], group=it["group"], iou=iou,
                         ok=iou >= 0.9, area=_area(g) / (w * h), tilt=tilt(g, (h, w)), out=out, dist=d,
                         vis=0.0 if c is None else visible_iou(c, g, w, h)))
    if not rows:
        raise SystemExit(f"chưa có dự đoán {method} cho {data} {split} trong {base}; chạy scripts/compare_detectors.py trước")
    if len(rows) < len(items):
        print(f"\n{data} {split}, {method}: chỉ có dự đoán cho {len(rows)}/{len(items)} ảnh")
    return rows


def line(name, rs, extra=""):
    lo, hi, n = boot(rs)
    print(f"  {name:<26}{len(rs):>5} ảnh {n:>3} tờ   đạt {100 * np.mean([r['ok'] for r in rs]):5.1f}%"
          f"  [{lo:5.1f}; {hi:5.1f}]   IoU {np.mean([r['iou'] for r in rs]):.3f}{extra}")


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Phân tích kết quả dò góc theo thuộc tính ảnh")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--base", type=Path, default=ROOT / "outputs" / "compare")
    args = ap.parse_args()
    for data in ("selfcap", "smartdoc"):
        rows = load(data, "detect", args.base, args.split)
        print(f"\n{data} {args.split}, bộ dò của dự án; trong ngoặc là khoảng tin cậy 95% theo tờ")
        line("tất cả", rows)
        for m in ("canny-contour", "hough"):
            if (args.base / f"{data}_{args.split}" / m).is_dir():
                line(f"({m})", load(data, m, args.base, args.split))
        for c in sorted({r["cat"] for r in rows}) if data == "selfcap" else []:
            line(c, [r for r in rows if r["cat"] == c])
        for title, key, cuts in (("diện tích", "area", (0, 0.15, 0.3, 0.5, 9)),
                                 ("độ nghiêng", "tilt", (0, 10, 20, 30, 91))):
            for lo, hi in zip(cuts, cuts[1:]):
                rs = [r for r in rows if lo <= r[key] < hi]
                if rs:
                    u = "%" if key == "area" else "°"
                    k = 100 if key == "area" else 1
                    label = f"{title} >= {k * lo:.0f}{u}" if hi in (9, 91) else f"{title} {k * lo:.0f}-{k * hi:.0f}{u}"
                    line(label, rs)
        full = [r for r in rows if not r["out"].any()]
        cut = [r for r in rows if r["out"].any()]
        line("đủ 4 góc trong khung", full)
        if cut:
            line("có góc bị cắt", cut)
            v = np.array([r["vis"] for r in cut])
            print(f"    IoU chỉ trong khung hình: trung bình {v.mean():.3f}, đạt {100 * np.mean(v >= 0.9):.1f}%")
            di = np.concatenate([r["dist"][~r["out"]] for r in cut])
            do = np.concatenate([r["dist"][r["out"]] for r in cut])
            print(f"    lỗi góc trung vị (% đường chéo): góc trong khung {np.nanmedian(di):.2f} ({len(di)} góc), "
                  f"góc ngoài khung {np.nanmedian(do):.2f} ({len(do)} góc); "
                  f"ảnh đủ 4 góc {np.nanmedian(np.concatenate([r['dist'] for r in full])):.2f}")
        if data == "selfcap":
            print("  thuộc tính theo mức: " + "; ".join(
                f"{g} diện tích tv {100 * np.median([r['area'] for r in rows if r['group'] == g]):.0f}%, "
                f"nghiêng tv {np.nanmedian([r['tilt'] for r in rows if r['group'] == g]):.0f}°"
                for g in ("S1", "S2", "S3", "S4")))
            if args.split == "dev":
                print("  D31: " + ", ".join(f"{r['group']} {100 * r['area']:.0f}%/{r['tilt']:.0f}°"
                                            for r in rows if r["doc"].endswith("D31")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
