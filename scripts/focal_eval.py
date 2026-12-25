"""Ảnh hưởng của tiêu cự tới tỉ lệ khôi phục, và ước lượng tiêu cự chung từ nhiều ảnh cùng máy.

    python scripts/focal_eval.py

1. Tổng hợp: tờ A4 với 4 góc chính xác, tiêu cự thật 0,75; đưa tiêu cự sai vào aspect_ratio
   và xem sai số tỉ lệ theo độ nghiêng của giấy.
2. Độ nhạy trên góc nhãn của hai bộ dữ liệu (ảnh A4 dev): hai bộ chụp bằng hai loại máy.
3. Tiêu cự chung: lấy ngẫu nhiên n ảnh cùng máy, gộp bằng src.warp.pooled_focal, rồi đo sai số
   tỉ lệ trên các tờ còn lại. Việc gộp chỉ dùng tính vuông góc của hai cạnh giấy, không dùng
   tỉ lệ thật. So với tiêu cự cố định. Với góc nhãn báo sai số trung bình trên các ảnh; với
   góc bộ dò báo sai số trung vị, vì vài ảnh dò hỏng cho tỉ lệ vô nghĩa dù f là bao nhiêu.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, utf8_output  # noqa: E402
from src.warp import PRIOR_F, _zhang_vectors, aspect_ratio, estimate_focal, pooled_focal  # noqa: E402

FS = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00)
A4 = math.sqrt(2)


def err(r):
    return 100 * abs(max(r, 1 / r) / A4 - 1)


def tilted_a4(tilt, spin, f=0.75, w=1280, h=960, dist=2.2):
    """4 góc tờ A4 nghiêng tilt độ quanh trục nằm ngang của tờ giấy đã xoay spin độ."""
    a, b = math.radians(tilt), math.radians(spin)
    x, y = 0.5 / A4, 0.5
    P = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]])
    Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    P = P @ Rz.T @ Rx.T + [0, 0, dist]
    return P[:, :2] / P[:, 2:] * f * w + [w / 2, h / 2], (h, w)


def err_table(rows, src, fs):
    """Sai số tỉ lệ (%) của từng ảnh theo từng f, tính một lượt cho nhanh (cùng công thức aspect_ratio)."""
    n = [_zhang_vectors(r[src], r["shape"]) for r in rows]
    a, b = np.array([x[0] for x in n]), np.array([x[1] for x in n])
    g = 1 / np.asarray(fs, float)[None, :] ** 2
    num = (a[:, 0] ** 2 + a[:, 1] ** 2)[:, None] * g + (a[:, 2] ** 2)[:, None]
    den = (b[:, 0] ** 2 + b[:, 1] ** 2)[:, None] * g + (b[:, 2] ** 2)[:, None]
    r = np.sqrt(num / den)
    return 100 * np.abs(np.maximum(r, 1 / r) / A4 - 1)


def main():
    utf8_output()
    print("1. tổng hợp, tiêu cự thật 0,75, góc chính xác: sai số tỉ lệ (%) khi đưa vào f")
    print(f"{'nghiêng':>8}" + "".join(f"{f:>8.2f}" for f in FS))
    for tilt in (0, 15, 30, 45, 60):
        q, shape = tilted_a4(tilt, 0)
        print(f"{tilt:>7}°" + "".join(f"{err(aspect_ratio(q, shape, f)):>8.2f}" for f in FS))

    sets = {"tự chụp": ("selfcap", "printed_a4"), "SmartDoc": ("smartdoc", None)}
    preds = ROOT / "outputs" / "compare"
    data = {}
    for name, (key, cat) in sets.items():
        items = load_items(key, "dev")
        rows = []
        for it in items:
            shape = (it["height"], it["width"])
            p = preds / f"{key}_dev" / "detect+subpix" / it["cat"] / (Path(it["key"]).stem + ".json")
            det = json.loads(p.read_text(encoding="utf-8"))["corners"] if p.exists() else None
            rows.append(dict(doc=f"{it['cat']}/{it['doc']}", a4=cat is None or it["cat"] == cat, shape=shape,
                             label=np.array(it["corners"], float),
                             det=None if det is None else np.array(det, float)))
        data[name] = rows

    print("\n2. sai số tỉ lệ A4 trung bình (%) theo f cố định, góc nhãn")
    print(f"{'':<10}{'n':>6}" + "".join(f"{f:>8.2f}" for f in FS) + f"{'từng ảnh':>10}")
    for name, rows in data.items():
        a = [r for r in rows if r["a4"]]
        print(f"{name:<10}{len(a):>6}" + "".join(
            f"{v:>8.2f}" for v in err_table(a, "label", FS).mean(axis=0))
            + f"{np.mean([err(aspect_ratio(r['label'], r['shape'], 'auto')) for r in a]):>10.2f}")

    print("\n3. tiêu cự chung gộp từ n ảnh cùng máy, đo trên các tờ khác (200 lần lấy mẫu)")
    print(f"{'':<10}{'góc':<7}{'n ảnh':>6}{'f tv':>7}{'f 5-95%':>13}{'sai số':>11}{'sai số 95%':>12}{'cố định 0,75':>14}")
    for name, rows in data.items():
        fs = [estimate_focal(r["label"], r["shape"]) for r in rows]
        ok = np.array([f for f in fs if f is not None])
        print(f"{name:<10}ước lượng riêng từng ảnh (góc nhãn): {len(rows) - len(ok)}/{len(rows)} ảnh không giải được, "
              f"trung vị {np.median(ok):.2f}, tứ phân vị {np.percentile(ok, 25):.2f}-{np.percentile(ok, 75):.2f}")
        for src in ("label", "det"):
            use = [r for r in rows if r[src] is not None]
            grid = np.round(np.arange(0.50, 1.301, 0.01), 2)
            a4 = [r for r in use if r["a4"]]
            table = err_table(a4, src, grid)
            docs = np.array([r["doc"] for r in a4])
            agg = np.mean if src == "label" else np.median
            base = agg(table[:, np.argmin(abs(grid - PRIOR_F))])
            for n in (5, 10, 20, 50):
                rng = np.random.default_rng(0)
                f_all, e_all = [], []
                for _ in range(200):
                    pick = rng.choice(len(use), n, replace=False)
                    f = pooled_focal([(use[i][src], use[i]["shape"]) for i in pick])
                    out = ~np.isin(docs, [use[i]["doc"] for i in pick])
                    f_all.append(f)
                    if out.any():
                        e_all.append(agg(table[out, np.argmin(abs(grid - f))]))
                print(f"{name:<10}{'nhãn' if src == 'label' else 'bộ dò':<7}{n:>6}{np.median(f_all):>7.2f}"
                      f"{np.percentile(f_all, 5):>7.2f}-{np.percentile(f_all, 95):.2f}"
                      + (f"{np.mean(e_all):>10.2f}%{np.percentile(e_all, 95):>11.2f}%" if e_all else f"{'-':>11}{'-':>12}")
                      + f"{base:>13.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
