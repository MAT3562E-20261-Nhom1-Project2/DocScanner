"""Đánh giá bước nhận họ khổ giấy (src/papersize.py) theo ngưỡng sai lệch.

    python scripts/papersize_eval.py
    python scripts/papersize_eval.py --split test --preds-selfcap <thư mục> --preds-smartdoc <thư mục>

Tỉ lệ cạnh đo bằng Zhang & He từ góc nhãn và từ góc bộ dò (dự đoán đã ghi bởi
scripts/compare_detectors.py). Với tờ A4 (nhóm printed_a4 và mọi tờ SmartDoc) tỉ lệ thật là
căn 2: báo tỉ lệ khớp đúng họ A, sai số tỉ lệ trước và sau khi khớp. Với các nhóm khác
(không có kích thước thật) báo tỉ lệ bị khớp về một họ khổ giấy; với hoá đơn đó là khớp nhầm.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import ROOT, load_items, utf8_output  # noqa: E402
from src.papersize import snap_ratio  # noqa: E402
from src.warp import aspect_ratio  # noqa: E402

TOLS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06)


def ratios(data, split, preds):
    out = []
    for it in load_items(data, split):
        shape = (it["height"], it["width"])
        r_lab = aspect_ratio(it["corners"], shape)
        r_det = None
        p = preds / it["cat"] / (Path(it["key"]).stem + ".json")
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))["corners"]
            if c is not None:
                r_det = aspect_ratio(c, shape)
        a4 = it.get("model_size") is not None and abs(max(it["model_size"]) / min(it["model_size"])
                                                       - math.sqrt(2)) < 1e-3
        out.append((it["cat"], a4, r_lab, r_det))
    return out


def table(rows, title):
    print(f"\n{title}")
    print(f"{'ngưỡng':>7}{'A4 khớp đúng':>14}{'sai số trước':>14}{'sai số sau':>12}"
          f"{'hoá đơn bị khớp':>17}{'nhóm khác bị khớp':>19}")
    for tol in TOLS:
        a4 = [r for c, a, r in rows if a and r is not None]
        err0 = [abs(max(r, 1 / r) / math.sqrt(2) - 1) for r in a4]
        snapped = [snap_ratio(r, tol) for r in a4]
        ok = [n == "A" for n, _ in snapped]
        err1 = [abs(max(s, 1 / s) / math.sqrt(2) - 1) for _, s in snapped]
        rec = [snap_ratio(r, tol)[0] is not None for c, a, r in rows if c == "receipts" and r]
        oth = [snap_ratio(r, tol)[0] is not None for c, a, r in rows
               if not a and c != "receipts" and r]
        print(f"{tol:>7.2f}{np.mean(ok):>14.1%}{100 * np.mean(err0):>13.2f}%{100 * np.mean(err1):>11.2f}%"
              f"{(np.mean(rec) if rec else float('nan')):>17.1%}{(np.mean(oth) if oth else float('nan')):>19.1%}")


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Đánh giá nhận họ khổ giấy")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--preds-selfcap", type=Path, default=None)
    ap.add_argument("--preds-smartdoc", type=Path, default=None)
    args = ap.parse_args()
    cmp = ROOT / "outputs" / "compare"
    ps = args.preds_selfcap or cmp / f"selfcap_{args.split}" / "detect"
    pm = args.preds_smartdoc or cmp / f"smartdoc_{args.split}" / "detect"
    for name, preds in (("selfcap", ps), ("smartdoc", pm)):
        rows = ratios(name, args.split, preds)
        table([(c, a, rl) for c, a, rl, _ in rows], f"{name} {args.split}, góc nhãn")
        table([(c, a, rd) for c, a, _, rd in rows], f"{name} {args.split}, góc bộ dò")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
