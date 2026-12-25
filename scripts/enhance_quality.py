"""Đo chất lượng làm sạch trên ảnh tổng hợp có đáp án, không cần OCR.

    python scripts/enhance_quality.py

Ảnh gốc sạch: bản gốc của các tờ SmartDoc thuộc tập dev, thu về cạnh dài 1754 px (A4 ở
150 dpi). Từ mỗi ảnh gốc dựng ảnh chụp giả: nhân với một trường chiếu sáng trơn (sáng lệch
một phía cộng một bóng đổ mép mềm), nhân ám màu của đèn, làm mờ nhẹ rồi thêm nhiễu Gauss.
Vì biết ảnh gốc nên đo được:
    nền lệch chuẩn   độ lệch chuẩn mức xám trên vùng nền (0-255), càng nhỏ nền càng đều
    tương phản       (mức xám nền - mức xám nét) / 255
    giữ nét          tỉ lệ điểm nét của ảnh gốc còn là nét sau khi nhị phân hoá (recall)
    nét đúng         tỉ lệ điểm bị coi là nét nằm trên nét gốc hoặc sát nét gốc 1 px (precision);
                     dung sai 1 px để nét hơi đậm lên vì ảnh mờ không bị tính là sai
    F                trung bình điều hoà của hai tỉ lệ trên
    thành phần       số thành phần liên thông của nét so với ảnh gốc (1 là bằng nhau; lớn hơn
                     là nét đứt hoặc có đốm, nhỏ hơn là chữ dính hoặc mất)
    màu mực          Delta E CIE76 (L* 0-100) so với ảnh gốc, trên các điểm có màu của ảnh gốc
Ảnh ra chưa nhị phân thì lấy ngưỡng Otsu toàn cục trước khi đo ba thước đo về nét.
Hai cách chia nền được so trong cả hai điều kiện đèn: ngả vàng và trắng.
"""
import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATASETS, ROOT, run_pool, utf8_output  # noqa: E402
from src.enhance import _normalize, enhance, otsu  # noqa: E402

SIDE = 1754
# mức bóng: hệ số sáng ở chỗ tối nhất
SHADOWS = {"nhẹ": 0.75, "vừa": 0.55, "nặng": 0.38}
LIGHTS = {"trắng": (1.0, 1.0, 1.0), "vàng": (0.78, 0.93, 1.0)}      # hệ số theo B, G, R
METHODS = ["không làm sạch", "normalize", "chia chung", "normalize_gray", "clahe", "otsu", "adaptive",
           "sauvola", "clahe_otsu", "normalize_otsu", "normalize_sauvola"]


def degrade(clean, shadow, light, rng):
    """Ảnh chụp giả từ ảnh gốc sạch."""
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    slope = (np.cos(a) * (xx / w - 0.5) + np.sin(a) * (yy / h - 0.5)) * 0.25
    # bóng: nửa mặt phẳng có mép mềm, đi qua một điểm ngẫu nhiên trong trang
    b = rng.uniform(0, 2 * np.pi)
    d = np.cos(b) * (xx - w * rng.uniform(0.35, 0.65)) + np.sin(b) * (yy - h * rng.uniform(0.35, 0.65))
    soft = 1 / (1 + np.exp(-d / (0.03 * w)))
    field = np.clip((1 + slope) * (1 - (1 - shadow) * soft), 0.05, 1.0)
    img = clean.astype(np.float32) * 0.92 * field[..., None] * np.float32(light)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 4, clean.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def true_lab(bgr):
    """Lab đúng thang CIE: L* 0-100, a*, b* quanh 0."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def apply(img, method):
    if method == "không làm sạch":
        return img
    if method == "chia chung":
        return _normalize(img, common=True)
    return enhance(img, method)


def work(task):
    path, doc = task
    clean = cv2.imread(path)
    s = SIDE / max(clean.shape[:2])
    clean = cv2.resize(clean, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    ink = g < 128
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # nền: điểm sáng gần bằng màu giấy của chính tờ đó, cách nét ít nhất 3 px để tránh vành mờ
    paper = np.percentile(g, 90)
    bg = cv2.erode((np.abs(g.astype(np.float32) - paper) < 8).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    lab = true_lab(clean)
    color = np.hypot(lab[..., 1], lab[..., 2]) > 20
    n_ref = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
    out = []
    for si, (sname, shadow) in enumerate(SHADOWS.items()):
        for lname, light in LIGHTS.items():
            # cùng một trường sáng cho hai màu đèn, để chỉ khác nhau ở màu đèn
            rng = np.random.default_rng([si, zlib.crc32(doc.encode())])
            img = degrade(clean, shadow, light, rng)
            for m in METHODS:
                res = apply(img, m)
                gr = res if res.ndim == 2 else cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
                black = (gr if set(np.unique(gr[::7, ::7])) <= {0, 255} else otsu(gr)) == 0
                rec = (black & ink).sum() / max(ink.sum(), 1)
                prec = (black & near).sum() / max(black.sum(), 1)
                n = cv2.connectedComponents(black.astype(np.uint8), connectivity=8)[0] - 1
                de = float("nan")
                if res.ndim == 3 and color.sum() > 500:
                    de = float(np.linalg.norm(true_lab(res)[color] - lab[color], axis=1).mean())
                out.append(dict(doc=doc, shadow=sname, light=lname, method=m,
                                bg_std=float(gr[bg].std()),
                                contrast=float((gr[bg].mean() - gr[ink].mean()) / 255),
                                recall=float(rec), precision=float(prec),
                                f=float(2 * rec * prec / max(rec + prec, 1e-9)),
                                components=n / max(n_ref, 1), de=de))
    return out


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Đo làm sạch trên ảnh tổng hợp có đáp án")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    base = DATASETS["smartdoc"]
    docs = sorted(json.loads((base / "split.json").read_text(encoding="utf-8"))["dev"])
    tasks = [(str(base / "models" / f"{d}.png"), d) for d in docs]
    rows = [r for rs in run_pool(work, tasks, args.workers, chunksize=1) for r in rs]

    keys = ("bg_std", "contrast", "recall", "precision", "f", "components")
    print(f"{len(docs)} ảnh gốc, {len(SHADOWS)} mức bóng x {len(LIGHTS)} màu đèn; trung bình")
    print(f"{'cách':<20}{'nền lệch chuẩn':>15}{'tương phản':>12}{'giữ nét':>9}{'nét đúng':>10}{'F':>7}"
          f"{'thành phần':>12}" + "".join(f"{'F ' + s:>9}" for s in SHADOWS))
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        v = {k: np.mean([r[k] for r in rs]) for k in keys}
        v["components"] = np.median([r["components"] for r in rs])
        print(f"{m:<20}{v['bg_std']:>15.1f}{v['contrast']:>12.2f}{100 * v['recall']:>9.1f}"
              f"{100 * v['precision']:>10.1f}{100 * v['f']:>7.1f}{v['components']:>12.2f}"
              + "".join(f"{100 * np.mean([r['f'] for r in rs if r['shadow'] == s]):>9.1f}" for s in SHADOWS))
    n_color = len({r["doc"] for r in rows if np.isfinite(r["de"])})
    print(f"\nDelta E CIE76 ở điểm có màu ({n_color} ảnh gốc có màu)")
    print(f"{'cách':<20}" + "".join(f"{'đèn ' + k:>12}" for k in LIGHTS))
    for m in ("không làm sạch", "normalize", "chia chung", "clahe"):
        print(f"{m:<20}" + "".join(
            f"{np.nanmean([r['de'] for r in rows if r['method'] == m and r['light'] == k]):>12.1f}"
            for k in LIGHTS))
    out = ROOT / "outputs" / "enhance_quality.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nghi vào {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
