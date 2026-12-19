"""Quét cả một thư mục ảnh: mỗi ảnh một bản scan, gộp thành một file PDF nhiều trang.

    python scripts/scan_folder.py <thư mục ảnh> --out <thư mục ra>
    python scripts/scan_folder.py anh/ --out ket_qua/ --method auto --paper A4 --pdf tai_lieu.pdf

Duyệt đệ quy các file .jpg, .jpeg, .png (thứ tự theo tên). Với mỗi ảnh: dò góc, nắn, xoay về
chiều đọc, làm sạch, kiểm tra. Ghi:
    <out>/<đường dẫn tương đối>.png   ảnh đã quét (trừ ảnh bị từ chối)
    <out>/log.csv                     mỗi ảnh một dòng: trạng thái, lý do, góc, thời gian
    <out>/can_xem_lai.txt             các ảnh cảnh báo hoặc bị từ chối, để người dùng xem lại
    <out>/<pdf>                       các trang ok và cảnh báo, theo thứ tự tên file (--pdf)
"""
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import utf8_output  # noqa: E402
from src.enhance import METHODS  # noqa: E402
from src.papersize import SIZES_MM  # noqa: E402
from src.scan import scan  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png"}
_opts = {}


def _init(opts):
    _opts.update(opts)


def _imread_unicode(path):
    """cv2.imread không mở được đường dẫn có dấu trên Windows nên đọc bytes rồi giải mã."""
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def process(rel):
    o = _opts
    src = Path(o["src"]) / rel
    t0 = time.perf_counter()
    bgr = _imread_unicode(src)
    row = {"file": rel, "status": "reject", "reasons": "", "corners": "", "rotation": "",
           "paper": "", "p_doc": "", "sharpness": "", "output": "", "ms": ""}
    if bgr is None:
        row["reasons"] = "không đọc được ảnh"
        return row
    out = scan(bgr, o["method"], orient=o["orient"], snap=o["snap"], paper=o["paper"],
               dpi=o["dpi"], check=True)
    chk = out["check"]
    row.update(status=chk["status"], reasons="; ".join(chk["reasons"]),
               p_doc=f"{chk['p_doc']:.3f}",
               sharpness="" if chk["sharpness"] is None else f"{chk['sharpness']:.0f}")
    if out["corners"] is not None:
        row["corners"] = json.dumps(np.round(out["corners"], 1).tolist())
        row["rotation"] = out["rotation"]
        row["paper"] = out["paper"] or ""
    if out["enhanced"] is not None and chk["status"] != "reject":
        dst = Path(o["out"]) / Path(rel).with_suffix(".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", out["enhanced"])
        if ok:
            dst.write_bytes(buf.tobytes())   # imwrite không ghi được đường dẫn có dấu trên Windows
            row["output"] = str(dst.relative_to(o["out"]))
    row["ms"] = f"{1000 * (time.perf_counter() - t0):.0f}"
    return row


def write_pdf(pages, path, dpi):
    """Gộp các ảnh thành một PDF, mỗi ảnh một trang, kích thước trang theo dpi."""
    from PIL import Image
    ims = []
    for p in pages:
        img = _imread_unicode(p)
        if img is None:
            continue
        mode = "L" if img.ndim == 2 or (img[..., 0] == img[..., 1]).all() and \
            (img[..., 1] == img[..., 2]).all() else "RGB"
        if mode == "L":
            ims.append(Image.fromarray(img if img.ndim == 2 else img[..., 0], "L"))
        else:
            ims.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not ims:
        return 0
    ims[0].save(path, "PDF", resolution=float(dpi), save_all=True, append_images=ims[1:])
    return len(ims)


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Quét cả thư mục ảnh tài liệu")
    ap.add_argument("src", type=Path, help="thư mục ảnh đầu vào")
    ap.add_argument("--out", type=Path, required=True, help="thư mục ghi kết quả")
    ap.add_argument("--method", default="normalize", choices=METHODS, help="cách làm sạch")
    ap.add_argument("--no-orient", action="store_true", help="không xoay về chiều đọc")
    ap.add_argument("--snap", action="store_true", help="khớp tỉ lệ về khổ giấy chuẩn nếu đủ gần")
    ap.add_argument("--paper", choices=sorted(SIZES_MM), default=None,
                    help="ảnh ra đúng kích thước khổ giấy này (chỉ với tờ khớp được họ khổ)")
    ap.add_argument("--dpi", type=int, default=200, help="độ phân giải khi dùng --paper và trong PDF")
    ap.add_argument("--pdf", default=None, help="tên file PDF gộp các trang (trong thư mục ra)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"không có thư mục {args.src}")
    files = sorted(str(p.relative_to(args.src)) for p in args.src.rglob("*")
                   if p.suffix.lower() in EXTS and p.is_file()
                   and args.out.resolve() not in p.resolve().parents)
    if not files:
        raise SystemExit(f"không có ảnh .jpg/.png trong {args.src}")
    args.out.mkdir(parents=True, exist_ok=True)
    opts = {"src": str(args.src), "out": str(args.out), "method": args.method,
            "orient": not args.no_orient, "snap": args.snap, "paper": args.paper, "dpi": args.dpi}

    print(f"{len(files)} ảnh")
    t0 = time.perf_counter()
    if args.workers > 1:
        with Pool(args.workers, initializer=_init, initargs=(opts,)) as pool:
            rows = pool.map(process, files, chunksize=1)
    else:
        _init(opts)
        rows = []
        for i, f in enumerate(files, 1):
            rows.append(process(f))
            print(f"  {i}/{len(files)} {f}: {rows[-1]['status']}", flush=True)

    with open(args.out / "log.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    review = [r for r in rows if r["status"] != "ok"]
    (args.out / "can_xem_lai.txt").write_text(
        "".join(f"{r['status']}\t{r['file']}\t{r['reasons']}\n" for r in review), encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "warn", "reject")}
    print(f"ok {counts['ok']}, cảnh báo {counts['warn']}, từ chối {counts['reject']}, "
          f"{time.perf_counter() - t0:.1f} s")
    if args.pdf:
        pages = [args.out / r["output"] for r in rows if r["output"]]
        n = write_pdf(pages, args.out / args.pdf, args.dpi)
        print(f"ghi {args.out / args.pdf} ({n} trang)")
    print(f"nhật ký: {args.out / 'log.csv'}; cần xem lại: {len(review)} ảnh trong can_xem_lai.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
