"""Tải bộ dữ liệu công khai SmartDoc 2015 - Challenge 1 rồi dựng data/smartdoc/.

    python scripts/download_smartdoc.py
    python scripts/download_smartdoc.py --step 1        lấy đủ 24 889 khung hình

Bộ dữ liệu: 30 tờ A4 in laser thuộc 6 loại (datasheet, letter, magazine, paper, patent,
tax), mỗi tờ quay một đoạn video khoảng 10 giây bằng máy tính bảng Nexus 7 cầm tay,
Full HD 1920x1080, trên 5 nền (background01..05). Nhãn 4 góc có cho từng khung hình.
Giấy phép CC BY 4.0; khi dùng phải trích dẫn Burie et al., ICDAR 2015.
Nguồn: https://github.com/jchazalon/smartdoc15-ch1-dataset (bản v2.0.0).

Khung hình liền nhau gần như giống hệt nhau, nên chỉ lấy khung 1, 1+step, 1+2*step, ...
Lấy đều theo số thứ tự khung thì trung bình trên mẫu vẫn ước lượng đúng trung bình trên
mọi khung hình, là cách cuộc thi tính điểm.

Ghi ra (xoá và dựng lại từ đầu mỗi lần chạy):
    <out>/raw/<loai>/<tailieu>_bg<nn>_f<khung>.jpg   ảnh, chép nguyên byte từ archive
    <out>/annotations/<loai>/<cung ten>.json         nhãn cùng định dạng với data/annotations
    <out>/models/<loai>/<tailieu>.png                ảnh gốc của tài liệu đã in (02-edited)
    <out>/split.json                                 chia dev/test theo tài liệu

Hai archive (1 GB và 400 MB) được kiểm tra sha256 và giữ lại trong --download-dir,
lần chạy sau chỉ tải lại khi file thiếu hoặc sai checksum.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0/"
SHA256 = {
    "frames.tar.gz": "3acb8be143fc86c507d90d298097cba762e91a3abf7e2d35ccd5303e13a79eae",
    "models.tar.gz": "6f9068624073f76b20f88352b2bac60b9e5de5a59819fc9db37fba1ee07cce8a",
}
FRAME = re.compile(r"^background0([1-5])/([a-z]+)(\d{3})/frame_(\d{4})\.jpeg$")
MODEL = re.compile(r"^02-edited/([a-z]+)(\d{3})\.png$")

# Chia theo tài liệu, mỗi loại giữ 1 tờ làm test (chọn ngẫu nhiên với seed 67).
# Cố định ở đây để lần dựng nào cũng ra cùng một cách chia.
SEED = 67
TEST_DOCS = ["datasheet/datasheet001", "letter/letter001", "magazine/magazine004",
             "paper/paper004", "patent/patent004", "tax/tax003"]
KINDS = ("datasheet", "letter", "magazine", "paper", "patent", "tax")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, folder):
    """Tải một archive của bản phát hành v2.0.0 về folder, kiểm tra sha256."""
    dst = folder / name
    if dst.exists() and sha256(dst) == SHA256[name]:
        print(f"đã có {dst}, đúng sha256")
        return dst
    folder.mkdir(parents=True, exist_ok=True)
    print(f"tải {RELEASE}{name} về {dst}")
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(RELEASE + name) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            if total and done % (100 << 20) < (1 << 20):
                print(f"  {done >> 20}/{total >> 20} MB")
    tmp.replace(dst)
    if sha256(dst) != SHA256[name]:
        raise SystemExit(f"{dst} sai sha256, xoá file rồi chạy lại")
    return dst


def label(row, kind, name, width, height):
    """Một dòng metadata.csv của SmartDoc -> nhãn theo định dạng data/annotations/.

    SmartDoc ghi góc theo thứ tự tl, bl, br, tr của chính tờ giấy. Đổi sang tl, tr, br, bl
    như nhãn của nhóm, vẫn giữ đúng góc nào là góc nào của tờ giấy: ảnh nắn từ nhãn luôn
    đúng chiều đọc.
    """
    corners = [[round(float(row[f"{c}_x"]), 2), round(float(row[f"{c}_y"]), 2)]
               for c in ("tl", "tr", "br", "bl")]
    return {
        "image": f"{kind}/{name}",
        "width": width,
        "height": height,
        "corners": corners,
        "quality": "ok",
        "source": "smartdoc15-ch1 v2.0.0",
        "doc": row["model_name"],
        "group": row["bg_name"],
        "model_size": [float(row["model_width"]), float(row["model_height"])],
        "orientation": 0,
    }


def build_frames(archive, out, step):
    """Lấy mẫu khung hình và ghi nhãn. Trả về số ảnh."""
    raw, ann = out / "raw", out / "annotations"
    kept, meta = {}, None
    # Đọc tuần tự một lượt, không giải nén cả archive ra đĩa. Tên trong archive chỉ dùng
    # sau khi khớp regex; đường dẫn ghi ra do script tự dựng.
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            if m.name == "metadata.csv.gz":
                meta = list(csv.DictReader(io.TextIOWrapper(
                    gzip.GzipFile(fileobj=tar.extractfile(m)), encoding="utf-8")))
                continue
            g = FRAME.match(m.name)
            if not g or not m.isfile() or (int(g.group(4)) - 1) % step:
                continue
            bg, kind, num, frame = g.groups()
            name = f"{kind}{num}_bg0{bg}_f{frame}.jpg"
            data = tar.extractfile(m).read()
            with Image.open(io.BytesIO(data)) as im:   # chỉ đọc phần đầu file để lấy kích thước
                width, height = im.size
            dst = raw / kind / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            kept[m.name] = (kind, name, width, height)
            if len(kept) % 500 == 0:
                print(f"  {len(kept)} ảnh")
    if meta is None:
        raise SystemExit("archive không có metadata.csv.gz")

    n = 0
    for r in meta:
        if r["image_path"] not in kept:
            continue
        kind, name, width, height = kept[r["image_path"]]
        dst = ann / kind / (Path(name).stem + ".json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(label(r, kind, name, width, height), indent=2),
                       encoding="utf-8", newline="\n")
        n += 1
    if n != len(kept):
        raise SystemExit(f"{len(kept)} ảnh nhưng chỉ có {n} nhãn")
    return n


def build_models(archive, out):
    """Chép ảnh gốc của 30 tài liệu (bản đã chỉnh về khổ A4 trước khi in)."""
    n = 0
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            g = MODEL.match(m.name)
            if not g or not m.isfile():
                continue
            kind, num = g.groups()
            dst = out / "models" / kind / f"{kind}{num}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(tar.extractfile(m).read())
            n += 1
    return n


def write_split(out):
    docs = sorted({f"{p.parent.name}/{p.stem.split('_')[0]}"
                   for p in (out / "raw").rglob("*.jpg")})
    test = [d for d in docs if d in TEST_DOCS]
    if sorted(test) != sorted(TEST_DOCS):
        raise SystemExit("thiếu tài liệu của tập test trong archive")
    split = {"seed": SEED, "unit": "document",
             "note": "SmartDoc 2015 Challenge 1: chia theo tài liệu, mỗi loại 1 tờ làm test.",
             "dev": [d for d in docs if d not in TEST_DOCS], "test": test}
    (out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8", newline="\n")
    return split


OWN_FILE = re.compile(r"[a-z]+\d{3}(_bg\d{2}_f\d{4})?\.(jpg|json|png)")


def foreign_files(out):
    """Các file trong raw/, annotations/, models/ không phải do kịch bản này tạo ra."""
    return [p for sub in ("raw", "annotations", "models") for p in (out / sub).rglob("*")
            if p.is_file() and not OWN_FILE.fullmatch(p.name)]


def main():
    ap = argparse.ArgumentParser(description="Tải SmartDoc 2015 Challenge 1 về data/smartdoc")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "smartdoc")
    ap.add_argument("--download-dir", type=Path, default=ROOT / "outputs" / "smartdoc_download")
    ap.add_argument("--step", type=int, default=10, help="lấy khung 1, 1+step, 1+2*step, ...")
    ap.add_argument("--force", action="store_true",
                    help="dựng lại cả khi thư mục đích có file lạ (các file đó sẽ bị xoá)")
    args = ap.parse_args()

    foreign = foreign_files(args.out)
    if foreign and not args.force:
        raise SystemExit(f"{args.out} có {len(foreign)} file không do kịch bản này tạo, ví dụ {foreign[0]}.\n"
                         "Dựng lại sẽ xoá raw/, annotations/ và models/ trong thư mục đó. Chuyển các file "
                         "này đi nơi khác, chọn --out khác, hoặc thêm --force.")

    frames = fetch("frames.tar.gz", args.download_dir)
    models = fetch("models.tar.gz", args.download_dir)
    print(f"dựng lại raw/, annotations/, models/ trong {args.out} (bản cũ bị thay)")
    for sub in ("raw", "annotations", "models"):
        shutil.rmtree(args.out / sub, ignore_errors=True)
    n = build_frames(frames, args.out, args.step)
    m = build_models(models, args.out)
    split = write_split(args.out)
    print(f"\nđã ghi vào {args.out}: {n} ảnh (1 trong mỗi {args.step} khung hình), "
          f"{m} ảnh gốc tài liệu, dev {len(split['dev'])} tờ, test {len(split['test'])} tờ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
