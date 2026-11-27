"""Chia bộ dữ liệu thành dev/test theo tài liệu, ghi ra data/split.json.

    python scripts/make_split.py            # từ chối ghi đè split.json đã có
    python scripts/make_split.py --force

Mỗi nhóm tài liệu đưa --test-per-category tờ vào test, chọn ngẫu nhiên theo --seed.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(
        description="Chia dev/test theo tài liệu rồi ghi ra data/split.json")
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="thư mục bộ dữ liệu có raw/, annotations/ và split.json")
    ap.add_argument("--images", type=Path, default=None, help="mặc định <data>/raw")
    ap.add_argument("--out", type=Path, default=None, help="mặc định <data>/split.json")
    ap.add_argument("--test-per-category", type=int, default=3)
    ap.add_argument("--seed", type=int, default=67)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.images = args.images or args.data / "raw"
    args.out = args.out or args.data / "split.json"

    if args.out.exists() and not args.force:
        print(f"{args.out} đã có. Chia lại thì các số đo trên split cũ không còn so được với số mới,")
        print("nếu vẫn muốn chia lại thì thêm --force.")
        return 1

    # Gom theo tài liệu chứ không theo ảnh: mọi tấm chụp cùng một tờ giấy phải nằm cùng
    # một phía, nếu không thì tham số đã được chỉnh trên chính tờ giấy đó ở tập dev.
    # Tên ảnh bắt đầu bằng mã tài liệu: D11_S3.jpg là tờ D11.
    docs, n_img = defaultdict(set), defaultdict(int)
    for p in sorted(args.images.rglob("*.jpg")):
        doc = p.stem.split("_")[0]
        docs[p.parent.name].add(doc)
        n_img[f"{p.parent.name}/{doc}"] += 1

    rng = random.Random(args.seed)
    dev, test = [], []
    for cat in sorted(docs):
        ids = sorted(docs[cat])
        picked = set(rng.sample(ids, args.test_per_category))
        test += [f"{cat}/{d}" for d in ids if d in picked]
        dev += [f"{cat}/{d}" for d in ids if d not in picked]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "seed": args.seed,
        "unit": "document",
        "note": f"Chia theo tài liệu, seed {args.seed}. Tập test chỉ mở ở lần đo cuối.",
        "dev": dev,
        "test": test,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    n = {c: len(v) for c, v in docs.items()}
    print(f"{sum(n.values())} tài liệu, {sum(n_img.values())} ảnh")
    print(f"{'nhóm':<16}{'dev':>6}{'test':>6}   tài liệu test")
    for cat in sorted(docs):
        t = [d.split("/")[1] for d in test if d.startswith(cat + "/")]
        print(f"{cat:<16}{n[cat] - len(t):>6}{len(t):>6}   {' '.join(t)}")
    print(f"\ndev {len(dev)} tài liệu = {sum(n_img[d] for d in dev)} ảnh, "
          f"test {len(test)} tài liệu = {sum(n_img[d] for d in test)} ảnh")
    print(f"ghi vào {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
