"""Tải bộ dữ liệu từ Hugging Face Hub rồi dựng thư mục data/ cho các kịch bản thực nghiệm.

    python scripts/download_data.py
    python scripts/download_data.py --out D:/docscanner-data

Kết quả:
    data/raw/<nhom>/D<id>_S<muc>.jpg            ảnh
    data/annotations/<nhom>/D<id>_S<muc>.json   nhãn 4 góc
    data/split.json                             cách chia dev/test

Bộ dữ liệu trên Hub (ảnh, metadata.jsonl và split.json của từng tập):
https://huggingface.co/datasets/Prj2-DocScanner/DocScanner
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "Prj2-DocScanner/DocScanner"
REVISION = "v1.0"
SPLITS = ("dev", "test")


def annotation(row):
    """Một dòng metadata.jsonl -> nhãn theo định dạng data/annotations/ mà các kịch bản đọc."""
    return {
        "image": row["file_name"],
        "width": row["width"],
        "height": row["height"],
        "corners": row["corners"],
        "quality": row["quality"],
        "source": row["source"],
        "doc": row["doc"],
        "group": row["level"],
        "model_size": row["model_size"],
    }


def build(snapshot, out):
    """Dựng out/raw, out/annotations và out/split.json từ thư mục đã tải về từ Hub.

    Trả về số ảnh của từng tập.
    """
    snapshot, out = Path(snapshot), Path(out)
    split = json.loads((snapshot / "split.json").read_text(encoding="utf-8"))
    counts = {}
    for name in SPLITS:
        lines = (snapshot / name / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        docs = {f"{r['category']}/{r['doc']}" for r in rows}
        if docs != set(split[name]):
            raise ValueError(f"tập {name}: danh sách tờ trong metadata.jsonl khác split.json")
        for r in rows:
            image = out / "raw" / r["file_name"]
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(snapshot / name / r["file_name"], image)
            label = (out / "annotations" / r["file_name"]).with_suffix(".json")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(json.dumps(annotation(r), indent=2), encoding="utf-8", newline="\n")
        counts[name] = len(rows)
    shutil.copyfile(snapshot / "split.json", out / "split.json")
    return counts


def main():
    ap = argparse.ArgumentParser(description="Tải bộ dữ liệu DocScanner từ Hugging Face Hub")
    ap.add_argument("--out", type=Path, default=ROOT / "data",
                    help="thư mục ghi raw/, annotations/ và split.json (mặc định data/)")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--revision", default=REVISION, help="phiên bản bộ dữ liệu (tag trên Hub)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    print(f"tải {args.repo_id}@{args.revision} ...")
    snapshot = snapshot_download(args.repo_id, repo_type="dataset", revision=args.revision,
                                 allow_patterns=["split.json", "dev/**", "test/**"])
    counts = build(snapshot, args.out)
    print(f"đã ghi vào {args.out}: " + ", ".join(f"{k} {v} ảnh" for k, v in counts.items())
          + f", tổng {sum(counts.values())} ảnh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
