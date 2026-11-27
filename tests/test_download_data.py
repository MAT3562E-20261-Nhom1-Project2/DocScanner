"""Kiểm tra scripts/download_data.py dựng đúng data/ từ bộ dữ liệu theo bố cục trên Hub."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_data import build  # noqa: E402

ROWS = {
    "dev": [("handwritten", "D01", "S1", None), ("printed_a4", "D31", "S2", [2100.0, 2970.0])],
    "test": [("receipts", "D12", "S4", None)],
}


def fake_snapshot(root, split=None):
    """Thư mục giống bản tải từ Hub: split.json và <tap>/metadata.jsonl + ảnh."""
    for name, rows in ROWS.items():
        lines = []
        for category, doc, level, size in rows:
            rel = f"{category}/{doc}_{level}.jpg"
            p = root / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"jpg {rel}".encode())
            lines.append(json.dumps({
                "file_name": rel, "category": category, "doc": doc, "level": level,
                "width": 960, "height": 1280,
                "corners": [[1.5, 2.0], [900.0, 3.0], [901.0, 1200.0], [2.0, 1199.5]],
                "model_size": size, "quality": "ok", "source": "manual",
            }))
        (root / name / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    split = split or {"seed": 67, "unit": "document", "note": "",
                      "dev": ["handwritten/D01", "printed_a4/D31"], "test": ["receipts/D12"]}
    (root / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")


def test_builds_raw_annotations_and_split(tmp_path):
    snap, out = tmp_path / "snap", tmp_path / "data"
    fake_snapshot(snap)
    assert build(snap, out) == {"dev": 2, "test": 1}

    assert (out / "raw/receipts/D12_S4.jpg").read_bytes() == b"jpg receipts/D12_S4.jpg"
    label = json.loads((out / "annotations/printed_a4/D31_S2.json").read_text(encoding="utf-8"))
    # cùng khoá và thứ tự với nhãn do scripts/annotate.py ghi
    assert list(label) == ["image", "width", "height", "corners", "quality", "source",
                           "doc", "group", "model_size"]
    assert label["image"] == "printed_a4/D31_S2.jpg"
    assert label["group"] == "S2" and label["doc"] == "D31"
    assert label["model_size"] == [2100.0, 2970.0]
    assert len(label["corners"]) == 4
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    assert split["test"] == ["receipts/D12"]


def test_rejects_metadata_that_disagrees_with_split(tmp_path):
    snap = tmp_path / "snap"
    fake_snapshot(snap, split={"dev": ["handwritten/D01"], "test": ["receipts/D12"]})
    with pytest.raises(ValueError):
        build(snap, tmp_path / "data")
