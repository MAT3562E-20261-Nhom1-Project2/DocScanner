"""Hàm dùng chung cho các kịch bản thực nghiệm: đọc bộ dữ liệu, thước đo, chạy song song."""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval import corner_error, quad_iou  # noqa: E402

DATASETS = {"selfcap": ROOT / "data", "smartdoc": ROOT / "data" / "smartdoc"}


def utf8_output():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def data_dir(name_or_path):
    """'selfcap', 'smartdoc' hoặc một đường dẫn tới thư mục bộ dữ liệu."""
    return DATASETS.get(str(name_or_path), Path(name_or_path))


def load_items(data, split="dev", every=1):
    """Danh sách nhãn của các ảnh thuộc split, mỗi phần tử thêm khoá path (ảnh) và key.

    every > 1: lấy 1 trong mỗi every ảnh (theo thứ tự tên) để chạy nhanh hơn.
    """
    data = data_dir(data)
    sp = json.loads((data / "split.json").read_text(encoding="utf-8"))
    docs = set(sp["dev"]) | set(sp["test"]) if split == "all" else set(sp[split])
    if split in ("test", "all"):
        print("ĐANG DÙNG TẬP TEST. Chỉ dùng ở lần đo cuối cùng.")
    items = []
    for jp in sorted((data / "annotations").rglob("*.json")):
        lab = json.loads(jp.read_text(encoding="utf-8"))
        cat = lab["image"].split("/")[0]
        if f"{cat}/{lab['doc']}" not in docs:
            continue
        lab["path"] = str(data / "raw" / lab["image"])
        lab["key"] = lab["image"]
        lab["cat"] = cat
        items.append(lab)
    return items[::every]


def is_smartdoc(lab):
    return str(lab.get("source", "")).startswith("smartdoc")


def smartdoc_ji(pred, lab):
    """Jaccard index theo cách chấm của SmartDoc 2015.

    Nắn cả tứ giác dự đoán và nhãn về khung tờ giấy (kích thước thật model_size) bằng phép
    đồng nhất tính từ nhãn, rồi lấy diện tích giao trên hợp trong khung đó. Nhờ vậy lỗi ở
    tờ giấy chụp xa (nhỏ trong ảnh) bị phạt như lỗi ở tờ giấy chụp gần.
    """
    w, h = lab["model_size"]
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    H = cv2.getPerspectiveTransform(np.asarray(lab["corners"], np.float32), rect.astype(np.float32))
    p = cv2.perspectiveTransform(np.asarray(pred, np.float64).reshape(1, 4, 2), H).reshape(4, 2)
    if not np.all(np.isfinite(p)):
        return 0.0
    return quad_iou(p, rect)


def score_quad(pred, lab):
    """IoU, lỗi góc (% đường chéo) và JI kiểu SmartDoc (NaN nếu không phải SmartDoc)."""
    if pred is None:
        return 0.0, float("nan"), 0.0 if is_smartdoc(lab) else float("nan")
    gt = np.asarray(lab["corners"], np.float64)
    pred = np.asarray(pred, np.float64)
    diag = float(np.hypot(lab["width"], lab["height"]))
    ji = smartdoc_ji(pred, lab) if is_smartdoc(lab) else float("nan")
    return quad_iou(pred, gt), 100.0 * corner_error(pred, gt) / diag, ji


def run_pool(fn, tasks, workers=None, every=250, chunksize=2):
    """Chạy fn trên từng phần tử của tasks bằng nhiều tiến trình, giữ thứ tự kết quả."""
    cpus = os.cpu_count() or 2
    workers = workers or (cpus if cpus <= 4 else cpus // 2)
    out = []
    if workers == 1:
        for i, t in enumerate(tasks, 1):
            out.append(fn(t))
            if i % every == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
        return out
    with get_context("spawn").Pool(workers) as pool:       # spawn: OpenCV đa luồng không an toàn với fork
        for i, r in enumerate(pool.imap(fn, tasks, chunksize=chunksize), 1):
            out.append(r)
            if i % every == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
    return out


def pct(x):
    return f"{100 * x:.1f}"
