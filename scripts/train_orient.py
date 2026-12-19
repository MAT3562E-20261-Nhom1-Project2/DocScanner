"""Huấn luyện bộ phân loại xuôi/ngược 180 độ (HOG + SVM tuyến tính) cho src/orient.py.

    python scripts/train_orient.py

Dữ liệu huấn luyện chỉ lấy từ tập dev của SmartDoc: ảnh gốc của 24 tài liệu dev và các khung
hình nắn từ góc nhãn (nhãn SmartDoc giữ đúng góc nào của tờ giấy là góc nào nên ảnh nắn luôn
đứng thẳng). Mỗi mảnh chữ đứng thẳng là mẫu dương, chính mảnh đó xoay 180 độ là mẫu âm.
Ảnh tự chụp của nhóm không dùng để huấn luyện, chỉ để đánh giá (scripts/orient_eval.py).
Ghi trọng số vào src/orient_hog.npz.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATASETS, load_items, utf8_output  # noqa: E402
from src.orient import MODEL, hog_features, text_patches  # noqa: E402
from src.warp import warp  # noqa: E402

C = 0.01


def main():
    utf8_output()
    rng = np.random.default_rng(0)
    patches, groups = [], []
    sd = DATASETS["smartdoc"]
    dev = json.loads((sd / "split.json").read_text(encoding="utf-8"))["dev"]
    for d in dev:
        img = cv2.imread(str(sd / "models" / f"{d}.png"))
        ps = text_patches(img, 150, rng)
        patches += ps
        groups += [d] * len(ps)
    for it in load_items("smartdoc", "dev", every=5):
        ps = text_patches(warp(cv2.imread(it["path"]), it["corners"]), 30, rng)
        patches += ps
        groups += [f"{it['cat']}/{it['doc']}"] * len(ps)
    X = np.vstack([hog_features(patches), hog_features([p[::-1, ::-1] for p in patches])])
    y = np.r_[np.ones(len(patches)), -np.ones(len(patches))]
    g = np.r_[groups, groups]
    print(f"{len(patches)} mảnh chữ từ {len(set(groups))} tài liệu, {X.shape[1]} đặc trưng HOG")

    # Kiểm chéo 4 phần theo tài liệu: độ chính xác ở mức từng mảnh.
    accs = []
    for tr, te in GroupKFold(4).split(X, y, g):
        clf = LinearSVC(C=C, max_iter=5000).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    print(f"kiểm chéo theo tài liệu, độ chính xác từng mảnh: {np.mean(accs):.3f} "
          f"({', '.join(f'{a:.3f}' for a in accs)})")

    clf = LinearSVC(C=C, max_iter=5000).fit(X, y)
    np.savez(MODEL, w=clf.coef_.ravel().astype(np.float32), b=np.float32(clf.intercept_[0]))
    print(f"ghi {MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
