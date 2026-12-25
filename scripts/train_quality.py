"""Huấn luyện và đánh giá bước kiểm tra ảnh ra (src/quality.py).

    python scripts/train_quality.py                   # huấn luyện trên dev, ghi src/quality_model.json
    python scripts/train_quality.py --split test      # chỉ đánh giá mô hình đã lưu trên test
    python scripts/train_quality.py --no-save         # chỉ kiểm chéo trên dev, không ghi mô hình
    python scripts/train_quality.py --negatives <thư mục>   # tỉ lệ từ chối trên ảnh không có giấy

Mẫu dương: ảnh có tờ giấy (ảnh tự chụp và một phần khung hình SmartDoc).
Mẫu âm: ảnh không có tờ giấy, cắt từ phần nền nằm ngoài tờ giấy của chính các ảnh đó
(dải lớn nhất bên trái, phải, trên hoặc dưới tờ giấy, cách mép giấy 3%, mỗi chiều ít nhất
300 px). Không cắt nền SmartDoc background05 vì nền đó có tạp chí và giấy khác.
Có thể thêm ảnh âm từ một thư mục (--extra-negatives), mỗi ảnh là một nhóm khi kiểm chéo.
Mỗi ảnh được chạy qua bộ dò rồi lấy doc_features; phân loại bằng hồi quy logistic. Trên dev
báo kết quả kiểm chéo 4 phần chia theo tài liệu, rồi huấn luyện lại trên toàn bộ dev.

Ngưỡng độ nét (blur_below) chọn trên ảnh tự chụp dev nắn từ góc nhãn, làm mờ Gauss có
kiểm soát: ảnh gốc phải qua, ảnh mờ từ sigma 2 px trở lên phải bị cảnh báo.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import load_items, run_pool, utf8_output  # noqa: E402
from src.detect import detect_with_score  # noqa: E402
from src.quality import FEATURES, MODEL, check, doc_features, high_freq_ratio, p_document, sharpness  # noqa: E402
from src.warp import warp  # noqa: E402

BLUR_SIGMAS = (0, 1, 2, 3, 4)
ROC = Path(__file__).resolve().parents[1] / "outputs" / "quality_roc_dev.csv"


def background_crop(img, corners, min_side=300, margin=0.03):
    """Dải nền lớn nhất nằm ngoài hình chữ nhật bao tờ giấy, hoặc None."""
    h, w = img.shape[:2]
    q = np.asarray(corners, np.float64)
    m = margin * max(h, w)
    x0, y0 = np.floor(q.min(0) - m).astype(int)
    x1, y1 = np.ceil(q.max(0) + m).astype(int)
    cands = [(0, 0, x0, h), (x1, 0, w, h), (0, 0, w, y0), (0, y1, w, h)]
    best = None
    for xa, ya, xb, yb in cands:
        xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, w), min(yb, h)
        cw, ch = xb - xa, yb - ya
        if cw < min_side or ch < min_side or not 0.4 <= cw / ch <= 2.5:
            continue
        if best is None or cw * ch > best[2] * best[3]:
            best = (xa, ya, cw, ch)
    if best is None:
        return None
    xa, ya, cw, ch = best
    return img[ya:ya + ch, xa:xa + cw].copy()


def work(task):
    path, corners, negative = task
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if negative and corners is not None:
        img = background_crop(img, corners)
        if img is None:
            return None
    q, sc = detect_with_score(img)
    return doc_features(img, q, sc)


def check_file(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    q, sc = detect_with_score(img)
    flat = warp(img, q) if q is not None else None
    return check(img, q, sc, flat)


def blur_work(task):
    path, corners = task
    img = cv2.imread(path)
    out = []
    for s in BLUR_SIGMAS:
        b = img if s == 0 else cv2.GaussianBlur(img, (0, 0), s)
        flat = warp(b, corners)
        out.append((s, sharpness(flat), high_freq_ratio(flat)))
    return out


def samples(split, extra=None):
    sets = [("selfcap", 1), ("smartdoc", 4 if split == "dev" else 2)]
    tasks, groups = [], []
    if extra:
        for f in sorted(extra.rglob("*")):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                tasks.append((str(f), None, True))
                groups.append(f"extra:{f.name}")
    for name, every in sets:
        for it in load_items(name, split, every):
            doc = f"{name}:{it['cat']}/{it['doc']}"
            tasks.append((it["path"], it["corners"], False))
            groups.append(doc)
            if it["group"] != "background05":
                tasks.append((it["path"], it["corners"], True))
                groups.append(doc)
    return tasks, groups


def matrix(feats):
    return np.array([[f[k] for k in FEATURES] for f in feats], np.float64)


def report(y, p, reject, warn):
    pos, neg = p[y == 1], p[y == 0]
    print(f"  {len(pos)} ảnh có giấy, {len(neg)} ảnh không có giấy, ROC AUC {roc_auc_score(y, p):.3f}, "
          f"AP {average_precision_score(y, p):.3f}")
    print(f"  ngưỡng từ chối p < {reject:.2f}: từ chối đúng {np.mean(neg < reject):.1%} ảnh không có giấy, "
          f"từ chối nhầm {np.mean(pos < reject):.1%} ảnh có giấy")
    print(f"  ngưỡng cảnh báo p < {warn:.2f}: bắt được {np.mean(neg < warn):.1%} ảnh không có giấy, "
          f"cảnh báo nhầm {np.mean(pos < warn):.1%} ảnh có giấy")


def main():
    utf8_output()
    ap = argparse.ArgumentParser(description="Huấn luyện / đánh giá bước kiểm tra ảnh ra")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--negatives", type=Path, default=None,
                    help="chỉ đánh giá mô hình đã lưu trên mọi ảnh trong thư mục này (không có giấy)")
    ap.add_argument("--extra-negatives", type=Path, default=None,
                    help="thêm mọi ảnh trong thư mục này làm mẫu âm (ảnh nguyên, không cắt)")
    ap.add_argument("--no-save", action="store_true", help="không ghi src/quality_model.json")
    ap.add_argument("--roc", type=Path, default=ROC, help="nơi ghi điểm của đường ROC (chỉ trên dev)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    if args.negatives:
        files = sorted(str(f) for f in args.negatives.rglob("*")
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        res = run_pool(check_file, files, args.workers, every=1000)
        st = np.array([r["status"] for r in res])
        print(f"\n{len(st)} ảnh không có giấy trong {args.negatives}: từ chối {np.mean(st == 'reject'):.1%}, "
              f"cảnh báo {np.mean(st == 'warn'):.1%}, nhận nhầm là có giấy {np.mean(st == 'ok'):.1%}")
        for f, r in zip(files, res):
            if r["status"] == "ok":
                print(f"  nhận nhầm: {Path(f).name} (p={r['p_doc']:.2f})")
        return 0

    tasks, groups = samples(args.split, args.extra_negatives)
    feats = run_pool(work, tasks, args.workers, every=200)
    keep = [i for i, f in enumerate(feats) if f is not None]
    X = matrix([feats[i] for i in keep])
    y = np.array([0 if tasks[i][2] else 1 for i in keep])
    g = np.array([groups[i] for i in keep])

    if args.split == "test":
        model = json.loads(MODEL.read_text(encoding="utf-8"))
        p = np.array([p_document(dict(zip(FEATURES, x)), model) for x in X])
        print("\nTẬP TEST")
        report(y, p, model["reject_below"], model["warn_below"])
        return 0

    # Kiểm chéo theo tài liệu để chọn ngưỡng và báo kết quả không lạc quan.
    p_cv = np.zeros(len(y))
    for tr, te in GroupKFold(4).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        p_cv[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    pos = np.sort(p_cv[y == 1])
    reject = float(min(0.5, pos[int(0.01 * len(pos))]))     # từ chối nhầm tối đa khoảng 1%
    warn = float(max(reject, min(0.8, pos[int(0.05 * len(pos))])))
    print("\nkiểm chéo 4 phần theo tài liệu (dev)")
    report(y, p_cv, reject, warn)
    score = X[:, FEATURES.index("score")]
    print(f"  chỉ dùng điểm của bộ dò: ROC AUC {roc_auc_score(y, score):.3f}")
    # Đường ROC của bộ phân loại và của riêng điểm bộ dò, để vẽ hình.
    args.roc.parent.mkdir(parents=True, exist_ok=True)
    with args.roc.open("w", encoding="utf-8", newline="\n") as f:
        f.write("curve,fpr,tpr,threshold,precision\n")
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        for name, v in (("logistic", p_cv), ("score", score)):
            for a, b, t in zip(*roc_curve(y, v)):
                tp, fp = b * n_pos, a * n_neg
                prec = tp / (tp + fp) if tp + fp else 1.0
                f.write(f"{name},{a:.5f},{b:.5f},{t:.5f},{prec:.5f}\n")
    ext = np.array([str(x).startswith("extra:") for x in g])
    if ext.any():
        pe = p_cv[ext]
        print(f"  riêng {ext.sum()} ảnh âm thêm: từ chối {np.mean(pe < reject):.1%}, "
              f"cảnh báo {np.mean((pe >= reject) & (pe < warn)):.1%}, nhận nhầm {np.mean(pe >= warn):.1%}")
        part = ext | (y == 1)
        print(f"  ROC AUC giữa ảnh có giấy và {ext.sum()} ảnh âm thêm: bộ phân loại "
              f"{roc_auc_score(y[part], p_cv[part]):.3f}, chỉ điểm bộ dò {roc_auc_score(y[part], score[part]):.3f}")

    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    print("\nhệ số (đặc trưng đã chuẩn hoá):")
    for k, c in sorted(zip(FEATURES, clf.coef_[0]), key=lambda t: -abs(t[1])):
        print(f"  {k:<14}{c:+.2f}")

    # Ngưỡng độ nét.
    items = load_items("selfcap", "dev")
    br = [r for rs in run_pool(blur_work, [(it["path"], it["corners"]) for it in items],
                                args.workers, every=1000) for r in rs]
    sharp = {s: np.array([v for t, v, _ in br if t == s]) for s in BLUR_SIGMAS}
    hf = {s: np.array([v for t, _, v in br if t == s]) for s in BLUR_SIGMAS}
    cand = np.unique(np.concatenate(list(sharp.values())))
    ok, bad = sharp[0], np.concatenate([sharp[s] for s in BLUR_SIGMAS if s >= 2])
    bal = [(np.mean(ok >= t) + np.mean(bad < t)) / 2 for t in cand]
    blur_below = round(float(cand[int(np.argmax(bal))]), 1)      # đúng giá trị ghi vào mô hình
    print(f"\nđộ nét (phương sai Laplacian) theo mức mờ sigma, trung vị: "
          + ", ".join(f"{s}: {np.median(sharp[s]):.0f}" for s in BLUR_SIGMAS))
    print(f"ngưỡng mờ {blur_below:.1f}: ảnh gốc bị cảnh báo nhầm {np.mean(ok < blur_below):.1%}; "
          + ", ".join(f"sigma {s} bị bắt {np.mean(sharp[s] < blur_below):.1%}" for s in BLUR_SIGMAS[1:]))
    hcand = np.unique(np.concatenate(list(hf.values())))
    hbad = np.concatenate([hf[s] for s in BLUR_SIGMAS if s >= 2])
    hbal = [(np.mean(hf[0] >= t) + np.mean(hbad < t)) / 2 for t in hcand]
    print(f"so sánh: năng lượng tần số cao (FFT), cân bằng tốt nhất {max(hbal):.1%} "
          f"so với phương sai Laplacian {max(bal):.1%}")

    model = {"features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(),
             "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
             "reject_below": round(reject, 3), "warn_below": round(warn, 3),
             "blur_below": blur_below,
             "note": "Huấn luyện bằng scripts/train_quality.py trên tập dev."}
    if args.no_save:
        print("\nkhông ghi mô hình (--no-save)")
        return 0
    MODEL.write_text(json.dumps(model, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"\nghi {MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
