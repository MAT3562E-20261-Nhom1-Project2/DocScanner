"""Gán nhãn 4 góc tờ giấy bằng tay: click 4 góc trên từng ảnh, lưu vào data/annotations.

    python scripts/annotate.py                      tất cả ảnh chưa gán nhãn
    python scripts/annotate.py --category receipts  chỉ một nhóm
    python scripts/annotate.py --redo               gán lại cả ảnh đã có nhãn

Phím:
    click   đặt một góc (thứ tự bất kỳ, tool tự sắp lại)
    u       bỏ điểm vừa đặt
    r       xoá hết điểm của ảnh này
    o       xoay chiều đọc thêm 90 độ (góc cần xoay ảnh đã nắn theo chiều kim đồng hồ để
            chữ đứng thẳng); khi đủ 4 góc, cửa sổ "preview" hiện ảnh đã nắn và xoay
    n       lưu, chất lượng ok, sang ảnh kế
    h       lưu, đánh dấu hard (ảnh khó nhưng vẫn gán được)
    x       lưu unusable, không cần đặt điểm (không thấy trang giấy)
    s       bỏ qua, không lưu
    b       quay lại ảnh trước
    q       thoát
"""
import argparse
import ctypes
import json
import sys
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

# Console Windows mặc định là cp1252, không in được tiếng Việt.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
ZOOM_SIZE, ZOOM_FACTOR = 160, 4
BAR_H = 56
CHROME_H = 60           # thanh tiêu đề và viền cửa sổ do Windows vẽ


def _set_dpi_aware():
    """Phải gọi trước khi tạo cửa sổ, nếu không Windows phóng to cửa sổ theo mức
    scale DPI và ảnh cao hơn màn hình dù ta đã tính vừa."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def work_area():
    """Vùng màn hình dùng được, đã trừ taskbar."""
    try:
        r = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)
        w, h = r.right - r.left, r.bottom - r.top
        if w > 200 and h > 200:
            return w, h
    except Exception:
        pass
    return 1600, 900


def order_corners(pts):
    """Sắp 4 điểm theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái.

    Sắp theo góc quanh trọng tâm rồi xoay danh sách, cách này chịu được cả tứ giác
    nghiêng nhiều, khác với cách so tổng và hiệu toạ độ vốn hay sai khi ảnh xoay.
    """
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def draw(view, pts_view, title, help_line, warning=""):
    """Vẽ các điểm đã đặt lên ảnh và thêm thanh tiêu đề phía trên, trả về (ảnh, chiều cao thanh)."""
    canvas = view.copy()
    if pts_view:
        for i, (x, y) in enumerate(pts_view):
            cv2.circle(canvas, (int(x), int(y)), 5, (0, 0, 255), -1)
            cv2.putText(canvas, str(i + 1), (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts_view) > 1:
            poly = np.array(pts_view, dtype=np.int32)
            closed = len(pts_view) == 4
            cv2.polylines(canvas, [poly], closed, (0, 255, 0), 2)

    bar = np.zeros((BAR_H, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(bar, help_line, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)

    # Cảnh báo phải hiện trên cửa sổ, vì stdout bị đệm khi chạy nền nên print không thấy gì.
    if warning:
        (tw, th), _ = cv2.getTextSize(warning, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = (canvas.shape[1] - tw) // 2
        y = canvas.shape[0] - 24
        cv2.rectangle(canvas, (x - 12, y - th - 12), (x + tw + 12, y + 12), (0, 0, 0), -1)
        cv2.putText(canvas, warning, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)

    return np.vstack([bar, canvas]), bar.shape[0]


def zoom_inset(canvas, view, cursor, bar_h):
    """Kính lúp quanh con trỏ, để đặt góc chính xác trên ảnh đã thu nhỏ."""
    if cursor is None:
        return canvas
    cx, cy = cursor
    h, w = view.shape[:2]
    half = ZOOM_SIZE // (2 * ZOOM_FACTOR)
    x0, y0 = int(np.clip(cx - half, 0, max(w - 2 * half, 0))), int(np.clip(cy - half, 0, max(h - 2 * half, 0)))
    patch = view[y0:y0 + 2 * half, x0:x0 + 2 * half]
    if patch.size == 0:
        return canvas
    patch = cv2.resize(patch, (ZOOM_SIZE, ZOOM_SIZE), interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(patch, (ZOOM_SIZE // 2, ZOOM_SIZE // 2), (0, 255, 255), cv2.MARKER_CROSS, 18, 1)
    cv2.rectangle(patch, (0, 0), (ZOOM_SIZE - 1, ZOOM_SIZE - 1), (0, 255, 255), 1)

    # Đặt kính lúp ở góc xa con trỏ nhất, nếu không nó che mất chính cái góc đang muốn click.
    top = cy < h / 2
    left = cx > w / 2
    y1 = bar_h if top else canvas.shape[0] - ZOOM_SIZE
    x1 = 0 if left else canvas.shape[1] - ZOOM_SIZE
    canvas[y1:y1 + ZOOM_SIZE, x1:x1 + ZOOM_SIZE] = patch
    return canvas


def annotation_path(out_dir, image_rel):
    """File nhãn của ảnh <nhom>/<ten>.jpg."""
    return out_dir / Path(image_rel).with_suffix(".json")


def label_meta(image_rel):
    """Các trường lấy từ tên ảnh: printed_a4/D31_S2.jpg là tờ D31, mức S2.

    Chỉ giấy A4 in biết kích thước thật (đơn vị 0.1 mm), các nhóm khác để None.
    """
    category, name = image_rel.split("/")
    doc, _, level = Path(name).stem.partition("_")
    return {"doc": doc, "group": level,
            "model_size": [2100.0, 2970.0] if category == "printed_a4" else None}


def save_annotation(path, image_rel, size, pts_full, quality, orientation=0):
    """Ghi nhãn ra json qua một file tạm, để bị ngắt giữa chừng cũng không hỏng file cũ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "image": image_rel,
        "width": size[0],
        "height": size[1],
        "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in pts_full]
        if pts_full is not None else None,
        "quality": quality,
        "orientation": int(orientation),
        "source": "manual",
        **label_meta(image_rel),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def show_preview(img, pts, mg, scale, orient):
    """Cửa sổ phụ: ảnh nắn từ 4 góc vừa đặt, đã xoay theo chiều đọc đang chọn."""
    sys.path.insert(0, str(ROOT))
    from src.orient import rotate
    from src.warp import warp
    full = order_corners([((x - mg) / scale, (y - mg) / scale) for x, y in pts])
    try:
        flat = rotate(warp(img, full), orient)
    except ValueError:
        return
    s = 600 / max(flat.shape[:2])
    cv2.imshow("preview", cv2.resize(flat, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=ROOT / "data" / "raw", type=Path)
    ap.add_argument("--out", default=ROOT / "data" / "annotations", type=Path)
    ap.add_argument("--category", default=None)
    ap.add_argument("--redo", action="store_true", help="gán lại cả ảnh đã có nhãn")
    ap.add_argument("--view-max", type=int, default=None,
                    help="ép cạnh dài cửa sổ, mặc định tự tính theo màn hình")
    ap.add_argument("--margin", type=int, default=110,
                    help="viền xám quanh ảnh để click được góc nằm ngoài khung")
    args = ap.parse_args()

    _set_dpi_aware()
    sw, sh = work_area()
    mg = max(0, args.margin)
    max_w = args.view_max or int(sw * 0.95)
    max_h = args.view_max or (sh - BAR_H - CHROME_H)
    print(f"màn hình dùng được {sw}x{sh}, khung vẽ tối đa {max_w}x{max_h}, viền {mg}px")

    root = args.images / args.category if args.category else args.images
    files = sorted(p for p in root.rglob("*.jpg"))
    if not files:
        print("không tìm thấy ảnh trong", root)
        return

    todo = []
    done_before = 0
    for p in files:
        rel = p.relative_to(args.images).as_posix()
        if annotation_path(args.out, rel).exists() and not args.redo:
            done_before += 1
            continue
        todo.append(p)
    print(f"{len(files)} ảnh, đã có nhãn {done_before}, cần gán {len(todo)}")
    if not todo:
        return

    state = {"pts": [], "cursor": None, "scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        y_img = y - param["bar_h"]
        if y_img < 0:
            return
        state["cursor"] = (x, y_img)
        if event == cv2.EVENT_LBUTTONDOWN and len(state["pts"]) < 4:
            state["pts"].append((x, y_img))

    win = "annotate"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    i, saved, skipped = 0, 0, 0
    while 0 <= i < len(todo):
        path = todo[i]
        rel = path.relative_to(args.images).as_posix()
        img = cv2.imread(str(path))
        if img is None:
            print("không đọc được", rel)
            i += 1
            continue

        h, w = img.shape[:2]
        # Vừa cả chiều ngang lẫn chiều dọc, và chừa chỗ cho viền ở cả hai phía.
        scale = min(1.0, (max_w - 2 * mg) / w, (max_h - 2 * mg) / h)
        small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

        # Viền xám để đặt được góc nằm ngoài khung ảnh. Toạ độ lưu ra sẽ âm hoặc
        # lớn hơn kích thước ảnh, điều đó hợp lệ và phép nắn vẫn chạy đúng.
        view = cv2.copyMakeBorder(small, mg, mg, mg, mg, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        cv2.rectangle(view, (mg - 1, mg - 1), (mg + small.shape[1], mg + small.shape[0]),
                      (0, 200, 255), 1)
        state["pts"], state["cursor"], state["scale"] = [], None, scale
        state["orient"], shown = 0, None

        param = {"bar_h": BAR_H}
        cv2.setMouseCallback(win, on_mouse, param)

        # cv2.putText không vẽ được chữ có dấu nên chữ trên cửa sổ viết không dấu.
        keys = "click=goc  u=undo  r=reset  o=xoay  n=luu  h=hard  x=unusable  s=bo qua  b=lui  q=thoat"

        action, warn_until = None, 0
        while action is None:
            title = (f"[{i + 1}/{len(todo)}] {rel}   {w}x{h}   diem: {len(state['pts'])}/4"
                     f"   xoay: {state['orient']}")
            warning = "Can du 4 diem truoc khi luu" if warn_until > 0 else ""
            warn_until = max(0, warn_until - 1)
            canvas, bar_h = draw(view, state["pts"], title, keys, warning)
            param["bar_h"] = bar_h
            canvas = zoom_inset(canvas, view, state["cursor"], bar_h)
            cv2.imshow(win, canvas)
            key_now = (tuple(state["pts"]), state["orient"])
            if len(state["pts"]) == 4 and key_now != shown:
                show_preview(img, state["pts"], mg, scale, state["orient"])
                shown = key_now

            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            ch = chr(key).lower() if 32 <= key < 127 else ""

            if ch == "u" and state["pts"]:
                state["pts"].pop()
            elif ch == "r":
                state["pts"] = []
            elif ch == "o":
                state["orient"] = (state["orient"] + 90) % 360
            elif ch in ("n", "h"):
                if len(state["pts"]) != 4:
                    warn_until = 75          # khoảng 1,5 giây
                    continue
                action = "ok" if ch == "n" else "hard"
            elif ch == "x":
                action = "unusable"
            elif ch == "s":
                action = "skip"
            elif ch == "b":
                action = "back"
            elif ch == "q":
                action = "quit"

        if action == "quit":
            break
        if action == "back":
            i = max(0, i - 1)
            continue
        if action == "skip":
            skipped += 1
            i += 1
            continue

        if action == "unusable":
            pts_full = None
        else:
            pts_full = order_corners([((x - mg) / scale, (y - mg) / scale) for x, y in state["pts"]])

        save_annotation(annotation_path(args.out, rel), rel, (w, h), pts_full, action,
                        state["orient"] if pts_full is not None else 0)
        saved += 1
        i += 1

    cv2.destroyAllWindows()
    total = sum(1 for _ in args.out.rglob("*.json"))
    print(f"\nlưu {saved}, bỏ qua {skipped}")
    print(f"tổng số nhãn hiện có: {total}/{len(files)}")


if __name__ == "__main__":
    main()
