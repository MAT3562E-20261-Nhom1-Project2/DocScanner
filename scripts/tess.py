"""Gọi Tesseract OCR qua dòng lệnh, và tính tỉ lệ lỗi ký tự (CER) / lỗi từ (WER).

Cần cài Tesseract (Windows: winget install UB-Mannheim.TesseractOCR; Ubuntu, Colab:
apt-get install tesseract-ocr). Dữ liệu ngôn ngữ eng, vie, osd nằm trong một thư mục tessdata,
mặc định là outputs/tessdata; tệp nào còn thiếu được tải tự động ở lần dùng đầu, hoặc tải trước bằng
    python scripts/tess.py --setup
Đổi đường dẫn bằng biến môi trường TESSERACT (file chạy) và TESSDATA (thư mục).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESSDATA = Path(os.environ.get("TESSDATA", ROOT / "outputs" / "tessdata"))
TESSDATA_URL = "https://github.com/tesseract-ocr/{}/raw/main/{}.traineddata"
# Bản dữ liệu dùng cho các kết quả trong README: eng và osd từ tessdata_fast, vie từ tessdata.
TESSDATA_REPO = {"eng": "tessdata_fast", "osd": "tessdata_fast", "vie": "tessdata"}


def binary():
    """Đường dẫn tới tesseract: biến TESSERACT, PATH, hoặc chỗ cài mặc định trên Windows."""
    for c in (os.environ.get("TESSERACT"), shutil.which("tesseract"),
              r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        if c and Path(c).exists():
            return str(c)
    raise SystemExit("Không tìm thấy tesseract. Cài Tesseract 5 rồi đặt biến TESSERACT.")


def setup(langs=("eng", "vie", "osd")):
    """Tải dữ liệu ngôn ngữ còn thiếu về TESSDATA."""
    TESSDATA.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        dst = TESSDATA / f"{lang}.traineddata"
        if not dst.exists():
            print(f"tải {lang}.traineddata", flush=True)
            # Tải ra tệp tạm rồi mới đổi tên, để các tiến trình chạy song song không đọc phải
            # một tệp đang tải dở.
            tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
            urllib.request.urlretrieve(TESSDATA_URL.format(TESSDATA_REPO.get(lang, "tessdata_fast"), lang), tmp)
            os.replace(tmp, dst)
    return TESSDATA


def _run(img, args):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.png"
        cv2.imwrite(str(p), img)
        r = subprocess.run([binary(), str(p), "stdout", "--tessdata-dir", str(TESSDATA), *args],
                           capture_output=True, timeout=300)
    return r.stdout.decode("utf-8", errors="replace"), r.stderr.decode("utf-8", errors="replace")


def ocr(img, lang="eng", psm=3):
    """Chữ đọc được trong ảnh (BGR, xám hoặc nhị phân)."""
    setup(lang.split("+"))
    return _run(img, ["-l", lang, "--psm", str(psm)])[0]


def osd(img):
    """Chế độ nhận hướng trang của Tesseract: (góc cần xoay theo chiều kim đồng hồ, độ tin cậy).

    Trả về (None, 0.0) khi Tesseract không đủ chữ để đoán.
    """
    setup(["osd"])
    out, err = _run(img, ["--psm", "0"])
    text = out + err
    rot = re.search(r"Rotate:\s*(\d+)", text)
    conf = re.search(r"Orientation confidence:\s*([\d.]+)", text)
    if not rot:
        return None, 0.0
    return int(rot.group(1)), float(conf.group(1)) if conf else 0.0


def normalize_text(s):
    """Chuẩn hoá trước khi so: Unicode NFC, bỏ đường kẻ (từ 3 dấu - = _ ~ . liền nhau), gộp mọi
    khoảng trắng và xuống dòng thành một dấu cách."""
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[-=_~.]{3,}", " ", s)          # đường kẻ, gạch nối dài của hoá đơn
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a, b):
    """Khoảng cách sửa (chèn, xoá, thay) giữa hai dãy, quy hoạch động theo từng hàng bằng numpy.

    cur[j] = min(prev[j] + 1, prev[j-1] + thay, cur[j-1] + 1). Phần chèn phụ thuộc cur[j-1]
    nên viết lại thành j + min_{k<=j}(t[k] - k), tính bằng cực tiểu luỹ tích.
    """
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    codes = {c: i for i, c in enumerate(set(a) | set(b))}
    ca = np.array([codes[c] for c in a])
    cb = np.array([codes[c] for c in b])
    j = np.arange(len(cb) + 1)
    prev = j.copy()
    for x in ca:
        t = np.empty_like(prev)
        t[0] = prev[0] + 1
        t[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (cb != x))
        prev = j + np.minimum.accumulate(t - j)
    return int(prev[-1])


def cer(ref, hyp):
    ref, hyp = normalize_text(ref), normalize_text(hyp)
    return levenshtein(ref, hyp) / max(len(ref), 1)


def wer(ref, hyp):
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    return levenshtein(r, h) / max(len(r), 1)


if __name__ == "__main__":
    if "--setup" in sys.argv:
        print(f"tessdata: {setup()}")
        print(subprocess.run([binary(), "--tessdata-dir", str(TESSDATA), "--list-langs"],
                             capture_output=True, text=True).stdout)
