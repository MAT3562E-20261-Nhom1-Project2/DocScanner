"""Kiểm tra src/enhance.py trên ảnh tổng hợp, và cách scripts/enhance_all.py chọn ảnh mẫu."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.enhance import enhance  # noqa: E402
from scripts.enhance_all import comparison_items, dev_items  # noqa: E402


def shadowed_page():
    """Trang giấy nền vàng có một dòng chữ mờ, ánh sáng tối dần từ phải sang trái."""
    h, w = 400, 600
    light = np.linspace(0.45, 1.0, w, dtype=np.float32)[None, :, None]
    paper = np.full((h, w, 3), (210, 230, 245), dtype=np.float32)
    # Chữ mờ ở cả vùng tối và sáng, nền vàng và ánh sáng biến thiên.
    paper[190:194, 60:540] -= 45
    return (paper * light).astype(np.uint8)


def test_reduces_shadow_and_yellow_background_without_losing_faint_ink():
    page = shadowed_page()
    clean = enhance(page)
    before = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    assert after[100].std() < before[100].std() * 0.35
    assert after[100].mean() > 240
    assert np.ptp(clean[100].mean(axis=0)) < 5
    # Nét chữ vẫn tối hơn nền bên cạnh ít nhất 35 mức xám ở hai phía.
    for x in (90, 500):
        assert float(after[180, x]) - float(after[191, x]) > 35


def test_keeps_blue_ink_and_large_dark_illustration():
    page = np.full((400, 600, 3), (210, 230, 245), dtype=np.uint8)
    page[80:84, 30:570] = (170, 65, 30)
    page[200:350, 200:400] = (45, 45, 45)
    clean = enhance(page)
    blue = clean[81, 300].astype(int)
    assert blue[0] > blue[1] + 50 and blue[0] > blue[2] + 50
    assert clean[270, 300].max() < 120


@pytest.mark.parametrize("method", ["normalize", "adaptive"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 7, 3), (100, 200), (180, 240, 3)])
@pytest.mark.parametrize("value", [0, 128, 255])
def test_contract_on_small_and_constant_images(method, shape, value):
    page = np.full(shape, value, dtype=np.uint8)
    before = page.copy()
    page.flags.writeable = False
    result = enhance(page, method=method)
    assert result.dtype == np.uint8
    assert result.shape == (shape if method == "normalize" else shape[:2])
    assert np.array_equal(page, before)
    assert not np.shares_memory(result, page)
    if method == "adaptive":
        assert set(np.unique(result)) <= {0, 255}
    elif value == 0:
        assert not result.any()  # phần nằm ngoài khung từ warp vẫn đen


@pytest.mark.parametrize("method", ["normalize", "adaptive"])
def test_realistic_input_is_not_modified(method):
    page = shadowed_page()
    before = page.copy()
    enhance(page[:, ::-1], method=method)  # cả mảng không liên tục
    np.testing.assert_array_equal(page, before)


def test_adaptive_retains_dark_text_in_uneven_light():
    result = enhance(shadowed_page(), method="adaptive")
    assert result[191, 90] == 0 and result[191, 500] == 0
    assert result[100, 90] == 255 and result[100, 500] == 255


@pytest.mark.parametrize("bad", [None, [], np.zeros((0, 4, 3), dtype=np.uint8),
                                 np.zeros((5, 5, 4), dtype=np.uint8),
                                 np.zeros((5, 5, 1), dtype=np.uint8),
                                 np.zeros((5, 5, 3), dtype=np.float32)])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        enhance(bad)


def test_unknown_method():
    with pytest.raises(ValueError, match="method"):
        enhance(np.zeros((3, 3, 3), dtype=np.uint8), method="unknown")


def test_comparisons_use_only_dev_and_cover_all_categories_and_levels(tmp_path):
    # Cùng kiểu tên với bộ dữ liệu: <nhom>/D<id>_S<muc>.json, 10 tờ mỗi nhóm,
    # 3 tờ cuối thuộc test, mỗi tờ 4 mức khó S1..S4.
    ann = tmp_path / "annotations"
    dev, test = [], []
    for c, category in enumerate(("a", "b", "c", "d")):
        for k in range(1, 11):
            doc = f"D{10 * c + k:02}"
            (test if k > 7 else dev).append(f"{category}/{doc}")
            for level in range(1, 5):
                p = ann / category / f"{doc}_S{level}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}", encoding="utf-8")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": dev, "test": test}), encoding="utf-8")
    items = dev_items(split, ann)
    sample = comparison_items(items)
    assert len(items) == 4 * 7 * 4 and len(sample) == 16
    assert len({it["image"] for it in sample}) == 16
    assert all(f"{it['category']}/{it['doc']}" in dev for it in items)
    assert {(it["category"], it["group"]) for it in sample} == {
        (category, f"S{level}") for category in ("a", "b", "c", "d") for level in range(1, 5)}
    # mỗi nhóm, các mức khó lấy từ những tờ khác nhau khi có đủ tờ
    for category in ("a", "b", "c", "d"):
        assert len({it["doc"] for it in sample if it["category"] == category}) == 4
