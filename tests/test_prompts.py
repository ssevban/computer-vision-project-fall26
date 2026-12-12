import numpy as np
import pytest

from src import prompts


def make_mask():
    mask = np.zeros((100, 120), np.uint8)
    mask[20:50, 30:80] = 1
    return mask


def test_mask_box():
    assert prompts.mask_box(make_mask()).tolist() == [30, 20, 79, 49]
    with pytest.raises(ValueError):
        prompts.mask_box(np.zeros((5, 5), np.uint8))


def test_jitter_box_bounds_and_scale():
    box = prompts.mask_box(make_mask())
    assert np.allclose(prompts.jitter_box(box, 0.0, prompts.image_rng(0, "a", "box"), (100, 120)), box)
    small = prompts.jitter_box(box, 0.05, prompts.image_rng(0, "a", "box"), (100, 120))
    large = prompts.jitter_box(box, 0.20, prompts.image_rng(0, "a", "box"), (100, 120))
    assert np.allclose((large - box), 4 * (small - box), atol=1e-3)
    assert np.all(np.abs(small - box) <= 0.05 * 50 + 1e-4)
    edge = prompts.jitter_box(np.array([0, 0, 119, 99], np.float32), 0.5, prompts.image_rng(1, "b", "box"), (100, 120))
    assert edge[0] >= 0 and edge[1] >= 0 and edge[2] <= 119 and edge[3] <= 99
    assert edge[0] <= edge[2] and edge[1] <= edge[3]


def test_rng_is_deterministic_and_independent():
    a = prompts.image_rng(42, "img1", "box").uniform(size=4)
    assert np.array_equal(a, prompts.image_rng(42, "img1", "box").uniform(size=4))
    assert not np.array_equal(a, prompts.image_rng(0, "img1", "box").uniform(size=4))
    assert not np.array_equal(a, prompts.image_rng(42, "img2", "box").uniform(size=4))
    assert not np.array_equal(a, prompts.image_rng(42, "img1", "pt").uniform(size=4))


def test_sample_points_inside_mask():
    mask = make_mask()
    for k in prompts.POINT_COUNTS:
        coords, labels = prompts.sample_points(mask, k, prompts.image_rng(0, "a", f"pt{k}"))
        assert coords.shape == (k, 2) and labels.tolist() == [1] * k
        assert all(mask[int(y), int(x)] == 1 for x, y in coords)
    tiny = np.zeros((10, 10), np.uint8)
    tiny[3, 4] = 1
    coords, _ = prompts.sample_points(tiny, 5, prompts.image_rng(0, "t", "pt5"))
    assert coords.tolist() == [[4, 3]] * 5


def test_auto_box_largest_component_and_empty():
    prob = np.zeros((60, 80), np.float32)
    prob[5:10, 5:10] = 0.9
    prob[20:40, 30:70] = 0.6
    assert prompts.auto_box(prob, 0.5).tolist() == [30, 20, 69, 39]
    assert prompts.auto_box(prob, 0.7).tolist() == [5, 5, 9, 9]
    assert prompts.auto_box(prob, 0.95).tolist() == [0, 0, 79, 59]
