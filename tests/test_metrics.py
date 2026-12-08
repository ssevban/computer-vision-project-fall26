import numpy as np
import pytest

from src.metrics import METRIC_NAMES, compute_metrics


def _square_mask(h=64, w=64, top=16, left=16, size=24):
    gt = np.zeros((h, w), np.uint8)
    gt[top:top + size, left:left + size] = 1
    return gt


def test_returns_all_metrics():
    gt = _square_mask()
    out = compute_metrics(gt * 255, gt)
    assert set(out) == set(METRIC_NAMES)


def test_perfect_prediction():
    gt = _square_mask()
    out = compute_metrics(gt.astype(np.uint8) * 255, gt)
    assert out["Sm"] == pytest.approx(1.0)
    # mean Em 256 eşiğin ortalaması; en üst eşikte ikili tahmin boşa düştüğü için tam 1 olmaz
    assert 0.99 < out["Em"] <= 1.0
    assert out["wFm"] == pytest.approx(1.0)
    assert out["MAE"] == pytest.approx(0.0)
    assert out["IoU"] == pytest.approx(1.0)


def test_float_and_uint8_pred_agree():
    rng = np.random.default_rng(42)
    gt = _square_mask()
    prob = rng.random(gt.shape)
    out_f = compute_metrics(prob, gt)
    out_u = compute_metrics(np.round(prob * 255).astype(np.uint8), gt)
    for k in METRIC_NAMES:
        assert out_f[k] == pytest.approx(out_u[k])


def test_gt_0_255_same_as_0_1():
    gt = _square_mask()
    pred = np.zeros_like(gt)
    pred[20:44, 10:30] = 200
    a = compute_metrics(pred, gt)
    b = compute_metrics(pred, gt * 255)
    assert a == b


def test_empty_prediction_on_object():
    gt = _square_mask()
    out = compute_metrics(np.zeros_like(gt), gt)
    assert out["IoU"] == 0.0
    assert out["wFm"] == pytest.approx(0.0)
    assert out["MAE"] == pytest.approx(gt.mean())
    assert out["Sm"] < 0.5


def test_empty_gt_and_empty_prediction():
    gt = np.zeros((64, 64), np.uint8)
    out = compute_metrics(np.zeros_like(gt), gt)
    assert out["IoU"] == 1.0
    assert out["MAE"] == pytest.approx(0.0)
    assert out["Sm"] == pytest.approx(1.0)
    assert 0.99 < out["Em"] <= 1.0


def test_empty_gt_with_false_positive():
    gt = np.zeros((64, 64), np.uint8)
    pred = np.zeros_like(gt)
    pred[:32] = 255
    out = compute_metrics(pred, gt)
    assert out["IoU"] == 0.0
    assert out["MAE"] == pytest.approx(0.5)
    assert out["Sm"] == pytest.approx(0.5)


def test_partial_overlap_iou():
    gt = _square_mask(top=0, left=0, size=32)  # 32x32
    pred = np.zeros_like(gt)
    pred[0:32, 16:48] = 255  # yarısı örtüşüyor
    out = compute_metrics(pred, gt)
    assert out["IoU"] == pytest.approx(512 / 1536)


def test_iou_threshold():
    gt = _square_mask()
    pred = gt.astype(np.uint8) * 100  # 100/255 < 0.5
    assert compute_metrics(pred, gt)["IoU"] == 0.0
    assert compute_metrics(pred, gt, iou_threshold=0.3)["IoU"] == 1.0


def test_better_prediction_scores_higher():
    gt = _square_mask()
    good = gt.astype(np.uint8) * 230
    bad = np.zeros_like(gt)
    bad[40:60, 40:60] = 230
    g, b = compute_metrics(good, gt), compute_metrics(bad, gt)
    for k in ("Sm", "Em", "wFm", "IoU"):
        assert g[k] > b[k]
    assert g["MAE"] < b["MAE"]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((32, 32), np.uint8), np.zeros((32, 33), np.uint8))


def test_non_binary_gt_raises():
    gt = np.full((8, 8), 7, np.uint8)
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((8, 8), np.uint8), gt)


def test_float_out_of_range_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.full((8, 8), 1.5), np.zeros((8, 8), np.uint8))


def test_3d_input_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.uint8))
