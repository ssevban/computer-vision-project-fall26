"""Görüntü bazlı bölütleme metrikleri.

S-measure, mean E-measure, ağırlıklı F-measure ve MAE `pysodmetrics` ile,
IoU ise sabit eşikle ikilileştirilmiş tahmin üzerinden hesaplanır.

Girdi kuralları:
- pred: HxW olasılık haritası. uint8 ise 0-255, float ise [0, 1] aralığında.
- gt:   HxW maske. {0, 1} veya {0, 255} değerli, bool da olabilir.
"""

import numpy as np
import py_sod_metrics as sod

METRIC_NAMES = ("Sm", "Em", "wFm", "MAE", "IoU")


def _pred_to_uint8(pred):
    pred = np.asarray(pred)
    if pred.ndim != 2:
        raise ValueError(f"pred 2 boyutlu olmalı, gelen şekil: {pred.shape}")
    if pred.dtype == np.uint8:
        return pred
    if pred.dtype == bool:
        return pred.astype(np.uint8) * 255
    pred = pred.astype(np.float64)
    if pred.min() < 0 or pred.max() > 1:
        raise ValueError("float pred [0, 1] aralığında olmalı")
    return np.round(pred * 255).astype(np.uint8)


def _gt_to_uint8(gt):
    gt = np.asarray(gt)
    if gt.ndim != 2:
        raise ValueError(f"gt 2 boyutlu olmalı, gelen şekil: {gt.shape}")
    values = np.unique(gt)
    if not set(values.tolist()) <= {0, 1, 255}:
        raise ValueError(f"gt ikili olmalı ({{0,1}} veya {{0,255}}), bulunan değerler: {values[:10]}")
    return (gt > 0).astype(np.uint8) * 255


def iou(pred_u8, gt_u8, threshold=0.5):
    """İkilileştirilmiş tahmin ile GT arasındaki IoU. İkisi de boşsa 1 döner."""
    p = pred_u8 >= threshold * 255
    g = gt_u8 > 0
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / union)


def compute_metrics(pred, gt, iou_threshold=0.5):
    """Tek görüntü için {"Sm", "Em", "wFm", "MAE", "IoU"} sözlüğü döndürür.

    Em, 256 eşik üzerinden ortalama E-measure'dır (mean Em).
    Kusursuz ikili tahminde bile en üst eşik tahmini boşalttığı için Em ~0.997 çıkar,
    COD değerlendirme araçlarındaki mean Em ile aynı davranış.
    """
    pred_u8 = _pred_to_uint8(pred)
    gt_u8 = _gt_to_uint8(gt)
    if pred_u8.shape != gt_u8.shape:
        raise ValueError(f"pred {pred_u8.shape} ile gt {gt_u8.shape} boyutu uyuşmuyor")

    sm, em, wfm, mae = sod.Smeasure(), sod.Emeasure(), sod.WeightedFmeasure(), sod.MAE()
    for m in (sm, em, wfm, mae):
        m.step(pred=pred_u8, gt=gt_u8)

    return {
        "Sm": float(sm.get_results()["sm"]),
        "Em": float(np.mean(em.get_results()["em"]["curve"])),
        "wFm": float(wfm.get_results()["wfm"]),
        "MAE": float(mae.get_results()["mae"]),
        "IoU": iou(pred_u8, gt_u8, iou_threshold),
    }
