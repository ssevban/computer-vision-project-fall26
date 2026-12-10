import zlib

import cv2
import numpy as np

BOX_JITTERS = (0.05, 0.10, 0.20)
POINT_COUNTS = (1, 3, 5)
TRAIN_BOX_JITTER = 0.10
AUTO_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def image_rng(seed, sid, stream):
    # Python hash() süreçten sürece değişir; crc32 ile istem, görüntü işlenme sırasından bağımsız ve tekrarlanabilir olur.
    return np.random.default_rng([seed, zlib.crc32(sid.encode()), zlib.crc32(stream.encode())])


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("boş maske")
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def jitter_box(box, frac, rng, shape):
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    # Aynı rng akışında uniform(-f, f) = f * (2u - 1): farklı sapma oranları aynı yönde, sadece büyüklükte ayrışır.
    noise = rng.uniform(-1.0, 1.0, 4) * frac * np.array([bw, bh, bw, bh])
    nx0, ny0, nx1, ny1 = box + noise
    nx0, nx1 = sorted((float(np.clip(nx0, 0, w - 1)), float(np.clip(nx1, 0, w - 1))))
    ny0, ny1 = sorted((float(np.clip(ny0, 0, h - 1)), float(np.clip(ny1, 0, h - 1))))
    return np.array([nx0, ny0, nx1, ny1], dtype=np.float32)


def sample_points(mask, k, rng):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("boş maske")
    idx = rng.choice(len(xs), size=k, replace=len(xs) < k)
    coords = np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)
    return coords, np.ones(k, dtype=np.int64)


def auto_box(prob, thr):
    h, w = prob.shape[:2]
    binary = (prob >= thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        # U-Net hiçbir şey bulamazsa SAM'e tüm görüntü verilir; yöntem tahminsiz kalmaz, başarısızlık analizinde ayrıca sayılır.
        return np.array([0, 0, w - 1, h - 1], dtype=np.float32)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[i, :4]
    return np.array([x, y, x + bw - 1, y + bh - 1], dtype=np.float32)
