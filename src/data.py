import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("COD_DATA_ROOT", ROOT / "data"))
SPLITS_DIR = ROOT / "splits"

DATASETS = ("cod10k", "camo", "nc4k", "duts")
TRAIN_DATASETS = ("cod10k", "camo")
TEST_DATASETS = ("cod10k", "camo", "nc4k", "duts")

# COD10K resmi train ve test kümelerinde birebir aynı görüntü ve maske; test standart kalsın diye train'den çıkarılır.
TRAIN_TEST_DUPLICATES = {
    "cod10k": ("COD10K-CAM-1-Aquatic-3-Crab-32", "COD10K-CAM-2-Terrestrial-23-Cat-1506"),
}

SPLIT_SEED = 42
VAL_FRACTION = 0.1
LABEL_SEEDS = (42, 0, 1)
LABEL_COUNTS = (50, 100, 250, 500)
DUTS_SUBSET = 1000

UNET_SIZE = 352
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_ids(dataset, part):
    return sorted(p.stem for p in (DATA_ROOT / dataset / part / "Imgs").glob("*.jpg"))


@lru_cache(maxsize=None)
def _part_index(dataset):
    index = {}
    for part in ("test", "train"):
        for sid in list_ids(dataset, part):
            index.setdefault(sid, part)
    return index


def _paths(dataset, sid):
    part = _part_index(dataset).get(sid)
    if part is None:
        raise KeyError(f"{dataset}/{sid} bulunamadı ({DATA_ROOT})")
    base = DATA_ROOT / dataset / part
    return base / "Imgs" / f"{sid}.jpg", base / "GT" / f"{sid}.png"


def load_sample(dataset, sid):
    img_path, gt_path = _paths(dataset, sid)
    # Windows'ta cv2.imread ASCII dışı yolu açamıyor
    image = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    mask = cv2.imdecode(np.fromfile(str(gt_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise IOError(f"okunamadı: {img_path} / {gt_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"{dataset}/{sid}: maske {mask.shape}, görüntü {image.shape[:2]}")
    # DUTS maskelerinde kenar yumuşatmasından gelen ara gri değerler var; COD protokolündeki gibi 128'de ikilenir.
    return {"image": image, "mask": (mask >= 128).astype(np.uint8), "id": sid}


def load_mask(dataset, sid):
    _, gt_path = _paths(dataset, sid)
    mask = cv2.imdecode(np.fromfile(str(gt_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise IOError(f"okunamadı: {gt_path}")
    return (mask >= 128).astype(np.uint8)


def unet_transform(sample, size=UNET_SIZE):
    image = cv2.resize(sample["image"], (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(sample["mask"], (size, size), interpolation=cv2.INTER_NEAREST)
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1).copy(), mask.astype(np.float32)


def read_split(name):
    path = SPLITS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(path)
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _write(name, lines):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    (SPLITS_DIR / f"{name}.txt").write_text("\n".join(lines) + "\n")


def make_splits():
    train, val = [], []
    rng = np.random.default_rng(SPLIT_SEED)
    # Val her veri setinden ayrı ayrı %10 seçilir ki COD10K/CAMO oranı train ve val'de aynı kalsın.
    for ds in TRAIN_DATASETS:
        drop = set(TRAIN_TEST_DUPLICATES.get(ds, ()))
        ids = [sid for sid in list_ids(ds, "train") if sid not in drop]
        perm = rng.permutation(len(ids))
        n_val = round(len(ids) * VAL_FRACTION)
        val += sorted(f"{ds}/{ids[i]}" for i in perm[:n_val])
        train += sorted(f"{ds}/{ids[i]}" for i in perm[n_val:])
    _write("train", train)
    _write("val", val)

    # Aynı tohumda küçük alt küme büyüğün içinde kalır; etiket sayısının etkisi örnek değişiminden ayrılır.
    for seed in LABEL_SEEDS:
        order = np.random.default_rng(seed).permutation(len(train))
        for n in LABEL_COUNTS:
            _write(f"train_n{n}_s{seed}", sorted(train[i] for i in order[:n]))

    for ds in TEST_DATASETS:
        ids = list_ids(ds, "test")
        if ds == "duts":
            pick = np.random.default_rng(SPLIT_SEED).choice(len(ids), DUTS_SUBSET, replace=False)
            ids = sorted(ids[i] for i in pick)
        _write(f"{ds}_test", ids)

    return {"train": len(train), "val": len(val)}


if __name__ == "__main__":
    print(make_splits())
