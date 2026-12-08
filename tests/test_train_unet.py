"""Sahte veriyle U-Net eğitim ve tahmin hattının duman testi."""

import csv

import cv2
import numpy as np
import pytest
import torch

from src import train_unet
from src.unet import IMAGENET_MEAN, IMAGENET_STD, build_unet

SIZE = 64


class FakeData:
    """src.data arayüzünü taklit eder: read_split, load_sample, unet_transform."""

    def __init__(self):
        self.splits = {
            "train": [f"cod10k/tr{i}" for i in range(6)] + [f"camo/tr{i}" for i in range(2)],
            "val": [f"cod10k/va{i}" for i in range(2)],
            "cod10k_test": [f"te{i}" for i in range(5)],
        }

    def read_split(self, name):
        if name not in self.splits:
            raise FileNotFoundError(name)
        return self.splits[name]

    def load_sample(self, dataset, sid):
        rng = np.random.default_rng(abs(hash((dataset, sid))) % 2**32)
        h, w = 90 + rng.integers(0, 30), 70 + rng.integers(0, 30)
        image = rng.integers(0, 80, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), np.uint8)
        mask[20:50, 15:45] = 1
        image[mask == 1] += 120
        return {"image": image, "mask": mask, "id": sid}

    def unet_transform(self, sample):
        img = cv2.resize(sample["image"], (SIZE, SIZE)).astype(np.float32) / 255
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        mask = cv2.resize(sample["mask"], (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(img.transpose(2, 0, 1)).float(), mask.astype(np.float32)


def test_split_items_parses_dataset_prefix():
    data = FakeData()
    assert train_unet.split_items(data, "train")[0] == ("cod10k", "tr0")
    assert train_unet.split_items(data, "cod10k_test")[0] == ("cod10k", "te0")


def test_method_name():
    assert train_unet.Config(n="50", seed=0).method == "unet_n50_s0"
    assert train_unet.Config(n="50", seed=0).train_split == "train_n50_s0"
    assert train_unet.Config(n="all", seed=42).train_split == "train"


@pytest.fixture
def no_pretrained(monkeypatch):
    monkeypatch.setattr(train_unet, "build_unet", lambda encoder_weights=None: build_unet(encoder_weights=None))


def test_train_and_predict_smoke(tmp_path, no_pretrained):
    data = FakeData()
    cfg = train_unet.Config(
        n="all", seed=42, epochs=2, batch_size=4, num_workers=0, patience=5,
        test_splits=("cod10k_test", "nc4k_test"), out_root=tmp_path,
    )
    train_unet.run(cfg, data_api=data)

    ckpt = tmp_path / "checkpoints" / "unet_nall_s42.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, weights_only=False)
    assert state["epoch"] in (1, 2)

    with open(tmp_path / "results" / "curves" / "unet_nall_s42.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and set(rows[0]) == {"epoch", "train_loss", "val_loss"}

    pred_dir = tmp_path / "preds" / "unet_nall_s42" / "cod10k"
    for sid in data.splits["cod10k_test"]:
        png = cv2.imread(str(pred_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        assert png is not None and png.dtype == np.uint8
        assert png.shape == data.load_sample("cod10k", sid)["mask"].shape

    with open(pred_dir / "_times.csv") as f:
        times = list(csv.DictReader(f))
    assert [r["id"] for r in times] == ["te3", "te4"]  # ilk 3 görüntü ısınma
    assert all(float(r["time_ms"]) > 0 for r in times)

    assert not (tmp_path / "preds" / "unet_nall_s42" / "nc4k").exists()


def test_val_predictions_go_to_preds_val(tmp_path, no_pretrained):
    data = FakeData()
    data.splits["val"] = ["cod10k/va0", "cod10k/va1", "cod10k/va2", "camo/va0", "camo/va1"]
    data.splits["empty_test"] = []
    cfg = train_unet.Config(
        n="all", seed=42, epochs=1, batch_size=4, num_workers=0,
        test_splits=("val", "cod10k_test", "empty_test"), out_root=tmp_path,
    )
    train_unet.run(cfg, data_api=data)

    val_root = tmp_path / "preds_val" / "unet_nall_s42"
    for line in data.splits["val"]:
        ds, sid = line.split("/")
        assert (val_root / ds / f"{sid}.png").exists()
        assert not (tmp_path / "preds" / "unet_nall_s42" / ds / f"{sid}.png").exists()

    with open(val_root / "camo" / "_times.csv") as f:
        assert [r["id"] for r in csv.DictReader(f)] == ["va0", "va1"]
    with open(val_root / "cod10k" / "_times.csv") as f:
        assert list(csv.DictReader(f)) == []

    test_files = {p.name for p in (tmp_path / "preds" / "unet_nall_s42" / "cod10k").iterdir()}
    assert test_files == {f"te{i}.png" for i in range(5)} | {"_times.csv"}
