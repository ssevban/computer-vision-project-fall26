import csv

import numpy as np
import pytest
import torch

from src import data, sam_utils
from src import train_sam_decoder as tsd


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    splits = {
        "train": ["cod10k/a", "cod10k/b", "camo/c"],
        "val": ["cod10k/d", "camo/e"],
    }
    rng = np.random.default_rng(0)
    masks = {}
    for line in splits["train"] + splits["val"]:
        ds, sid = line.split("/")
        m = np.zeros((60 + len(sid) * 7, 90), np.uint8)
        m[10:40, 20:70] = 1
        masks[(ds, sid)] = m
    emb_root = tmp_path / "emb"
    emb_root.mkdir()
    for ds in ("cod10k", "camo"):
        ids = sorted(sid for d, sid in masks if d == ds)
        np.save(emb_root / f"{ds}.npy", rng.standard_normal((len(ids), 256, 64, 64)).astype(np.float16))
        (emb_root / f"{ds}_ids.txt").write_text("\n".join(ids) + "\n")

    monkeypatch.setattr(data, "read_split", lambda name: splits[name])
    monkeypatch.setattr(data, "load_mask", lambda ds, sid: masks[(ds, sid)])
    real_load = sam_utils.load_sam
    monkeypatch.setattr(sam_utils, "load_sam", lambda checkpoint=None, device=None: real_load(None, device))
    return emb_root


def test_low_res_target_frame():
    mask = np.zeros((300, 600), np.uint8)
    mask[:, :300] = 1
    t = tsd.low_res_target(mask)
    assert t.shape == (256, 256)
    assert t[:128, :128].all() and not t[:128, 129:].any()
    assert not t[128:].any()


def test_run_trains_decoder_only(tmp_path, fake_env):
    cfg = tsd.Config(n="all", seed=42, epochs=2, batch_size=2, num_workers=0, embed_root=fake_env, out_root=tmp_path)
    torch.manual_seed(0)
    ckpt = tsd.run(cfg, device=torch.device("cpu"))
    state = torch.load(ckpt, weights_only=False)
    assert set(state) == {"mask_decoder", "epoch", "val_loss"}
    assert all(k.startswith(("transformer", "iou_token", "mask_tokens", "output_upscaling",
                             "output_hypernetworks_mlps", "iou_prediction_head")) for k in state["mask_decoder"])
    with open(tmp_path / "results" / "curves" / "sam_ft_nall_s42.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["0", "1", "2"]
    sam = tsd.load_finetuned(ckpt, device=torch.device("cpu"))
    assert sam.mask_decoder.state_dict().keys() == state["mask_decoder"].keys()


def test_val_prompt_is_fixed(fake_env):
    ds = tsd.DecoderDataset([("cod10k", "d")], fake_env, train=False)
    assert np.array_equal(ds[0][2], ds[0][2])
