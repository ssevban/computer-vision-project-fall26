import csv

import numpy as np
import torch

from src import data, predict_sam, sam_utils


def test_variant_names():
    names = set(predict_sam.zero_shot_variants())
    assert len(names) == 19
    assert {"sam_zs_box", "sam_zs_box_j5_s42", "sam_zs_box_j20_s1", "sam_zs_pt1_s0", "sam_zs_pt5_s42"} <= names


def test_variants_are_deterministic_and_seed_dependent():
    m = np.zeros((50, 60), np.uint8)
    m[10:30, 15:45] = 1
    v = predict_sam.zero_shot_variants()
    a = v["sam_zs_box_j10_s42"](m, "x")["box"]
    assert np.array_equal(a, v["sam_zs_box_j10_s42"](m, "x")["box"])
    assert not np.array_equal(a, v["sam_zs_box_j10_s0"](m, "x")["box"])
    assert v["sam_zs_pt1_s0"](m, "x")["multimask"] and not v["sam_zs_pt3_s0"](m, "x")["multimask"]


def test_predict_splits_writes_pngs_and_times(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    samples = {}
    for i in range(5):
        img = rng.integers(0, 255, (40 + i, 70, 3), dtype=np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[5:25, 10:50] = 1
        samples[f"t{i}"] = {"image": img, "mask": mask, "id": f"t{i}"}
    monkeypatch.setattr(data, "read_split", lambda name: list(samples))
    monkeypatch.setattr(data, "load_sample", lambda ds, sid: samples[sid])
    torch.manual_seed(0)
    sam = sam_utils.load_sam(checkpoint=None, device=torch.device("cpu"))
    variants = {k: v for k, v in predict_sam.zero_shot_variants().items() if k in ("sam_zs_box", "sam_zs_pt1_s42")}
    predict_sam.predict_splits(sam, variants, ["camo_test"], tmp_path)
    for method in variants:
        d = tmp_path / "preds" / method / "camo"
        assert sorted(p.stem for p in d.glob("*.png")) == sorted(samples)
        with open(d / "_times.csv") as f:
            assert [r["id"] for r in csv.DictReader(f)] == ["t3", "t4"]
