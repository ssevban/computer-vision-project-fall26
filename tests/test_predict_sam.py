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
    a = v["sam_zs_box_j10_s42"]({"mask": m}, "x")["box"]
    assert np.array_equal(a, v["sam_zs_box_j10_s42"]({"mask": m}, "x")["box"])
    assert not np.array_equal(a, v["sam_zs_box_j10_s0"]({"mask": m}, "x")["box"])
    assert v["sam_zs_pt1_s0"]({"mask": m}, "x")["multimask"] and not v["sam_zs_pt3_s0"]({"mask": m}, "x")["multimask"]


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


def test_finetuned_and_auto_variants(tmp_path, monkeypatch):
    from src.unet import build_unet

    rng = np.random.default_rng(1)
    samples = {}
    for name in ("v0", "v1", "t0", "t1", "t2", "t3"):
        img = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[8:30, 10:50] = 1
        samples[name] = {"image": img, "mask": mask, "id": name}
    splits = {"val": ["camo/v0", "camo/v1"], "camo_test": ["t0", "t1", "t2", "t3"]}
    monkeypatch.setattr(data, "read_split", lambda name: splits[name])
    monkeypatch.setattr(data, "load_sample", lambda ds, sid: samples[sid])

    torch.manual_seed(0)
    sam = sam_utils.load_sam(checkpoint=None, device=torch.device("cpu"))
    for n in predict_sam.FT_NS:
        torch.save({"mask_decoder": sam.mask_decoder.state_dict()}, tmp_path / f"sam_ft_n{n}_s42.pt")
    emb_root = tmp_path / "emb"
    emb_root.mkdir()
    np.save(emb_root / "camo.npy", rng.standard_normal((2, 256, 64, 64)).astype(np.float16))
    (emb_root / "camo_ids.txt").write_text("v0\nv1\n")
    unet = build_unet(encoder_weights=None).eval()

    dec = predict_sam.load_decoder(sam, tmp_path / "sam_ft_nall_s42.pt")
    thr, means = predict_sam.select_threshold(sam, dec, unet, emb_root)
    assert thr in means and set(means) == set(predict_sam.prompts.AUTO_THRESHOLDS)

    variants = predict_sam.finetuned_variants(sam, 42, tmp_path, unet, thr)
    assert set(variants) == {f"sam_ft_n{n}_s42" for n in predict_sam.FT_NS} | {"sam_auto_s42"}
    ft_box = variants["sam_ft_n50_s42"](samples["t0"], "t0")["box"]
    zs_box = predict_sam.zero_shot_variants()["sam_zs_box_j10_s42"](samples["t0"], "t0")["box"]
    assert np.array_equal(ft_box, zs_box)

    out = tmp_path / "out"
    predict_sam.predict_splits(sam, variants, ["camo_test"], out, warmup=1)
    for method in variants:
        assert len(list((out / "preds" / method / "camo").glob("*.png"))) == 4
