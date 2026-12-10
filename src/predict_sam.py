"""SAM ile test kümelerinde tahmin üretimi: her görüntü bir kez kodlanır, tüm istem varyantları aynı embedding'i kullanır.

Örnekler:
    python -m src.predict_sam                                   # sıfır-atış 19 varyant, 4 test kümesi
    python -m src.predict_sam --splits camo_test --limit 5
    python -m src.predict_sam --mode ft --seed 42 --ft-dir checkpoints --unet-ckpt checkpoints/unet_nall_s42.pt \\
        --embed-root embeddings

Çıktı:  preds/<yöntem>/<veri>/<id>.png ve _times.csv (time_ms = görüntü kodlama + istem + kod çözme; otomatik
        kutuda U-Net süresi de eklenir). ft modunda results/auto_threshold_s<tohum>.json (val'de seçilen eşik).
Yöntemler: zs: sam_zs_box, sam_zs_box_j<5|10|20>_s<tohum>, sam_zs_pt<1|3|5>_s<tohum>
           ft: sam_ft_n<n>_s<tohum> (istem: sam_zs_box_j10_s<tohum> ile aynı %10 sapmalı kutu),
               sam_auto_s<tohum> (U-Net n=all haritasından kutu, sam_ft_nall_s<tohum> kod çözücüsü)
"""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src import data, prompts, sam_utils
from src.train_unet import load_model, split_items

ROOT = Path(__file__).resolve().parents[1]
TEST_SPLITS = ("cod10k_test", "camo_test", "nc4k_test", "duts_test")
SEEDS = data.LABEL_SEEDS
FT_NS = ("all",) + tuple(str(n) for n in sorted(data.LABEL_COUNTS, reverse=True))


def zero_shot_variants():
    variants = {"sam_zs_box": lambda smp, sid: {"box": prompts.mask_box(smp["mask"])}}
    for seed in SEEDS:
        for frac in prompts.BOX_JITTERS:
            variants[f"sam_zs_box_j{round(frac * 100)}_s{seed}"] = (
                lambda smp, sid, f=frac, s=seed: {"box": _jittered(smp["mask"], f, s, sid)})
        for k in prompts.POINT_COUNTS:
            variants[f"sam_zs_pt{k}_s{seed}"] = (
                lambda smp, sid, k=k, s=seed:
                {"points": prompts.sample_points(smp["mask"], k, prompts.image_rng(s, sid, f"pt{k}")),
                 "multimask": k == 1})
    return variants


def _jittered(mask, frac, seed, sid):
    return prompts.jitter_box(prompts.mask_box(mask), frac, prompts.image_rng(seed, sid, "box"), mask.shape)


@torch.no_grad()
def unet_prob(model, sample, device):
    x, _ = data.unet_transform(sample)
    h, w = sample["image"].shape[:2]
    logits = model(torch.as_tensor(x, dtype=torch.float32)[None].to(device))
    return torch.sigmoid(F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False))[0, 0].cpu().numpy()


def load_decoder(sam, ckpt_path):
    dec = copy.deepcopy(sam.mask_decoder)
    state = torch.load(ckpt_path, map_location=next(sam.parameters()).device, weights_only=False)
    dec.load_state_dict(state["mask_decoder"])
    return dec.eval()


@torch.no_grad()
def select_threshold(sam, decoder, unet, embed_root, thresholds=prompts.AUTO_THRESHOLDS, limit=None):
    from src.train_sam_decoder import EmbeddingStore

    device = next(sam.parameters()).device
    store = EmbeddingStore(embed_root)
    scores = {t: [] for t in thresholds}
    for ds, sid in split_items(data, "val")[:limit]:
        sample = data.load_sample(ds, sid)
        gt = sample["mask"] > 0
        prob = unet_prob(unet, sample, device)
        emb = torch.from_numpy(store.get(ds, sid))[None].to(device)
        for t in thresholds:
            logits = sam_utils.predict(sam, emb, gt.shape, box=prompts.auto_box(prob, t), decoder=decoder)
            # sigmoid >= 0.5 ile logit >= 0 aynı; metrics.iou'daki 0.5 eşiğiyle tutarlı.
            pred = (logits >= 0).cpu().numpy()
            union = (pred | gt).sum()
            scores[t].append((pred & gt).sum() / union if union else 1.0)
    means = {t: float(np.mean(v)) for t, v in scores.items()}
    return max(thresholds, key=lambda t: means[t]), means


def finetuned_variants(sam, seed, ft_dir, unet=None, auto_thr=None):
    device = next(sam.parameters()).device
    variants, decoders = {}, {}
    for n in FT_NS:
        decoders[n] = load_decoder(sam, Path(ft_dir) / f"sam_ft_n{n}_s{seed}.pt")
        variants[f"sam_ft_n{n}_s{seed}"] = (
            lambda smp, sid, d=decoders[n]:
            {"box": _jittered(smp["mask"], prompts.TRAIN_BOX_JITTER, seed, sid), "decoder": d})
    if unet is not None:
        def auto(smp, sid):
            _sync(device)
            t0 = time.perf_counter()
            prob = unet_prob(unet, smp, device)
            box = prompts.auto_box(prob, auto_thr)
            return {"box": box, "decoder": decoders["all"], "extra_ms": (time.perf_counter() - t0) * 1000}
        variants[f"sam_auto_s{seed}"] = auto
    return variants


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def write_times(path, times):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "time_ms"])
        for sid, ms in times.items():
            w.writerow([sid, f"{ms:.3f}"])


@torch.no_grad()
def predict_splits(sam, variants, splits=TEST_SPLITS, out_root=ROOT, limit=None, warmup=3):
    device = next(sam.parameters()).device
    for split in splits:
        items = split_items(data, split)[:limit]
        times = {m: {} for m in variants}
        t_split = time.time()
        for i, (ds, sid) in enumerate(items):
            sample = data.load_sample(ds, sid)
            size = sample["mask"].shape
            _sync(device)
            t0 = time.perf_counter()
            emb = sam_utils.embed(sam, sample["image"])
            _sync(device)
            t_embed = time.perf_counter() - t0
            for method, make_prompt in variants.items():
                kw = make_prompt(sample, sid)
                extra_ms = kw.pop("extra_ms", 0.0)
                t0 = time.perf_counter()
                logits = sam_utils.predict(sam, emb, size, **kw)
                png = sam_utils.prob_png(logits)
                t_dec = time.perf_counter() - t0
                if i >= warmup:
                    times[method][sid] = (t_embed + t_dec) * 1000 + extra_ms
                out = out_root / "preds" / method / ds / f"{sid}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), png)
            if (i + 1) % 500 == 0:
                print(f"{split}: {i + 1}/{len(items)} ({time.time() - t_split:.0f} sn)", flush=True)
        ds = split.split("_")[0]
        for method, t in times.items():
            write_times(out_root / "preds" / method / ds / "_times.csv", t)
        print(f"{split}: {len(items)} görüntü x {len(variants)} yöntem ({time.time() - t_split:.0f} sn)", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    p.add_argument("--limit", type=int)
    p.add_argument("--out-root", default=str(ROOT))
    p.add_argument("--mode", choices=("zs", "ft"), default="zs")
    p.add_argument("--seed", type=int)
    p.add_argument("--ft-dir")
    p.add_argument("--unet-ckpt")
    p.add_argument("--embed-root", default=str(sam_utils.EMBED_ROOT))
    p.add_argument("--val-limit", type=int)
    a = p.parse_args(argv)
    out_root = Path(a.out_root)
    sam = sam_utils.load_sam()
    device = next(sam.parameters()).device
    print(f"cihaz={device}", flush=True)
    if a.mode == "zs":
        variants = zero_shot_variants()
    else:
        unet, thr = None, None
        if a.unet_ckpt:
            unet = load_model(a.unet_ckpt, device)
            dec_all = load_decoder(sam, Path(a.ft_dir) / f"sam_ft_nall_s{a.seed}.pt")
            thr, means = select_threshold(sam, dec_all, unet, a.embed_root, limit=a.val_limit)
            print(f"otomatik kutu eşiği s{a.seed}: {thr} (val ortalama IoU {means})", flush=True)
            path = out_root / "results" / f"auto_threshold_s{a.seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"seed": a.seed, "threshold": thr, "val_mean_iou": means}, indent=2))
        variants = finetuned_variants(sam, a.seed, a.ft_dir, unet, thr)
    predict_splits(sam, variants, a.splits, out_root, a.limit)


if __name__ == "__main__":
    main()
