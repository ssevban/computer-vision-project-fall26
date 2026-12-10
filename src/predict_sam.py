"""SAM ile test kümelerinde tahmin üretimi: her görüntü bir kez kodlanır, tüm istem varyantları aynı embedding'i kullanır.

Örnekler:
    python -m src.predict_sam                                   # sıfır-atış 19 varyant, 4 test kümesi
    python -m src.predict_sam --splits camo_test --limit 5

Çıktı:  preds/<yöntem>/<veri>/<id>.png ve _times.csv (time_ms = görüntü kodlama + istem + kod çözme)
Yöntemler: sam_zs_box, sam_zs_box_j<5|10|20>_s<tohum>, sam_zs_pt<1|3|5>_s<tohum>
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import torch

from src import data, prompts, sam_utils
from src.train_unet import split_items

ROOT = Path(__file__).resolve().parents[1]
TEST_SPLITS = ("cod10k_test", "camo_test", "nc4k_test", "duts_test")
SEEDS = data.LABEL_SEEDS


def zero_shot_variants():
    variants = {"sam_zs_box": lambda m, sid: {"box": prompts.mask_box(m)}}
    for seed in SEEDS:
        for frac in prompts.BOX_JITTERS:
            variants[f"sam_zs_box_j{round(frac * 100)}_s{seed}"] = (
                lambda m, sid, f=frac, s=seed:
                {"box": prompts.jitter_box(prompts.mask_box(m), f, prompts.image_rng(s, sid, "box"), m.shape)})
        for k in prompts.POINT_COUNTS:
            variants[f"sam_zs_pt{k}_s{seed}"] = (
                lambda m, sid, k=k, s=seed:
                {"points": prompts.sample_points(m, k, prompts.image_rng(s, sid, f"pt{k}")), "multimask": k == 1})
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
                kw = make_prompt(sample["mask"], sid)
                t0 = time.perf_counter()
                logits = sam_utils.predict(sam, emb, size, **kw)
                png = sam_utils.prob_png(logits)
                t_dec = time.perf_counter() - t0
                if i >= warmup:
                    times[method][sid] = (t_embed + t_dec) * 1000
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
    a = p.parse_args(argv)
    sam = sam_utils.load_sam()
    print(f"cihaz={next(sam.parameters()).device}", flush=True)
    predict_splits(sam, zero_shot_variants(), a.splits, Path(a.out_root), a.limit)


if __name__ == "__main__":
    main()
