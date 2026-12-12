"""SAM maske kod çözücüsü ince ayarı; görüntü ve istem kodlayıcıları donuk, embedding'ler önceden çıkarılmış.

Örnekler:
    python -m src.train_sam_decoder --n all --seed 42 --embed-root embeddings
    python -m src.train_sam_decoder --n 50 --seed 0 --embed-root /kaggle/input/.../embeddings

Girdi:  <embed-root>/<veri>.npy (N x 256 x 64 x 64 float16) ve <veri>_ids.txt (satır sırası)
Çıktı:  checkpoints/sam_ft_n<n>_s<tohum>.pt        sadece mask_decoder ağırlıkları, en düşük doğrulama kaybında
        results/curves/sam_ft_n<n>_s<tohum>.csv    epoch, train_loss, val_loss
"""

import argparse
import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src import data, prompts, sam_utils
from src.train_unet import split_items
from src.unet import DiceBCELoss

ROOT = Path(__file__).resolve().parents[1]
LOW_RES = 256
VAL_PROMPT_SEED = 0


@dataclass
class Config:
    n: str = "all"
    seed: int = 42
    epochs: int = 50
    lr: float = 1e-4
    batch_size: int = 8
    patience: int = 10
    num_workers: int = 2
    embed_root: Path = field(default_factory=lambda: sam_utils.EMBED_ROOT)
    out_root: Path = field(default_factory=lambda: ROOT)

    @property
    def train_split(self):
        return "train" if self.n == "all" else f"train_n{self.n}_s{self.seed}"

    @property
    def method(self):
        return f"sam_ft_n{self.n}_s{self.seed}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def low_res_target(mask):
    ih, iw = sam_utils.input_size(mask.shape)
    h, w = round(ih * LOW_RES / sam_utils.IMG_SIZE), round(iw * LOW_RES / sam_utils.IMG_SIZE)
    small = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
    # SAM görüntüyü sağdan ve alttan doldurur; hedef aynı çerçeveye yerleştirilir.
    out = np.zeros((LOW_RES, LOW_RES), np.float32)
    out[:h, :w] = small
    return out


class EmbeddingStore:
    def __init__(self, root):
        self.root = Path(root)
        self.index = {}
        self.arrays = {}

    def _open(self, ds):
        if ds not in self.arrays:
            ids = (self.root / f"{ds}_ids.txt").read_text().split()
            self.index[ds] = {sid: i for i, sid in enumerate(ids)}
            self.arrays[ds] = np.load(self.root / f"{ds}.npy", mmap_mode="r")
        return self.arrays[ds], self.index[ds]

    def get(self, ds, sid):
        arr, index = self._open(ds)
        return np.asarray(arr[index[sid]], dtype=np.float32)


class DecoderDataset:
    def __init__(self, items, embed_root, train):
        self.items = items
        self.store = EmbeddingStore(embed_root)
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ds, sid = self.items[i]
        mask = data.load_mask(ds, sid)
        box = prompts.mask_box(mask)
        # Eğitimde her epoch yeni sapma çekilir; doğrulamada sabit sapma ki epoch'lar arası kayıp karşılaştırılabilsin.
        rng = np.random.default_rng(np.random.randint(2**31)) if self.train \
            else prompts.image_rng(VAL_PROMPT_SEED, sid, "trainbox")
        box = prompts.jitter_box(box, prompts.TRAIN_BOX_JITTER, rng, mask.shape)
        return torch.from_numpy(self.store.get(ds, sid)), torch.from_numpy(low_res_target(mask))[None], box, mask.shape


def _collate(batch):
    embs, targets, boxes, sizes = zip(*batch)
    return torch.stack(embs), torch.stack(targets), list(boxes), list(sizes)


def _loader(items, cfg, train):
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    return DataLoader(
        DecoderDataset(items, cfg.embed_root, train),
        batch_size=cfg.batch_size,
        shuffle=train,
        num_workers=cfg.num_workers,
        worker_init_fn=_worker_init,
        generator=g,
        collate_fn=_collate,
        pin_memory=torch.cuda.is_available(),
    )


def _run_epoch(sam, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    sam.mask_decoder.train(train)
    total, count = 0.0, 0
    for embs, targets, boxes, sizes in loader:
        embs, targets = embs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        logits = []
        # SAM mask_decoder tek görüntü için yazılmış (repeat_interleave), görüntüler tek tek geçirilir.
        for j in range(embs.shape[0]):
            with torch.no_grad():
                sparse, dense = sam_utils.encode_prompts(sam, sizes[j], box=boxes[j])
            with torch.set_grad_enabled(train):
                logits.append(sam_utils.decode_low_res(sam, embs[j:j + 1], sparse, dense))
        with torch.set_grad_enabled(train):
            loss = loss_fn(torch.cat(logits), targets)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += loss.item() * embs.shape[0]
        count += embs.shape[0]
    return total / max(count, 1)


def run(cfg, device=None):
    device = device or sam_utils.default_device()
    set_seed(cfg.seed)
    train_items = split_items(data, cfg.train_split)
    val_items = split_items(data, "val")
    print(f"[{cfg.method}] train={len(train_items)} val={len(val_items)} cihaz={device}", flush=True)

    sam = sam_utils.load_sam(device=device)
    for p in sam.parameters():
        p.requires_grad_(False)
    for p in sam.mask_decoder.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(sam.mask_decoder.parameters(), lr=cfg.lr)
    loss_fn = DiceBCELoss()
    train_loader = _loader(train_items, cfg, train=True)
    val_loader = _loader(val_items, cfg, train=False)

    ckpt_path = cfg.out_root / "checkpoints" / f"{cfg.method}.pt"
    curve_path = cfg.out_root / "results" / "curves" / f"{cfg.method}.csv"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        va0 = _run_epoch(sam, val_loader, loss_fn, device)
    print(f"[{cfg.method}] epoch   0 val={va0:.4f} (sıfır-atış)", flush=True)
    best, best_epoch, history = va0, 0, [(0, "", va0)]
    torch.save({"mask_decoder": sam.mask_decoder.state_dict(), "epoch": 0, "val_loss": va0}, ckpt_path)
    for epoch in range(1, cfg.epochs + 1):
        tr = _run_epoch(sam, train_loader, loss_fn, device, optimizer)
        with torch.no_grad():
            va = _run_epoch(sam, val_loader, loss_fn, device)
        history.append((epoch, tr, va))
        improved = va < best
        if improved:
            best, best_epoch = va, epoch
            torch.save({"mask_decoder": sam.mask_decoder.state_dict(), "epoch": epoch, "val_loss": va}, ckpt_path)
        print(f"[{cfg.method}] epoch {epoch:3d} train={tr:.4f} val={va:.4f}{' *' if improved else ''}", flush=True)
        if epoch - best_epoch >= cfg.patience:
            print(f"[{cfg.method}] {cfg.patience} epoch iyileşme yok, durduruluyor", flush=True)
            break

    with open(curve_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(history)
    print(f"[{cfg.method}] en iyi epoch {best_epoch}, val={best:.4f}", flush=True)
    return ckpt_path


def load_finetuned(ckpt_path, device=None):
    sam = sam_utils.load_sam(device=device)
    state = torch.load(ckpt_path, map_location=next(sam.parameters()).device, weights_only=False)
    sam.mask_decoder.load_state_dict(state["mask_decoder"])
    return sam.eval()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--embed-root", default=str(sam_utils.EMBED_ROOT))
    a = p.parse_args(argv)
    return Config(n=a.n, seed=a.seed, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, patience=a.patience,
                  num_workers=a.num_workers, embed_root=Path(a.embed_root))


if __name__ == "__main__":
    run(parse_args())
