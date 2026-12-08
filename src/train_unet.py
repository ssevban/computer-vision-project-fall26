"""U-Net eğitimi ve test kümelerinde tahmin üretimi.

Örnekler:
    python -m src.train_unet --n all --seed 42
    python -m src.train_unet --n 50 --seed 0 --epochs 100
    python -m src.train_unet --n all --seed 42 --predict-only

Çıktılar:
    checkpoints/unet_n<n>_s<tohum>.pt          en düşük doğrulama kaybındaki ağırlıklar
    results/curves/unet_n<n>_s<tohum>.csv      epoch başına eğitim ve doğrulama kaybı
    preds/unet_n<n>_s<tohum>/<veri>/<id>.png   orijinal çözünürlükte 0-255 olasılık haritası
    preds/unet_n<n>_s<tohum>/<veri>/_times.csv id, time_ms
    preds_val/unet_n<n>_s<tohum>/<veri>/...    doğrulama kümesi tahminleri (otomatik kutu eşiği için)

Veri `src.data` üzerinden okunur ve şu fonksiyonlar beklenir:
    read_split(name) -> list[str]
    load_sample(dataset, id) -> {"image": HxWx3 uint8, "mask": HxW uint8, "id": str}
    unet_transform(sample) -> (3xSxS float tensör, ImageNet normalize; 1xSxS veya SxS {0,1} maske)
Split satırı "<veri>/<id>" biçimindeyse veri adı oradan, değilse split adının ilk parçasından alınır
(ör. "cod10k_test" -> "cod10k").
"""

import argparse
import csv
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.unet import DiceBCELoss, build_unet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SPLITS = ("val", "cod10k_test", "camo_test", "nc4k_test", "duts_test")


@dataclass
class Config:
    n: str = "all"
    seed: int = 42
    epochs: int = 50
    lr: float = 1e-4
    batch_size: int = 8
    patience: int = 10
    num_workers: int = 2
    train_split: str = ""
    val_split: str = "val"
    test_splits: tuple = DEFAULT_TEST_SPLITS
    predict_only: bool = False
    skip_predict: bool = False
    out_root: Path = field(default_factory=lambda: ROOT)

    def __post_init__(self):
        if not self.train_split:
            self.train_split = "train" if self.n == "all" else f"train_n{self.n}_s{self.seed}"

    @property
    def method(self):
        return f"unet_n{self.n}_s{self.seed}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def split_items(data_api, split):
    """Split dosyasını [(veri, id), ...] listesine çevirir."""
    default_ds = split.split("_")[0]
    items = []
    for line in data_api.read_split(split):
        line = line.strip()
        if not line:
            continue
        ds, sid = line.split("/", 1) if "/" in line else (default_ds, line)
        items.append((ds, sid))
    return items


def _to_tensors(x, y):
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    if y.ndim == 2:
        y = y.unsqueeze(0)
    return x, y


class SegDataset(Dataset):
    def __init__(self, items, data_api):
        self.items = items
        self.data = data_api

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ds, sid = self.items[i]
        sample = self.data.load_sample(ds, sid)
        return _to_tensors(*self.data.unet_transform(sample))


def _loader(items, data_api, cfg, shuffle):
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    return DataLoader(
        SegDataset(items, data_api),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        worker_init_fn=_worker_init,
        generator=g,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def _run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total, count = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * x.size(0)
            count += x.size(0)
    return total / max(count, 1)


def train(cfg, data_api, device):
    set_seed(cfg.seed)
    train_items = split_items(data_api, cfg.train_split)
    val_items = split_items(data_api, cfg.val_split)
    print(f"[{cfg.method}] train={len(train_items)} val={len(val_items)} cihaz={device}")

    model = build_unet().to(device)
    loss_fn = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    train_loader = _loader(train_items, data_api, cfg, shuffle=True)
    val_loader = _loader(val_items, data_api, cfg, shuffle=False)

    ckpt_path = cfg.out_root / "checkpoints" / f"{cfg.method}.pt"
    curve_path = cfg.out_root / "results" / "curves" / f"{cfg.method}.csv"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    best, best_epoch, history = float("inf"), -1, []
    for epoch in range(1, cfg.epochs + 1):
        tr = _run_epoch(model, train_loader, loss_fn, device, optimizer, scaler)
        va = _run_epoch(model, val_loader, loss_fn, device)
        history.append((epoch, tr, va))
        improved = va < best
        if improved:
            best, best_epoch = va, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": va, "config": vars(cfg)}, ckpt_path)
        print(f"[{cfg.method}] epoch {epoch:3d} train={tr:.4f} val={va:.4f}{' *' if improved else ''}")
        if epoch - best_epoch >= cfg.patience:
            print(f"[{cfg.method}] {cfg.patience} epoch iyileşme yok, durduruluyor")
            break

    with open(curve_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(history)
    print(f"[{cfg.method}] en iyi epoch {best_epoch}, val={best:.4f}")
    return ckpt_path


def load_model(ckpt_path, device):
    model = build_unet(encoder_weights=None).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def predict(cfg, data_api, device, model, warmup=3):
    for split in cfg.test_splits:
        try:
            items = split_items(data_api, split)
        except FileNotFoundError:
            print(f"[{cfg.method}] {split} bulunamadı, atlanıyor")
            continue
        # evaluate.py preds/ altındaki her PNG'yi test sonucu sayar; val tahminleri oraya düşmemeli.
        root = "preds_val" if split == cfg.val_split else "preds"
        times = {}
        for i, (ds, sid) in enumerate(items):
            sample = data_api.load_sample(ds, sid)
            h, w = sample["image"].shape[:2]
            x, _ = _to_tensors(*data_api.unet_transform(sample))
            x = x.unsqueeze(0).to(device)

            _sync(device)
            t0 = time.perf_counter()
            logits = model(x)
            prob = torch.sigmoid(F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False))
            _sync(device)
            elapsed = (time.perf_counter() - t0) * 1000
            ds_times = times.setdefault(ds, {})
            if i >= warmup:
                ds_times[sid] = elapsed

            out = cfg.out_root / root / cfg.method / ds / f"{sid}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            png = (prob[0, 0].cpu().numpy() * 255).round().astype(np.uint8)
            cv2.imwrite(str(out), png)
        for ds, ds_times in times.items():
            write_times(cfg.out_root / root / cfg.method / ds / "_times.csv", ds_times)
        print(f"[{cfg.method}] {split}: {len(items)} tahmin yazıldı ({root}/)")


def write_times(path, times):
    """İlk birkaç ısınma görüntüsü ölçülmez, onların time_ms'i boş kalır."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "time_ms"])
        for sid, ms in times.items():
            w.writerow([sid, f"{ms:.3f}"])


def run(cfg, data_api=None):
    if data_api is None:
        from src import data as data_api
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = cfg.out_root / "checkpoints" / f"{cfg.method}.pt"
    if not cfg.predict_only:
        ckpt = train(cfg, data_api, device)
    if not cfg.skip_predict:
        set_seed(cfg.seed)
        predict(cfg, data_api, device, load_model(ckpt, device))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", default="all", help="etiketli görüntü sayısı: 50, 100, 250, 500 veya all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--train-split", default="")
    p.add_argument("--val-split", default="val")
    p.add_argument("--test-splits", nargs="+", default=list(DEFAULT_TEST_SPLITS))
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--skip-predict", action="store_true")
    a = p.parse_args(argv)
    return Config(
        n=a.n, seed=a.seed, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, patience=a.patience,
        num_workers=a.num_workers, train_split=a.train_split, val_split=a.val_split,
        test_splits=tuple(a.test_splits), predict_only=a.predict_only, skip_predict=a.skip_predict,
    )


if __name__ == "__main__":
    run(parse_args())
