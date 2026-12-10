import os
import subprocess
import sys
import time
from pathlib import Path

BRANCH = "sevban/sam"
REPO = "https://github.com/ssevban/computer-vision-project-fall26.git"
CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
WORK = Path("/kaggle/working")
# Clone ve checkpoint çıktıya girmesin diye /kaggle/working dışında tutulur.
CODE = Path("/tmp/cod/code")
CKPT = Path("/tmp/cod/sam_vit_b_01ec64.pth")
OUT = WORK / "embeddings"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_data_root():
    # Kaggle'ın dataset bağlama yolu sabit varsayılmıyor, veri klasörü aranarak bulunuyor.
    for p in sorted(Path("/kaggle/input").glob("**/cod10k/train/Imgs")):
        return p.parents[2]
    raise FileNotFoundError("cod10k/train/Imgs /kaggle/input altında bulunamadı")


class Images:
    def __init__(self, ds, ids):
        self.ds, self.ids = ds, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from src import data
        return data.load_sample(self.ds, self.ids[i])["image"]


def embed_all(out_dir, limit=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from src import data, sam_utils

    lines = data.read_split("train") + data.read_split("val")
    by_ds = {}
    for line in lines:
        ds, sid = line.split("/", 1)
        by_ds.setdefault(ds, []).append(sid)

    sam = sam_utils.load_sam(os.environ.get("SAM_CHECKPOINT", sam_utils.CHECKPOINT))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, ids in sorted(by_ds.items()):
        ids = sorted(ids)[:limit]
        # Binlerce küçük .npy yerine veri seti başına tek dizi: Kaggle çıktısı çok dosyada kopuyordu.
        arr = np.lib.format.open_memmap(out_dir / f"{ds}.npy", mode="w+", dtype=np.float16, shape=(len(ids), 256, 64, 64))
        (out_dir / f"{ds}_ids.txt").write_text("\n".join(ids) + "\n")
        loader = DataLoader(Images(ds, ids), batch_size=None, num_workers=4)
        t0 = time.time()
        for i, image in enumerate(loader):
            emb = sam_utils.embed(sam, image.numpy())
            if not torch.isfinite(emb).all():
                raise RuntimeError(f"{ds}/{ids[i]}: embedding sonlu değil")
            arr[i] = emb[0].cpu().numpy().astype(np.float16)
            if (i + 1) % 500 == 0:
                print(f"{ds}: {i + 1}/{len(ids)} ({time.time() - t0:.0f} sn)", flush=True)
        arr.flush()
        del arr
        print(f"{ds}: {len(ids)} embedding yazıldı ({time.time() - t0:.0f} sn)", flush=True)


def main():
    if not CODE.exists():
        sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(CODE)])
    sh(["git", "-C", str(CODE), "log", "--oneline", "-1"])
    sh([sys.executable, "-m", "pip", "install", "-q", "segment-anything"])
    if not CKPT.exists():
        sh(["wget", "-q", "-O", str(CKPT), CKPT_URL])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    os.environ["COD_DATA_ROOT"] = str(find_data_root())
    os.environ["SAM_CHECKPOINT"] = str(CKPT)
    print("COD_DATA_ROOT =", os.environ["COD_DATA_ROOT"], flush=True)
    sys.path.insert(0, str(CODE))
    embed_all(OUT)


if __name__ == "__main__":
    main()
