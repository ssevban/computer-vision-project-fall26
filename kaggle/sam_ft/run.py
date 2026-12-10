import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

SEED = 42
EXTRA_ARGS = []

BRANCH = "sevban/sam"
REPO = "https://github.com/ssevban/computer-vision-project-fall26.git"
CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
WORK = Path("/kaggle/working")
# Clone, checkpoint ve açık PNG'ler çıktıya girmesin diye /kaggle/working dışında tutulur.
CODE = Path("/tmp/cod/code")
CKPT = Path("/tmp/cod/sam_vit_b_01ec64.pth")
PRED_ROOT = Path("/tmp/cod/pred")
OUT = WORK / "out"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_one(pattern, what):
    # Kaggle'ın dataset/kernel bağlama yolu sabit varsayılmıyor, aranarak bulunuyor.
    for p in sorted(Path("/kaggle/input").glob(pattern)):
        return p
    raise FileNotFoundError(f"{what} /kaggle/input altında bulunamadı ({pattern})")


def main():
    if not CODE.exists():
        sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(CODE)])
    sh(["git", "-C", str(CODE), "log", "--oneline", "-1"])
    sh([sys.executable, "-m", "pip", "install", "-q", "segment-anything", "segmentation-models-pytorch"])
    if not CKPT.exists():
        sh(["wget", "-q", "-O", str(CKPT), CKPT_URL])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    data_root = find_one("**/cod10k/train/Imgs", "veri").parents[2]
    embed_root = find_one("**/cod10k_ids.txt", "embedding").parent
    ft_dir = find_one(f"**/sam_ft_nall_s{SEED}.pt", "ince ayarlı decoder").parent
    unet_ckpt = find_one(f"**/unet_nall_s{SEED}.pt", "U-Net checkpoint")
    # Kaggle'da stdout tty değil; tamponlu çıktı log zaman damgalarını bozuyor.
    env = dict(os.environ, COD_DATA_ROOT=str(data_root), SAM_CHECKPOINT=str(CKPT), PYTHONUNBUFFERED="1")
    print(f"data={data_root} embed={embed_root} ft={ft_dir} unet={unet_ckpt}", flush=True)
    sh([sys.executable, "-m", "src.predict_sam", "--mode", "ft", "--seed", str(SEED), "--ft-dir", str(ft_dir),
        "--unet-ckpt", str(unet_ckpt), "--embed-root", str(embed_root), "--out-root", str(PRED_ROOT), *EXTRA_ARGS],
       cwd=CODE, env=env)

    # On binlerce küçük PNG yerine yöntem başına tek arşiv saklanır.
    OUT.mkdir(exist_ok=True)
    shutil.copy2(PRED_ROOT / "results" / f"auto_threshold_s{SEED}.json", OUT)
    for d in sorted((PRED_ROOT / "preds").iterdir()):
        with tarfile.open(OUT / f"{d.name}_preds.tar", "w") as tar:
            tar.add(d, arcname=f"preds/{d.name}")
        shutil.rmtree(d)
        print("arşivlendi:", d.name, flush=True)


if __name__ == "__main__":
    main()
