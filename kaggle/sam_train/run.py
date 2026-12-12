import os
import shutil
import subprocess
import sys
from pathlib import Path

SEED = 42
NS = ["all", "500", "250", "100", "50"]
EXTRA_ARGS = []

BRANCH = "sevban/sam"
REPO = "https://github.com/ssevban/computer-vision-project-fall26.git"
CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
WORK = Path("/kaggle/working")
# Clone ve checkpoint çıktıya girmesin diye /kaggle/working dışında tutulur.
CODE = Path("/tmp/cod/code")
CKPT = Path("/tmp/cod/sam_vit_b_01ec64.pth")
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
    # Kaggle'da stdout tty değil; tamponlu çıktı log zaman damgalarını bozuyor.
    env = dict(os.environ, COD_DATA_ROOT=str(data_root), SAM_CHECKPOINT=str(CKPT), PYTHONUNBUFFERED="1")
    print("COD_DATA_ROOT =", data_root, "| embed_root =", embed_root, flush=True)

    OUT.mkdir(exist_ok=True)
    for n in NS:
        method = f"sam_ft_n{n}_s{SEED}"
        sh([sys.executable, "-m", "src.train_sam_decoder", "--n", n, "--seed", str(SEED), "--num-workers", "4",
            "--embed-root", str(embed_root), *EXTRA_ARGS], cwd=CODE, env=env)
        for src in (CODE / "checkpoints" / f"{method}.pt", CODE / "results" / "curves" / f"{method}.csv"):
            shutil.copy2(src, OUT / src.name)


if __name__ == "__main__":
    main()
