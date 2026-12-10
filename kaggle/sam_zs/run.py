import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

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


def find_data_root():
    # Kaggle'ın dataset bağlama yolu sabit varsayılmıyor, veri klasörü aranarak bulunuyor.
    for p in sorted(Path("/kaggle/input").glob("**/cod10k/train/Imgs")):
        return p.parents[2]
    raise FileNotFoundError("cod10k/train/Imgs /kaggle/input altında bulunamadı")


def main():
    if not CODE.exists():
        sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(CODE)])
    sh(["git", "-C", str(CODE), "log", "--oneline", "-1"])
    sh([sys.executable, "-m", "pip", "install", "-q", "segment-anything", "segmentation-models-pytorch"])
    if not CKPT.exists():
        sh(["wget", "-q", "-O", str(CKPT), CKPT_URL])
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    data_root = find_data_root()
    # Kaggle'da stdout tty değil; tamponlu çıktı log zaman damgalarını bozuyor.
    env = dict(os.environ, COD_DATA_ROOT=str(data_root), SAM_CHECKPOINT=str(CKPT), PYTHONUNBUFFERED="1")
    print("COD_DATA_ROOT =", data_root, flush=True)
    sh([sys.executable, "-m", "src.predict_sam", "--out-root", str(PRED_ROOT), *EXTRA_ARGS], cwd=CODE, env=env)

    # On binlerce küçük PNG yerine yöntem başına tek arşiv saklanır.
    OUT.mkdir(exist_ok=True)
    for d in sorted((PRED_ROOT / "preds").iterdir()):
        with tarfile.open(OUT / f"{d.name}_preds.tar", "w") as tar:
            tar.add(d, arcname=f"preds/{d.name}")
        shutil.rmtree(d)
        print("arşivlendi:", d.name, flush=True)


if __name__ == "__main__":
    main()
