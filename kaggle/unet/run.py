import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

SEED = 42
NS = ["all", "500", "250", "100", "50"]
EXTRA_ARGS = []

REPO = "https://github.com/ssevban/computer-vision-project-fall26.git"
WORK = Path("/kaggle/working")
CODE = WORK / "code"
OUT = WORK / "out"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_data_root():
    # Kaggle'ın dataset bağlama yolu sabit varsayılmıyor, veri klasörü aranarak bulunuyor.
    for p in sorted(Path("/kaggle/input").glob("**/cod10k/train/Imgs")):
        return p.parents[2]
    raise FileNotFoundError("cod10k/train/Imgs /kaggle/input altında bulunamadı")


def pack(method):
    # Kaggle çıktısında on binlerce küçük PNG yerine yöntem başına tek arşiv saklanır.
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT / f"{method}_preds.tar", "w") as tar:
        for root in ("preds", "preds_val"):
            d = CODE / root / method
            if d.exists():
                tar.add(d, arcname=f"{root}/{method}")
                shutil.rmtree(d)
    for src in (CODE / "checkpoints" / f"{method}.pt", CODE / "results" / "curves" / f"{method}.csv"):
        if src.exists():
            shutil.copy2(src, OUT / src.name)


def main():
    if not CODE.exists():
        sh(["git", "clone", "--depth", "1", REPO, str(CODE)])
    sh(["git", "-C", str(CODE), "log", "--oneline", "-1"])
    sh([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"])

    # Kaggle'da stdout tty değil; tamponlu çıktı log zaman damgalarını bozuyor.
    env = dict(os.environ, COD_DATA_ROOT=str(find_data_root()), PYTHONUNBUFFERED="1")
    print("COD_DATA_ROOT =", env["COD_DATA_ROOT"], flush=True)
    sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

    for n in NS:
        method = f"unet_n{n}_s{SEED}"
        sh([sys.executable, "-m", "src.train_unet", "--n", n, "--seed", str(SEED), "--num-workers", "4", *EXTRA_ARGS],
           cwd=CODE, env=env)
        pack(method)


if __name__ == "__main__":
    main()
