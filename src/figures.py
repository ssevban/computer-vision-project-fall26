"""Rapor ve sunum grafikleri.

Örnek:
    python -m src.figures            # figures/ altına bütün grafikler

Girdi:  results/curves/<yöntem>_n<n>_s<seed>.csv  (epoch, train_loss, val_loss)
Çıktı:  figures/curves_unet.png, figures/curves_sam_ft.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NS = ("50", "100", "250", "500", "all")
SEEDS = (42, 0, 1)
SEED_COLORS = {42: "#257de0", 0: "#f47230", 1: "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {
    "unet": ("U-Net (ResNet-34): eğitim eğrileri", "352x352"),
    "sam_ft": ("SAM mask decoder ince ayarı: eğitim eğrileri (epoch 0 = sıfır-atış SAM)", "256x256"),
}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curves(model, curves_dir=None, out=None):
    curves_dir = Path(curves_dir or ROOT / "results" / "curves")
    title, res = MODELS[model]
    fig, axes = plt.subplots(1, len(NS), figsize=(14, 3.2), sharey=True)
    for ax, n in zip(axes, NS):
        for seed in SEEDS:
            df = pd.read_csv(curves_dir / f"{model}_n{n}_s{seed}.csv")
            c = SEED_COLORS[seed]
            tr = df.dropna(subset=["train_loss"])
            ax.plot(tr["epoch"], tr["train_loss"], color=c, linewidth=1.2, linestyle="--", alpha=0.8)
            ax.plot(df["epoch"], df["val_loss"], color=c, linewidth=2)
            best = df.loc[df["val_loss"].idxmin()]
            ax.plot(best["epoch"], best["val_loss"], "o", color=c, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.set_title(f"n = {n}", color=TEXT, fontsize=10)
        ax.set_xlabel("epoch", color=TEXT2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel(f"Dice+BCE kaybı ({res})", color=TEXT2, fontsize=9)
    handles = [plt.Line2D([], [], color=SEED_COLORS[s], linewidth=2, label=f"seed {s}") for s in SEEDS]
    handles += [plt.Line2D([], [], color=TEXT2, linewidth=2, label="val"),
                plt.Line2D([], [], color=TEXT2, linewidth=1.2, linestyle="--", label="train"),
                plt.Line2D([], [], color=TEXT2, marker="o", linestyle="", markersize=6, label="en iyi val (seçilen model)")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, fontsize=11, y=1.1)
    fig.tight_layout()
    out = Path(out or ROOT / "figures" / f"curves_{model}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    for model in MODELS:
        print(plot_curves(model))


if __name__ == "__main__":
    main()
