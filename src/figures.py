"""Rapor ve sunum grafikleri.

Örnek:
    python -m src.figures            # figures/ altına bütün grafikler

Girdi:  results/curves/<yöntem>_n<n>_s<seed>.csv  (epoch, train_loss, val_loss)
        results/per_image.csv                      (varsa, src.evaluate çıktısı)
Çıktı:  figures/curves_unet.png, figures/curves_sam_ft.png
        figures/label_efficiency_{Sm,IoU}.png, figures/prompt_quality_{Sm,IoU}.png
"""

import argparse
from pathlib import Path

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


DATASET_TITLES = {"cod10k": "COD10K", "camo": "CAMO", "nc4k": "NC4K", "duts": "DUTS (belirgin nesne)"}
METRIC_TITLES = {"Sm": "S-measure", "Em": "E-measure", "wFm": "ağırlıklı F-measure", "MAE": "MAE", "IoU": "IoU"}


def _seed_stats(df, base, dataset, metric):
    """Görüntü ortalaması her seed'de ayrı alınır; dönen değer seed'ler üzerinden (ortalama, std)."""
    part = df[(df["base"] == base) & (df["dataset"] == dataset)]
    if part.empty:
        return float("nan"), float("nan")
    per_seed = part.groupby("seed")[metric].mean()
    return float(per_seed.mean()), float(per_seed.std()) if len(per_seed) > 1 else 0.0


def _datasets(df):
    return [d for d in DATASET_TITLES if d in set(df["dataset"])]


def _save(fig, name, out_dir):
    out = Path(out_dir or ROOT / "figures") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_label_efficiency(df, metric="Sm", out_dir=None):
    """Etiketli görüntü sayısına karşı başarım: U-Net ve SAM ince ayar, aynı istemle sıfır-atış SAM yatay çizgi."""
    datasets = _datasets(df)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.4), sharey=False)
    series = {"unet": ("U-Net", SEED_COLORS[42]), "sam_ft": ("SAM ince ayar (%10 sapmalı kutu)", SEED_COLORS[0])}
    x = range(len(NS))
    for ax, ds in zip(axes, datasets):
        for key, (label, color) in series.items():
            st = [_seed_stats(df, f"{key}_n{n}", ds, metric) for n in NS]
            mean = [m for m, _ in st]
            std = [s for _, s in st]
            ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
            ax.fill_between(x, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                            color=color, alpha=0.15, linewidth=0)
        zs, _ = _seed_stats(df, "sam_zs_box_j10", ds, metric)
        ax.axhline(zs, color=TEXT2, linewidth=1.5, linestyle="--", label="SAM sıfır-atış (aynı istem)")
        ax.set_xticks(list(x), list(NS))
        ax.set_title(DATASET_TITLES[ds], color=TEXT, fontsize=10)
        ax.set_xlabel("etiketli eğitim görüntüsü (n)", color=TEXT2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel(METRIC_TITLES.get(metric, metric), color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.07), labelcolor=TEXT)
    fig.suptitle(f"Etiket sayısına karşı {METRIC_TITLES.get(metric, metric)} (3 seed ortalama ± std)",
                 color=TEXT, fontsize=11, y=1.14)
    return _save(fig, f"label_efficiency_{metric}.png", out_dir)


def plot_prompt_quality(df, metric="Sm", out_dir=None):
    """Sıfır-atış SAM: kutu sapmasına ve nokta sayısına karşı başarım, veri seti başına bir çizgi."""
    datasets = _datasets(df)
    colors = dict(zip(DATASET_TITLES, ("#257de0", "#f47230", "#00b894", "#f2a600")))
    fig, (ax_b, ax_p) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    box = [("sam_zs_box", "0"), ("sam_zs_box_j5", "5"), ("sam_zs_box_j10", "10"), ("sam_zs_box_j20", "20")]
    pts = [("sam_zs_pt1", "1"), ("sam_zs_pt3", "3"), ("sam_zs_pt5", "5")]
    for ax, variants, xlabel in ((ax_b, box, "kutu sapması (% kutu boyu, köşe başına)"),
                                 (ax_p, pts, "pozitif nokta sayısı")):
        x = range(len(variants))
        for ds in datasets:
            st = [_seed_stats(df, b, ds, metric) for b, _ in variants]
            mean = [m for m, _ in st]
            ax.errorbar(x, mean, yerr=[s for _, s in st], color=colors[ds], linewidth=2, marker="o",
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5, capsize=3,
                        label=DATASET_TITLES[ds])
        ax.set_xticks(list(x), [lab for _, lab in variants])
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
        _style(ax)
    ax_b.set_title("kutu istemi (0 = GT kutusu)", color=TEXT, fontsize=10)
    ax_p.set_title("nokta istemi", color=TEXT, fontsize=10)
    ax_b.set_ylabel(METRIC_TITLES.get(metric, metric), color=TEXT2, fontsize=9)
    handles, labels = ax_b.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.07), labelcolor=TEXT)
    fig.suptitle(f"Sıfır-atış SAM: istem kalitesine karşı {METRIC_TITLES.get(metric, metric)} (3 seed ortalama ± std)",
                 color=TEXT, fontsize=11, y=1.14)
    return _save(fig, f"prompt_quality_{metric}.png", out_dir)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(ROOT / "results" / "per_image.csv"))
    a = p.parse_args(argv)
    # Agg sadece CLI'da: import sırasında zorlanırsa notebook'ta inline grafikler kayboluyor.
    plt.switch_backend("Agg")
    for model in MODELS:
        print(plot_curves(model))
    if Path(a.csv).exists():
        from src.stats import load
        df = load(a.csv)
        for metric in ("Sm", "IoU"):
            print(plot_label_efficiency(df, metric))
            print(plot_prompt_quality(df, metric))


if __name__ == "__main__":
    main()
