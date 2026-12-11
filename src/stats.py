"""Görüntü bazlı sonuçlardan özet tablolar ve anlamlılık testleri.

Örnek:
    python -m src.stats --pairs unet_nall:sam_ft_nall sam_zs_box:sam_ft_nall

Girdi:  results/per_image.csv
Çıktı:  results/summary.csv            yöntem x veri: her metrik için tohumlar üzerinden ortalama ve std
        results/summary.md             aynı tablo "ortalama ± std" biçiminde, veri başına bir tablo
        results/wilcoxon.csv           eşleştirilmiş Wilcoxon testleri, Holm düzeltmeli
        results/cod10k_superclass.csv  COD10K üst sınıflarına göre kırılım

Yöntemler "taban ad" üzerinden gruplanır: unet_n50_s42, unet_n50_s0, unet_n50_s1 -> unet_n50.
Özet: önce her tohumda görüntü ortalaması alınır, sonra tohumlar üzerinden ortalama ± std (ddof=1).
Wilcoxon: her görüntü için tohum ortalaması alınır, iki yöntem ortak görüntülerde eşleştirilir.
Holm düzeltmesi her metrik için ayrı uygulanır; aile o metrikteki tüm (çift, veri) testleridir.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.metrics import METRIC_NAMES

ROOT = Path(__file__).resolve().parents[1]
LOWER_IS_BETTER = {"MAE", "time_ms"}
SUPERCLASS_TR = {"Aquatic": "suda", "Terrestrial": "karada", "Flying": "havada", "Amphibian": "amfibi", "Other": "diğer"}
_SUPER_RE = re.compile(r"COD10K-CAM-\d+-([A-Za-z]+)-")


def base_method(name):
    return re.sub(r"_s\d+$", "", name)


def load(path=None):
    df = pd.read_csv(path or ROOT / "results" / "per_image.csv",
                     dtype={"id": str, "seed": str, "n_labels": str}, keep_default_na=False)
    df["time_ms"] = pd.to_numeric(df["time_ms"], errors="coerce")
    df["base"] = df["method"].map(base_method)
    return df


def summary(df, metrics=METRIC_NAMES + ("time_ms",), by=("base", "dataset")):
    by = list(by)
    per_seed = df.groupby(by + ["seed"])[list(metrics)].mean()
    agg = per_seed.groupby(level=by).agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = per_seed.groupby(level=by).size()
    agg["n_images"] = df.groupby(by)["id"].nunique()
    return agg.reset_index()


def format_markdown(summ, metrics=METRIC_NAMES, digits=3):
    """Her veri için bir markdown tablo, hücreler "ortalama ± std"."""
    out = []
    for ds, part in summ.groupby("dataset"):
        out.append(f"### {ds}\n")
        out.append("| Yöntem | " + " | ".join(metrics) + " |")
        out.append("|---" * (len(metrics) + 1) + "|")
        for _, r in part.sort_values("base").iterrows():
            cells = []
            for m in metrics:
                mean, std = r[f"{m}_mean"], r[f"{m}_std"]
                cells.append(f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}"))
            out.append(f"| {r['base']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def holm(pvals):
    """Holm-Bonferroni düzeltmeli p değerleri (girdi sırasında)."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def paired_values(df, a, b, dataset, metric):
    """İki taban yöntemin ortak görüntülerdeki tohum ortalamalı değerleri."""
    part = df[(df["dataset"] == dataset) & df["base"].isin([a, b])]
    wide = part.groupby(["id", "base"])[metric].mean().unstack("base")
    if a not in wide or b not in wide:
        return None
    wide = wide[[a, b]].dropna()
    return wide[a].to_numpy(), wide[b].to_numpy()


def wilcoxon_table(df, pairs, metrics=METRIC_NAMES, datasets=None, alpha=0.05):
    datasets = datasets or sorted(df["dataset"].unique())
    rows = []
    for metric in metrics:
        for a, b in pairs:
            for ds in datasets:
                vals = paired_values(df, a, b, ds, metric)
                if vals is None or len(vals[0]) == 0:
                    continue
                x, y = vals
                diff = x - y
                if np.allclose(diff, 0):
                    stat, p = np.nan, 1.0
                else:
                    res = wilcoxon(x, y)
                    stat, p = float(res.statistic), float(res.pvalue)
                med = float(np.median(diff))
                better = "" if med == 0 else (a if (med < 0) == (metric in LOWER_IS_BETTER) else b)
                rows.append({"metric": metric, "dataset": ds, "a": a, "b": b, "n": len(x),
                             "mean_a": x.mean(), "mean_b": y.mean(), "median_diff": med,
                             "better": better, "statistic": stat, "p": p})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for metric, idx in out.groupby("metric").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"])
    out["significant"] = out["p_holm"] < alpha
    return out


def cod10k_superclass(sid):
    """COD10K-CAM-1-Aquatic-3-Crab-32 -> "suda". Eşleşmezse boş string."""
    m = _SUPER_RE.search(sid)
    return SUPERCLASS_TR.get(m.group(1), m.group(1)) if m else ""


def superclass_summary(df, metrics=METRIC_NAMES):
    part = df[df["dataset"] == "cod10k"].copy()
    if part.empty:
        return pd.DataFrame()
    part["superclass"] = part["id"].map(cod10k_superclass)
    unknown = (part["superclass"] == "").sum()
    if unknown:
        print(f"UYARI: {unknown} COD10K görüntüsünde üst sınıf okunamadı")
    return summary(part[part["superclass"] != ""], metrics, by=("base", "superclass"))


def parse_pairs(items):
    return [tuple(s.split(":", 1)) for s in items]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(ROOT / "results" / "per_image.csv"))
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    p.add_argument("--pairs", nargs="*", default=[], help="a:b biçiminde taban yöntem çiftleri")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--alpha", type=float, default=0.05)
    a = p.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.csv)
    if a.datasets:
        df = df[df["dataset"].isin(a.datasets)]

    summ = summary(df)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(format_markdown(summ), encoding="utf-8")
    print(f"özet: {len(summ)} satır")

    if a.pairs:
        w = wilcoxon_table(df, parse_pairs(a.pairs), datasets=a.datasets, alpha=a.alpha)
        w.to_csv(out / "wilcoxon.csv", index=False)
        print(f"wilcoxon: {len(w)} test, {int(w['significant'].sum()) if len(w) else 0} anlamlı")

    sc = superclass_summary(df)
    if not sc.empty:
        sc.to_csv(out / "cod10k_superclass.csv", index=False)


if __name__ == "__main__":
    main()
