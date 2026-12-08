import numpy as np
import pandas as pd
import pytest

from src import stats


def _fake_per_image(n_images=40):
    rng = np.random.default_rng(42)
    rows = []
    ids = [f"COD10K-CAM-{i % 4 + 1}-{['Aquatic', 'Terrestrial', 'Flying', 'Amphibian'][i % 4]}-1-X-{i}"
           for i in range(n_images)]
    base = rng.uniform(0.5, 0.8, n_images)
    for seed in ("42", "0", "1"):
        for i, sid in enumerate(ids):
            good = base[i] + 0.1 + rng.normal(0, 0.01)
            bad = base[i] + rng.normal(0, 0.01)
            rows.append(("good_s" + seed, seed, sid, good))
            rows.append(("bad_s" + seed, seed, sid, bad))
    for sid, b in zip(ids, base):
        rows.append(("zs", "", sid, b + 0.05))
    df = pd.DataFrame(rows, columns=["method", "seed", "id", "Sm"])
    df["dataset"] = "cod10k"
    df["n_labels"] = ""
    for m in ("Em", "wFm", "IoU"):
        df[m] = df["Sm"]
    df["MAE"] = 1 - df["Sm"]
    df["time_ms"] = 10.0
    df["base"] = df["method"].map(stats.base_method)
    return df


def test_base_method():
    assert stats.base_method("unet_n50_s42") == "unet_n50"
    assert stats.base_method("sam_zs_box_j10") == "sam_zs_box_j10"


def test_summary_mean_std_over_seeds():
    df = _fake_per_image()
    s = stats.summary(df).set_index("base")
    assert s.loc["good", "n_seeds"] == 3 and s.loc["good", "n_images"] == 40
    per_seed = df[df["base"] == "good"].groupby("seed")["Sm"].mean()
    assert s.loc["good", "Sm_mean"] == pytest.approx(per_seed.mean())
    assert s.loc["good", "Sm_std"] == pytest.approx(per_seed.std(ddof=1))
    assert s.loc["zs", "n_seeds"] == 1 and np.isnan(s.loc["zs", "Sm_std"])
    md = stats.format_markdown(stats.summary(df))
    assert "| good |" in md and "±" in md


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03, np.nan])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)  # monotonluk
    assert np.isnan(adj[3])


def test_wilcoxon_detects_difference_and_direction():
    df = _fake_per_image()
    w = stats.wilcoxon_table(df, [("good", "bad"), ("good", "good")], metrics=("Sm", "MAE"))
    sm = w[(w["metric"] == "Sm") & (w["b"] == "bad")].iloc[0]
    assert sm["significant"] and sm["better"] == "good" and sm["n"] == 40
    mae = w[(w["metric"] == "MAE") & (w["b"] == "bad")].iloc[0]
    assert mae["better"] == "good"  # MAE'de düşük daha iyi
    same = w[(w["metric"] == "Sm") & (w["b"] == "good")].iloc[0]
    assert same["p"] == 1.0 and not same["significant"]


def test_cod10k_superclass():
    assert stats.cod10k_superclass("COD10K-CAM-1-Aquatic-3-Crab-32") == "suda"
    assert stats.cod10k_superclass("COD10K-CAM-3-Flying-55-Owl-3355") == "havada"
    assert stats.cod10k_superclass("camourflage_00012") == ""
    sc = stats.superclass_summary(_fake_per_image())
    assert set(sc["superclass"]) == {"suda", "karada", "havada", "amfibi"}


def test_cli_writes_outputs(tmp_path):
    df = _fake_per_image().drop(columns="base")
    csv = tmp_path / "per_image.csv"
    df.to_csv(csv, index=False)
    stats.main(["--csv", str(csv), "--out-dir", str(tmp_path), "--pairs", "good:bad"])
    for name in ("summary.csv", "summary.md", "wilcoxon.csv", "cod10k_superclass.csv"):
        assert (tmp_path / name).exists()
