import cv2
import numpy as np
import pandas as pd
import pytest

from src import evaluate
from src.evaluate import COLUMNS, parse_method


class FakeData:
    def __init__(self, ids):
        self.ids = ids
        self.mask = np.zeros((40, 50), np.uint8)
        self.mask[10:30, 10:30] = 1

    def read_split(self, name):
        if name != "cod10k_test":
            raise FileNotFoundError(name)
        return self.ids

    def load_sample(self, dataset, sid):
        return {"image": np.zeros((40, 50, 3), np.uint8), "mask": self.mask, "id": sid}

    def load_mask(self, dataset, sid):
        return self.mask


@pytest.mark.parametrize("name,expected", [
    ("unet_n50_s42", ("42", "50")),
    ("unet_nall_s0", ("0", "all")),
    ("sam_ft_n100_s1", ("1", "100")),
    ("sam_zs_box", ("", "0")),
    ("sam_zs_box_j10", ("", "0")),
    ("sam_zs_pt3", ("", "0")),
    ("sam_auto_s42", ("42", "")),
])
def test_parse_method(name, expected):
    assert parse_method(name) == expected


def _write_preds(root, method, data, ids, value=255, times=True):
    d = root / method / "cod10k"
    d.mkdir(parents=True)
    for sid in ids:
        cv2.imwrite(str(d / f"{sid}.png"), data.mask * value)
    if times:
        pd.DataFrame({"id": ids, "time_ms": [5.0] * len(ids)}).to_csv(d / "_times.csv", index=False)


def test_evaluate_writes_csv_and_skips_done(tmp_path, capsys):
    ids = ["a", "b", "c"]
    data = FakeData(ids)
    preds, out = tmp_path / "preds", tmp_path / "per_image.csv"
    _write_preds(preds, "unet_nall_s42", data, ids)
    _write_preds(preds, "sam_zs_box", data, ids[:2], value=0, times=False)

    df = evaluate.evaluate(preds, out, data_api=data)
    assert list(df.columns) == COLUMNS
    assert len(df) == 5
    perfect = df[df["method"] == "unet_nall_s42"]
    assert (perfect["IoU"] == 1.0).all() and (perfect["MAE"] == 0).all()
    assert (perfect["time_ms"] == 5.0).all() and (perfect["seed"] == "42").all()
    empty = df[df["method"] == "sam_zs_box"]
    assert (empty["IoU"] == 0).all()
    assert "1 görüntünün tahmini eksik" in capsys.readouterr().out

    # ikinci çalıştırma: değişiklik yok, CSV aynı kalır
    again = evaluate.evaluate(preds, out, data_api=data)
    assert len(again) == 5

    # overwrite yalnızca seçilen yöntemi yeniden yazar
    _write_preds(preds, "unet_n50_s0", data, ids)
    df3 = evaluate.evaluate(preds, out, methods=["unet_n50_s0"], data_api=data)
    assert len(df3) == 8
    df4 = evaluate.evaluate(preds, out, methods=["unet_n50_s0"], overwrite=True, data_api=data)
    assert len(df4) == 8
    assert sorted(pd.read_csv(out)["method"].unique()) == ["sam_zs_box", "unet_n50_s0", "unet_nall_s42"]


def test_times_file_is_not_a_prediction(tmp_path):
    data = FakeData(["a"])
    _write_preds(tmp_path / "preds", "m_s1", data, ["a"])
    jobs = evaluate.collect_jobs(tmp_path / "preds")
    assert [sid for _, sid, _ in jobs[("m_s1", "cod10k")]] == ["a"]
