"""preds/ altındaki tahminleri GT ile karşılaştırıp görüntü bazlı sonuç CSV'sini yazar.

Örnekler:
    python -m src.evaluate                                  # preds/ altındaki her yöntem
    python -m src.evaluate --methods unet_nall_s42 sam_zs_box --datasets cod10k camo
    python -m src.evaluate --overwrite --workers 8

Girdi:  preds/<yöntem>/<veri>/<id>.png    0-255 olasılık haritası, orijinal çözünürlükte
        preds/<yöntem>/<veri>/_times.csv  isteğe bağlı, sütunlar id, time_ms
Çıktı:  results/per_image.csv             method, dataset, seed, n_labels, id, Sm, Em, wFm, MAE, IoU, time_ms

CSV'de zaten bulunan (yöntem, veri) çiftleri --overwrite verilmedikçe yeniden hesaplanmaz.
GT maskeleri src.data.load_sample(veri, id)["mask"] ile okunur.
"""

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.metrics import METRIC_NAMES, compute_metrics

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["method", "dataset", "seed", "n_labels", "id", *METRIC_NAMES, "time_ms"]

_SEED_RE = re.compile(r"_s(\d+)$")
_N_RE = re.compile(r"_n(\d+|all)(?=_|$)")


def parse_method(name):
    """Yöntem adından (seed, n_labels) çıkarır. Yoksa boş string döner.

    Sıfır-atış SAM etiketli veri kullanmadığı için n_labels=0 kabul edilir.
    """
    seed = _SEED_RE.search(name)
    n = _N_RE.search(name)
    n_labels = n.group(1) if n else ("0" if name.startswith("sam_zs") else "")
    return (seed.group(1) if seed else ""), n_labels


def read_times(path):
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"id": str})
    return dict(zip(df["id"], df["time_ms"]))


def read_pred(path):
    pred = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if pred is None:
        raise IOError(f"okunamadı: {path}")
    return pred


_DATA = None


def _init_worker():
    global _DATA
    from src import data
    _DATA = data


def _score(job, data_api=None):
    dataset, sid, pred_path = job
    data_api = data_api or _DATA
    gt = data_api.load_sample(dataset, sid)["mask"]
    return compute_metrics(read_pred(pred_path), gt)


def collect_jobs(preds_root, methods=None, datasets=None):
    """{(yöntem, veri): [(veri, id, png_yolu), ...]}"""
    jobs = {}
    if not preds_root.exists():
        return jobs
    for mdir in sorted(p for p in preds_root.iterdir() if p.is_dir()):
        if methods and mdir.name not in methods:
            continue
        for ddir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            if datasets and ddir.name not in datasets:
                continue
            pngs = sorted(p for p in ddir.glob("*.png") if not p.name.startswith("_"))
            if pngs:
                jobs[(mdir.name, ddir.name)] = [(ddir.name, p.stem, p) for p in pngs]
    return jobs


def check_coverage(data_api, dataset, ids):
    """Test split'indeki her id için tahmin var mı, eksikleri döndürür."""
    try:
        expected = {line.strip().split("/")[-1] for line in data_api.read_split(f"{dataset}_test") if line.strip()}
    except FileNotFoundError:
        return []
    return sorted(expected - set(ids))


def evaluate(preds_root=None, out_csv=None, methods=None, datasets=None, overwrite=False, workers=0, data_api=None):
    """workers=0 ise seri çalışır ve verilen data_api'yi kullanır; >0 ise işçi süreçler src.data'yı kullanır."""
    preds_root = Path(preds_root or ROOT / "preds")
    out_csv = Path(out_csv or ROOT / "results" / "per_image.csv")
    if data_api is None:
        from src import data as data_api

    old = pd.read_csv(out_csv, dtype={"id": str, "seed": str, "n_labels": str}, keep_default_na=False) \
        if out_csv.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(zip(old["method"], old["dataset"]))

    jobs = collect_jobs(preds_root, methods, datasets)
    todo = {k: v for k, v in jobs.items() if overwrite or k not in done}
    if not todo:
        print("hesaplanacak yeni (yöntem, veri) yok")
        return old

    pool = ProcessPoolExecutor(workers, initializer=_init_worker) if workers > 0 else None
    new_rows = []
    try:
        for (method, dataset), items in todo.items():
            missing = check_coverage(data_api, dataset, [sid for _, sid, _ in items])
            if missing:
                print(f"UYARI {method}/{dataset}: {len(missing)} görüntünün tahmini eksik (ör. {missing[:3]})")
            seed, n_labels = parse_method(method)
            times = read_times(preds_root / method / dataset / "_times.csv")
            if pool:
                scores = list(pool.map(_score, items, chunksize=16))
            else:
                scores = [_score(job, data_api) for job in items]
            for (_, sid, _), s in zip(items, scores):
                new_rows.append({"method": method, "dataset": dataset, "seed": seed, "n_labels": n_labels,
                                 "id": sid, **s, "time_ms": times.get(sid, "")})
            print(f"{method}/{dataset}: {len(items)} görüntü")
    finally:
        if pool:
            pool.shutdown()

    keep = old[~old.set_index(["method", "dataset"]).index.isin(list(todo))]
    out = pd.concat([keep, pd.DataFrame(new_rows, columns=COLUMNS)], ignore_index=True)
    out = out.sort_values(["method", "dataset", "id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds", default=str(ROOT / "preds"))
    p.add_argument("--out", default=str(ROOT / "results" / "per_image.csv"))
    p.add_argument("--methods", nargs="+")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args(argv)
    evaluate(a.preds, a.out, a.methods, a.datasets, a.overwrite, a.workers)


if __name__ == "__main__":
    main()
