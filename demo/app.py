"""Gradio demosu: aynı görüntüde sıfır-atış SAM, ince ayarlı SAM, U-Net ve otomatik kutulu SAM.

Çalıştırma (repo kökünde):
    python demo/app.py
"""

import json
import pathlib
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# demo/ altından çalıştırılınca src paketi import yolunda olmuyor.
sys.path.insert(0, str(ROOT))
# U-Net checkpoint'leri Kaggle'da Python 3.13 ile kaydedildi; config içindeki Path nesneleri 3.12'de olmayan pathlib._local'a referans veriyor.
sys.modules.setdefault("pathlib._local", pathlib)

import cv2
import gradio as gr
import numpy as np
import torch

from src import data, prompts, sam_utils
from src.metrics import compute_metrics
from src.predict_sam import load_decoder, unet_prob
from src.train_unet import load_model

SEED = 42
CKPT = ROOT / "checkpoints"
COLORS = {"zs": (255, 80, 80), "ft": (80, 200, 80), "unet": (80, 140, 255), "auto": (255, 170, 0), "gt": (255, 255, 255)}
TITLES = {
    "zs": "SAM zero-shot",
    "ft": f"SAM fine-tuned (decoder, n=all, seed {SEED})",
    "unet": f"U-Net baseline (n=all, seed {SEED})",
    "auto": "Auto-box: U-Net → box → SAM fine-tuned",
    "gt": "Ground truth",
}

INTRO = """## Camouflaged object segmentation: SAM vs U-Net

Aynı görüntüde dört yöntemin segmentation sonucu yan yana gösterilir. Her panelde modelin nesne dediği bölge renkli boyanır."""

GROUP_A = """### A. Prompt'lu modeller
Bu iki panel senin verdiğin box ya da point prompt'uyla çalışır. Zero-shot SAM, Meta'nın yayımladığı SAM'in hiç eğitilmemiş halidir. Fine-tuned SAM'de sadece mask decoder kamufle verisiyle eğitildi, image encoder dokunulmadı."""

GROUP_B = """### B. Prompt'suz yöntemler
Bu iki panel görüntü gelince kendiliğinden çalışır. U-Net projedeki baseline modeldir ve görüntüden maskeyi doğrudan üretir. Auto-box bir pipeline'dır: U-Net'in bulduğu en büyük bölgenin etrafına box çizilir ve bu box fine-tuned SAM'e prompt olarak verilir."""

_M = {}


def models():
    if not _M:
        sam = sam_utils.load_sam()
        device = next(sam.parameters()).device
        _M["sam"] = sam
        _M["device"] = device
        _M["ft"] = load_decoder(sam, CKPT / f"sam_ft_nall_s{SEED}.pt")
        _M["unet"] = load_model(CKPT / f"unet_nall_s{SEED}.pt", device)
        _M["thr"] = json.loads((ROOT / "results" / f"auto_threshold_s{SEED}.json").read_text())["threshold"]
    return _M


def overlay(image, mask, color, box=None, points=None):
    out = image.copy()
    m = mask.astype(bool)
    out[m] = (0.5 * out[m] + 0.5 * np.array(color)).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return draw_prompts(out, box, points)


def draw_prompts(image, box=None, points=None):
    out = image.copy()
    t = max(2, round(max(out.shape[:2]) / 300))
    if box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 0), t)
    for x, y in points or []:
        cv2.circle(out, (int(x), int(y)), 3 * t, (255, 0, 255), -1)
        cv2.circle(out, (int(x), int(y)), 3 * t, (255, 255, 255), max(1, t // 2))
    return out


def new_state(image, gt=None, name="kendi fotoğrafın"):
    m = models()
    emb, enc_ms = timed(lambda: sam_utils.embed(m["sam"], image))
    prob, unet_ms = timed(
        lambda: unet_prob(m["unet"], {"image": image, "mask": np.zeros(image.shape[:2], np.uint8)}, m["device"]))
    return {"image": image, "gt": gt, "name": name, "emb": emb, "prob": prob, "unet_ms": unet_ms,
            "enc_ms": enc_ms, "points": [], "box": None, "corner": None}


def timed(fn):
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def run(state):
    m = models()
    image, emb, shape = state["image"], state["emb"], state["image"].shape[:2]
    box = state["box"]
    points = (np.array(state["points"], np.float32), np.ones(len(state["points"]), np.int64)) if state["points"] else None
    multimask = points is not None and box is None and len(state["points"]) == 1

    preds, times = {}, {}
    auto_box = prompts.auto_box(state["prob"], m["thr"])
    preds["auto"], times["auto"] = timed(
        lambda: (sam_utils.predict(m["sam"], emb, shape, box=auto_box, decoder=m["ft"]) >= 0).cpu().numpy())
    times["auto"] += state["unet_ms"]
    preds["unet"], times["unet"] = state["prob"] >= 0.5, state["unet_ms"]
    if box is not None or points is not None:
        preds["zs"], times["zs"] = timed(
            lambda: (sam_utils.predict(m["sam"], emb, shape, box, points, multimask) >= 0).cpu().numpy())
        preds["ft"], times["ft"] = timed(
            lambda: (sam_utils.predict(m["sam"], emb, shape, box, points, multimask, decoder=m["ft"]) >= 0).cpu().numpy())

    pts = state["points"]
    images = {
        "zs": overlay(image, preds["zs"], COLORS["zs"], box, pts) if "zs" in preds else draw_prompts(image, box, pts),
        "ft": overlay(image, preds["ft"], COLORS["ft"], box, pts) if "ft" in preds else draw_prompts(image, box, pts),
        "unet": overlay(image, preds["unet"], COLORS["unet"]),
        "auto": overlay(image, preds["auto"], COLORS["auto"], auto_box),
    }
    if state["gt"] is not None:
        images["gt"] = overlay(image, state["gt"] > 0, COLORS["gt"])

    rows = [f"**Görüntü:** {state['name']}\n",
            "| yöntem | prompt | IoU | S-measure | süre (ms) |", "|---|---|---|---|---|"]
    prompt_txt = "box" if box is not None else (f"{len(pts)} point" if pts else "yok")
    if box is not None and pts:
        prompt_txt = f"box + {len(pts)} point"
    for k, istem in (("zs", prompt_txt), ("ft", prompt_txt), ("unet", "prompt almaz"),
                     ("auto", f"U-Net'ten auto-box (threshold {m['thr']})")):
        if k not in preds:
            rows.append(f"| {TITLES[k]} | prompt bekleniyor | | | |")
            continue
        iou = sm = ""
        if state["gt"] is not None:
            s = compute_metrics(preds[k].astype(np.uint8) * 255, state["gt"])
            iou, sm = f"{s['IoU']:.3f}", f"{s['Sm']:.3f}"
        rows.append(f"| {TITLES[k]} | {istem} | {iou} | {sm} | {times.get(k, 0):.0f} |")
    if state["gt"] is not None:
        rows.append("\nIoU ve S-measure tahmini ground truth ile karşılaştırır. İkisi de 0 ile 1 arasındadır ve 1'e "
                    "yaklaştıkça tahmin ground truth'a daha çok benzer.")
    else:
        rows.append("\nYüklenen fotoğrafın ground truth'u olmadığı için IoU ve S-measure hesaplanamaz. "
                    "Ölçüm için test setinden görüntü getir.")
    rows.append(f"\nSAM satırlarındaki süre sadece mask decoder süresidir. Image encoder görüntü başına bir kez "
                f"çalışır ve bütün SAM yöntemlerinde ortaktır: {state['enc_ms']:.0f} ms.")
    return [images["zs"], images["ft"], images["unet"], images["auto"], images.get("gt")], "\n".join(rows)


def outputs(state):
    imgs, table = run(state)
    return [state, draw_prompts(state["image"], state["box"], state["points"]), *imgs, table]


def empty(message=""):
    return [None, None, None, None, None, None, None, message]


def on_upload(image):
    if image is None:
        return empty()
    return outputs(new_state(image))


def load_example(dataset, sid):
    sample = data.load_sample(dataset, sid)
    return outputs(new_state(sample["image"], sample["mask"], f"{dataset} test seti, {sid}"))


def on_random(dataset):
    ids = [s.split("/")[-1] for s in data.read_split(f"{dataset}_test") if s.strip()]
    return load_example(dataset, random.choice(ids))


def on_example(dataset, sid):
    sid = (sid or "").strip()
    if not sid:
        return [*[gr.update()] * 7, "önce bir image id yaz ya da random görüntü getir"]
    return load_example(dataset, sid)


def on_click(state, mode, evt: gr.SelectData):
    if state is None:
        return empty("önce bir görüntü seç")
    x, y = (float(v) for v in evt.index)
    if mode == "point":
        state["points"].append((x, y))
    elif state["corner"] is None:
        state["corner"] = (x, y)
        return [state, draw_prompts(state["image"], None, state["points"] + [(x, y)]),
                *[gr.update()] * 5, "box'ın karşı köşesine tıkla"]
    else:
        (x0, y0), state["corner"] = state["corner"], None
        state["box"] = np.array([min(x0, x), min(y0, y), max(x0, x), max(y0, y)], np.float32)
    return outputs(state)


def on_gt_box(state):
    if state is None or state["gt"] is None:
        return [state, *[gr.update()] * 6, "GT box sadece test setinden getirilen görüntüde var"]
    state["box"] = prompts.mask_box(state["gt"] > 0)
    state["corner"] = None
    return outputs(state)


def on_clear(state):
    if state is None:
        return empty()
    state["points"], state["box"], state["corner"] = [], None, None
    return outputs(state)


def build():
    with gr.Blocks(title="Camouflaged object segmentation: SAM vs U-Net") as app:
        gr.Markdown(INTRO)
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### 1. Görüntü\nTest setinden random görüntü getir, id ile seç ya da kendi fotoğrafını "
                            "yükle. Sonra aşağıdaki görüntüye tıklayarak prompt ver.")
                with gr.Row():
                    ds = gr.Dropdown(list(data.TEST_DATASETS), value="camo", label="test set")
                    rnd = gr.Button("random test görüntüsü", variant="primary")
                with gr.Row():
                    sid = gr.Textbox(label="image id", placeholder="ör. camourflage_00012")
                    load = gr.Button("id ile getir")
                    upload = gr.Image(label="kendi fotoğrafını yükle", type="numpy", sources=["upload"], height=120)
                canvas = gr.Image(label="prompt vermek için tıkla", type="numpy", interactive=False)
                mode = gr.Radio(["box", "point"], value="box", label="prompt türü",
                                info="box: nesnenin iki karşı köşesine tıkla. point: nesnenin üstüne tıkla, birden fazla olabilir.")
                with gr.Row():
                    gtbox = gr.Button("GT box ver (ground truth'tan hesaplanır)")
                    clear = gr.Button("prompt'ları sil")
            with gr.Column(scale=2):
                gr.Markdown("### Ground truth\nVeri setindeki elle çizilmiş doğru maske. Sadece test setinden gelen "
                            "görüntülerde vardır.")
                o_gt = gr.Image(label=TITLES["gt"], interactive=False)
        gr.Markdown(GROUP_A)
        with gr.Row():
            o_zs = gr.Image(label=TITLES["zs"], interactive=False)
            o_ft = gr.Image(label=TITLES["ft"], interactive=False)
        gr.Markdown(GROUP_B)
        with gr.Row():
            o_unet = gr.Image(label=TITLES["unet"], interactive=False)
            o_auto = gr.Image(label=TITLES["auto"], interactive=False)
        gr.Markdown("### Sonuç tablosu")
        table = gr.Markdown()
        # İstem çizilmiş görüntü yükleme alanına yazılırsa Gradio onu yeni yükleme sayıyor; tıklama ayrı bir görüntüde.
        outs = [state, canvas, o_zs, o_ft, o_unet, o_auto, o_gt, table]
        upload.upload(on_upload, upload, outs)
        rnd.click(on_random, ds, outs)
        load.click(on_example, [ds, sid], outs)
        canvas.select(on_click, [state, mode], outs)
        gtbox.click(on_gt_box, state, outs)
        clear.click(on_clear, state, outs)
    return app


if __name__ == "__main__":
    build().launch()
