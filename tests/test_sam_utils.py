import numpy as np
import pytest
import torch

from src import sam_utils


@pytest.fixture(scope="module")
def sam():
    torch.manual_seed(0)
    return sam_utils.load_sam(checkpoint=None, device=torch.device("cpu"))


@pytest.fixture(scope="module")
def image_and_emb(sam):
    image = np.random.default_rng(0).integers(0, 255, (90, 140, 3), dtype=np.uint8)
    return image, sam_utils.embed(sam, image)


def test_embed_shape(image_and_emb):
    _, emb = image_and_emb
    assert emb.shape == (1, 256, 64, 64)


def test_predict_returns_original_size(sam, image_and_emb):
    image, emb = image_and_emb
    size = image.shape[:2]
    box = np.array([10, 20, 80, 70], np.float32)
    points = (np.array([[40, 45]], np.float32), np.array([1]))
    for kw in ({"box": box}, {"points": points, "multimask": True}, {"box": box, "points": points}):
        logits = sam_utils.predict(sam, emb, size, **kw)
        assert logits.shape == size
        png = sam_utils.prob_png(logits)
        assert png.dtype == np.uint8 and png.shape == size


def test_embedding_roundtrip(tmp_path, image_and_emb):
    _, emb = image_and_emb
    path = sam_utils.embedding_path("camo", "x", root=tmp_path)
    sam_utils.save_embedding(emb, path)
    back = sam_utils.load_embedding(path, torch.device("cpu"))
    assert back.shape == emb.shape
    assert torch.allclose(back, emb, atol=1e-2 * emb.abs().max().item())


def test_input_size():
    assert sam_utils.input_size((480, 640)) == (768, 1024)
