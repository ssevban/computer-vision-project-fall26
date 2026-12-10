import os
from pathlib import Path

import numpy as np
import torch
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get("SAM_CHECKPOINT", ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"))
EMBED_ROOT = Path(os.environ.get("COD_EMBED_ROOT", ROOT / "embeddings"))
MODEL_TYPE = "vit_b"
IMG_SIZE = 1024


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_sam(checkpoint=CHECKPOINT, device=None):
    sam = sam_model_registry[MODEL_TYPE](checkpoint=str(checkpoint) if checkpoint else None)
    return sam.to(device or default_device()).eval()


_transform = ResizeLongestSide(IMG_SIZE)


def input_size(orig_size):
    return _transform.get_preprocess_shape(orig_size[0], orig_size[1], IMG_SIZE)


@torch.no_grad()
def embed(sam, image):
    device = next(sam.parameters()).device
    x = torch.as_tensor(_transform.apply_image(image), device=device).permute(2, 0, 1)[None].float()
    return sam.image_encoder(sam.preprocess(x))


def embedding_path(dataset, sid, root=None):
    return Path(root or EMBED_ROOT) / dataset / f"{sid}.npy"


def save_embedding(emb, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb[0].cpu().numpy().astype(np.float16))


def load_embedding(path, device):
    return torch.from_numpy(np.load(path)).float()[None].to(device)


def encode_prompts(sam, orig_size, box=None, points=None):
    device = next(sam.parameters()).device
    pts = None
    if points is not None:
        coords, labels = points
        # ResizeLongestSide koordinatları float64'e çeviriyor; MPS float64 desteklemediği için float32'ye dönülür.
        coords = _transform.apply_coords(np.asarray(coords, dtype=np.float32), orig_size).astype(np.float32)
        pts = (torch.as_tensor(coords, device=device)[None], torch.as_tensor(labels, device=device)[None])
    boxes = None
    if box is not None:
        b = _transform.apply_boxes(np.asarray(box, dtype=np.float32)[None], orig_size).astype(np.float32)
        boxes = torch.as_tensor(b, device=device)
    return sam.prompt_encoder(points=pts, boxes=boxes, masks=None)


def decode_low_res(sam, emb, sparse, dense, multimask=False, decoder=None):
    low, iou = (decoder or sam.mask_decoder)(
        image_embeddings=emb,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=multimask,
    )
    if multimask:
        # Tek tıklamada SAM üç aday döndürür; makaledeki gibi kendi tahmin ettiği IoU'su en yüksek olan alınır.
        best = iou.argmax(dim=1)
        low = low[torch.arange(low.shape[0]), best][:, None]
    return low


@torch.no_grad()
def predict(sam, emb, orig_size, box=None, points=None, multimask=False, decoder=None):
    sparse, dense = encode_prompts(sam, orig_size, box, points)
    low = decode_low_res(sam, emb, sparse, dense, multimask, decoder)
    logits = sam.postprocess_masks(low, input_size(orig_size), orig_size)
    return logits[0, 0]


def prob_png(logits):
    return (torch.sigmoid(logits).float().cpu().numpy() * 255).round().astype(np.uint8)
