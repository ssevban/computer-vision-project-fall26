"""U-Net temel çizgisi: ImageNet ön eğitimli ResNet-34 kodlayıcı, tek kanallı logit çıktısı."""

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

INPUT_SIZE = 352
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_unet(encoder_weights="imagenet"):
    """Çıktı: Bx1xHxW logit (sigmoid uygulanmamış)."""
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )


class DiceBCELoss(torch.nn.Module):
    """Dice + BCE, logit girdi alır. Hedef Bx1xHxW, {0, 1}."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        union = prob.sum(dims) + target.sum(dims)
        dice = 1 - (2 * inter + self.smooth) / (union + self.smooth)
        return bce + dice.mean()
