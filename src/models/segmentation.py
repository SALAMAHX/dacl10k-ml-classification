"""Segmentation networks: an encoder-decoder from segmentation-models-pytorch, one output map per class."""
import segmentation_models_pytorch as smp

from src.data.segmentation import config_classes


def build_model(cfg, pretrained=True):
    """Encoder-decoder from segmentation-models-pytorch with one output map per class."""
    return smp.create_model(cfg["arch"], encoder_name=cfg["encoder"],
                            classes=len(config_classes(cfg)),
                            encoder_weights="imagenet" if pretrained else None)
