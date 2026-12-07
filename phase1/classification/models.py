"""ResNet-18 with a new classification head."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_outputs=1, pretrained=True, freeze_backbone=False):
    """ImageNet-pretrained ResNet-18 whose last layer is replaced for our task.

    num_outputs = 1  -> binary (one logit: "is there a Crack?")
    num_outputs = 19 -> multilabel (one independent logit per class)
    freeze_backbone  -> the convolutional layers keep their ImageNet weights; only the head learns
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    # The original head maps 512 features -> 1,000 ImageNet classes. Ours maps 512 -> num_outputs.
    # A freshly created layer always has requires_grad=True, so the head is trainable either way.
    model.fc = nn.Linear(model.fc.in_features, num_outputs)
    return model
