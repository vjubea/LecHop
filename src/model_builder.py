import torch.nn as nn
from torchvision import models

def get_carleton_model(num_classes, unfreeze_layers=True):
    """
    Returns a ResNet50 with a custom classification head.

    unfreeze_layers=True (default): layer4 is fine-tuned alongside the head,
    using differential learning rates in the optimizer (1e-4 vs 1e-3).
    This captures building-specific low-level features that generic ImageNet
    weights don't encode (campus brick, glass facades, signage shapes, etc.).
    """
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )

    if unfreeze_layers:
        for param in model.layer4.parameters():
            param.requires_grad = True

    return model