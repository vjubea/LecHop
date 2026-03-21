import torch.nn as nn
from torchvision import models

def get_carleton_model(num_classes, unfreeze_layers=False):
    # 1. Load weights
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    # 2. FREEZE ALL LAYERS (The Speed Hack)
    # This prevents the GPU from calculating gradients for the backbone
    for param in model.parameters():
        param.requires_grad = False
    
    # 3. Custom Head 
    # New layers have requires_grad=True by default
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5), 
        nn.Linear(num_ftrs, num_classes)
    )
    
    # 4. OPTIONAL: Fine-tuning
    if unfreeze_layers:
        # Only unfreeze Layer 4 if you have enough data (>400 images)
        # and want to capture specific architectural details.
        for param in model.layer4.parameters():
            param.requires_grad = True
            
    return model