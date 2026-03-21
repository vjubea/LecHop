import torch
import numpy as np
from torch.utils.data import WeightedRandomSampler
from torchvision import datasets, transforms

# --- 1. THE WRAPPER ---
class ApplyTransform(torch.utils.data.Dataset):
    """
    Wraps a Dataset Subset to apply specific transforms (Augmentation vs. Validation).
    """
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)

# --- 2. THE DATA LOADER FACTORY ---
def prepare_carleton_dataloaders(root_dir):
    """
    Loads the raw images and prepares the specialized Carleton transform pipelines.
    Returns: full_dataset, train_transforms, val_transforms
    """
    # Standard normalization for ResNet50
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # Augmentation: Helps with the 400-image limit by 'simulating' new angles/weather
    train_ts = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        norm
    ])

    # Clean: No jitter or rotations for validation/testing
    val_ts = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm
    ])

    # Load the base dataset (we set transform=None because ApplyTransform handles it)
    full_dataset = datasets.ImageFolder(root=root_dir, transform=None)
    
    print(f"✅ Dataset Loaded: {len(full_dataset)} images found in {len(full_dataset.classes)} classes.")
    return full_dataset, train_ts, val_ts

# --- 3. THE SAMPLER HELPER ---
def get_weighted_sampler(subset, full_dataset):
    """
    Creates a WeightedRandomSampler for a specific fold's training indices.
    This fixes the 'Imbalance' issue per fold.
    """
    # Get labels for the current subset
    indices = subset.indices
    labels = [full_dataset.targets[i] for i in indices]
    
    class_counts = np.bincount(labels)
    class_weights = 1. / class_counts
    sample_weights = torch.from_numpy(class_weights[labels])

    sampler = WeightedRandomSampler(
        weights=sample_weights, 
        num_samples=len(sample_weights), 
        replacement=True
    )
    return sampler