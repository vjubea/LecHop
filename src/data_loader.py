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

# --- 2. TRANSFORMS (used by prepare_carleton_dataloaders and hparam sweeps) ---
def get_carleton_transforms(aug_preset: str = "strong"):
    """
    aug_preset:
      'strong' — RandomResizedCrop, perspective, strong jitter (current default).
      'weak'   — legacy-style: full-frame resize 224, mild rotation (ablation).
    """
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    val_ts = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])

    if aug_preset == "weak":
        train_aug = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            norm,
        ])
    else:
        train_aug = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            norm,
        ])
    return train_aug, val_ts


# --- 3. THE DATA LOADER FACTORY ---
def prepare_carleton_dataloaders(root_dir, aug_preset: str = "strong"):
    """
    Loads the raw images and prepares the specialized Carleton transform pipelines.
    Returns: full_dataset, train_transforms, val_transforms
    """
    train_aug, val_ts = get_carleton_transforms(aug_preset)
    full_dataset = datasets.ImageFolder(root=root_dir, transform=None)
    print(f"✅ Dataset Loaded: {len(full_dataset)} images found in {len(full_dataset.classes)} classes (aug={aug_preset}).")
    return full_dataset, train_aug, val_ts

# --- 4. THE SAMPLER HELPER ---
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