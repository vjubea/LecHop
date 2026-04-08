"""
CAE Training Entry Point

Run from the src/ directory:
    python train_cae.py

What this does
--------------
1. Loads ALL building images (no K-fold — the CAE is an unsupervised model,
   not a classifier, so we don't need stratified evaluation splits).
2. 80/20 random train/val split.
3. Trains with MSE reconstruction loss + CosineAnnealingLR + early stopping.
4. After training, sweeps the validation set to compute per-image reconstruction
   errors and sets the anomaly threshold at  mean + 2.5 × std.
   This covers ~99% of valid building images; anything above the threshold
   gets rejected at inference time as a non-building ("anomaly").
5. Saves:
       models/cae_best.pth         ← best model weights
       models/cae_threshold.npy    ← scalar threshold (float32)
"""

import gc
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from cae.model import ConvolutionalAutoencoder, LATENT_DIM
from config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS, RANDOM_SEED,
    DEVICE, CAE_MODEL_PATH, CAE_THRESHOLD_PATH,
)


# ------------------------------------------------------------------
# CAE uses raw [0,1] pixel values (no ImageNet normalisation).
# The Sigmoid decoder output and MSE loss are both in [0,1] space,
# so reconstruction errors are directly comparable across images.
# ------------------------------------------------------------------
def get_cae_transforms():
    base = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),  # → [0, 1]
    ])
    train_aug = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])
    return train_aug, base


# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------
def train_cae(
    model: ConvolutionalAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 60,
    early_stopping_patience: int = 15,
) -> ConvolutionalAutoencoder:

    model.to(DEVICE)
    device_type = DEVICE.type if isinstance(DEVICE, torch.device) else DEVICE
    is_cuda = device_type == "cuda"
    scaler = GradScaler(device_type) if is_cuda else None

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # CosineAnnealingLR: smooth decay to eta_min over T_max epochs.
    # Simpler than WarmRestarts here because the CAE loss landscape is
    # unimodal (unlike a classifier) and we just want a clean descent.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(num_epochs):
        # --- Train phase ---
        model.train()
        train_loss_sum = 0.0
        for imgs, _ in train_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with autocast(device_type=device_type, enabled=is_cuda):
                recon, _ = model(imgs)
                loss = criterion(recon, imgs)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss_sum += loss.item() * imgs.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)

        # --- Val phase ---
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(DEVICE, non_blocking=True)
                with autocast(device_type=device_type, enabled=is_cuda):
                    recon, _ = model(imgs)
                    loss = criterion(recon, imgs)
                val_loss_sum += loss.item() * imgs.size(0)
        val_loss = val_loss_sum / len(val_loader.dataset)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:3d}/{num_epochs}  [lr={current_lr:.2e}]  "
            f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), CAE_MODEL_PATH)
            print(f"  [*] Val loss improved → saved to {CAE_MODEL_PATH}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"  [!] Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(CAE_MODEL_PATH, map_location=DEVICE))
    return model


# ------------------------------------------------------------------
# Threshold computation
# ------------------------------------------------------------------
def compute_anomaly_threshold(
    model: ConvolutionalAutoencoder,
    val_loader: DataLoader,
    n_sigma: float = 2.5,
) -> float:
    """
    Compute reconstruction errors on the validation set and return
    mean + n_sigma * std as the anomaly detection threshold.

    n_sigma=2.5 → ~99% of valid building images will be below the threshold.
    Increase to 3.0 for a more permissive gate; decrease to 2.0 to be stricter.
    """
    model.eval()
    criterion = nn.MSELoss(reduction="none")
    errors = []

    with torch.no_grad():
        for imgs, _ in val_loader:
            imgs = imgs.to(DEVICE)
            recon, _ = model(imgs)
            # per-image mean squared error: shape [B]
            per_image_error = criterion(recon, imgs).mean(dim=[1, 2, 3])
            errors.extend(per_image_error.cpu().numpy().tolist())

    errors = np.array(errors)
    threshold = float(errors.mean() + n_sigma * errors.std())

    print(f"\nThreshold stats over {len(errors)} val images:")
    print(f"  mean={errors.mean():.6f}  std={errors.std():.6f}")
    print(f"  threshold (mean + {n_sigma}σ) = {threshold:.6f}")
    return threshold


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":

    torch.manual_seed(RANDOM_SEED) # TODO: remove
    
    print("\n" + "="*50)
    print("--- CAE Training: Carleton Building Anomaly Detector ---")
    print(f"Device : {DEVICE}")
    print(f"Latent : {LATENT_DIM}-d")
    print("="*50 + "\n")

    train_aug, base_ts = get_cae_transforms()

    # Load entire dataset (classes don't matter for the autoencoder)
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=None)
    print(f"Dataset: {len(full_dataset)} images across {len(full_dataset.classes)} classes")

    # 80/20 split (no stratification needed for unsupervised training)
    n_val   = int(0.2 * len(full_dataset))
    n_train = len(full_dataset) - n_val
    train_subset, val_subset = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    # Wrap with transforms manually (ImageFolder was loaded without transform)
    class _WithTransform(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset    = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            x, y = self.subset[idx]
            return self.transform(x) if x is not None else x, y

    # ImageFolder returns PIL images when transform=None
    train_data = _WithTransform(train_subset, train_aug)
    val_data   = _WithTransform(val_subset,   base_ts)

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    model = ConvolutionalAutoencoder(latent_dim=LATENT_DIM)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    model = train_cae(model, train_loader, val_loader, num_epochs=60, early_stopping_patience=15)

    threshold = compute_anomaly_threshold(model, val_loader, n_sigma=2.5)
    np.save(CAE_THRESHOLD_PATH, np.float32(threshold))
    print(f"\nThreshold saved to {CAE_THRESHOLD_PATH}")
    print("--- CAE Training Complete ---")

    del model
    gc.collect()
    torch.cuda.empty_cache()
