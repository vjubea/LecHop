"""
ResNet50 Classifier Training Entry Point

Run from the src/ directory:
    python train_cnn.py

What this does
--------------
1. Loads all Carleton building images and executes a Stratified 5-Fold 
   Cross-Validation to handle class imbalances (e.g., the "Big 2" buildings).
2. Performs a rigorous 3-way split for each fold: 
   64% Train / 16% Val (early stopping) / 20% Blind Test.
3. Trains the ResNet50 model using PyTorch AMP (Mixed Precision) for 1050 Ti 
   optimization, applying differential learning rates and CosineAnnealingWarmRestarts.
4. Uses Early Stopping (patience=15) monitored on clean validation loss, and 
   tracks the "generalization gap" by comparing augmented vs. clean training accuracy.
5. After each fold, reloads the best weights and evaluates against the 20% blind test set.
6. Saves:
       models/best_model_fold_*.pth  ← best weights for each of the 5 folds (for the Ensemble)
       confusion_matrix.png          ← aggregate performance visualization across all folds
"""

import os
import gc
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

# --- Local Application Imports ---
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from config import (
    BATCH_SIZE, NUM_WORKERS, CLASS_NAMES, MODEL_DIR, 
    RANDOM_SEED, DEVICE, DATA_DIR, K_FOLDS
)
from cnn.model import get_carleton_model
from data_loader import (
    ApplyTransform, get_weighted_sampler, prepare_carleton_dataloaders
)
from cnn.inference import display_final_results

# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------
def train_model(
    model,
    train_loader,
    val_loader,
    train_clean_loader,
    criterion,
    optimizer,
    scheduler,
    save_path,
    num_epochs=50,
    early_stopping_patience=15,
):
    """
    Training loop with:
      - AMP (CUDA only)
      - CosineAnnealingWarmRestarts LR schedule (stepped per epoch)
      - Early stopping on validation loss (patience=15, restores best weights)
      - train_clean phase for gap-monitoring (augmented vs clean train acc)
    """
    model.to(DEVICE)
    device_type = DEVICE.type if isinstance(DEVICE, torch.device) else DEVICE
    is_cuda = device_type == "cuda"
    scaler = GradScaler(device_type) if is_cuda else None

    best_val_loss = float("inf")
    patience_counter = 0
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [],   "val_acc": [],
        "train_clean_loss": [], "train_clean_acc": [],
    }

    for epoch in range(num_epochs):
        for phase in ["train", "val", "train_clean"]:
            if phase == "train":
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader if phase == "val" else train_clean_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloader:
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                if phase == "train":
                    optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    with autocast(device_type=device_type, enabled=is_cuda):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                    if phase == "train":
                        if scaler is not None:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc.item())
            elif phase == "val":
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc.item())
            else:
                history["train_clean_loss"].append(epoch_loss)
                history["train_clean_acc"].append(epoch_acc.item())

        # Step LR scheduler once per epoch (after the full epoch)
        scheduler.step()

        val_loss = history["val_loss"][-1]
        val_acc  = history["val_acc"][-1]
        current_lr = optimizer.param_groups[-1]["lr"]

        print(f"Epoch {epoch + 1}/{num_epochs}  [lr={current_lr:.2e}]:")
        print(f"  Train (Aug)   -> Loss: {history['train_loss'][-1]:.4f} | Acc: {history['train_acc'][-1]:.4f}")
        print(f"  Train (Clean) -> Loss: {history['train_clean_loss'][-1]:.4f} | Acc: {history['train_clean_acc'][-1]:.4f}")
        print(f"  Val (Clean)   -> Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

        # --- Early stopping (monitored on val loss) ---
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"  [*] Val loss improved → saved to {save_path}")
        else:
            patience_counter += 1
            print(f"  [ ] No improvement ({patience_counter}/{early_stopping_patience})")
            if patience_counter >= early_stopping_patience:
                print(f"  [!] Early stopping triggered at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    return model, history


# ------------------------------------------------------------------
# BLIND TEST EVALUATION
# ------------------------------------------------------------------
def evaluate_test_set(model, loader):
    """Evaluates the model on a completely unseen test subset."""
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    acc = np.mean(np.array(y_true) == np.array(y_pred))
    return acc, y_true, y_pred


# ------------------------------------------------------------------
# K-FOLD STRATEGY (3-WAY SPLIT) VALIDATION
# ------------------------------------------------------------------
def cross_validate_with_test(
    full_dataset,
    train_ts,
    val_ts,
    model_fn,
    num_epochs=50,
    k_folds=5,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    label_smoothing: float = 0.1,
    checkpoint_subdir: str | None = None,
    remove_fold_checkpoints: bool = False,
    confusion_matrix_path: str | None = None,
    confusion_matrix_title: str | None = None,
):
    """
    Stratified K-Fold CV with a 3-way split (Train 64% / Val 16% / Test 20%).

    Optional hyperparameters for sweeps: backbone_lr, head_lr, label_smoothing.
    checkpoint_subdir: if set, save fold weights under MODEL_DIR/<subdir>/;
                       if None, save to MODEL_DIR/ (default production path).
    remove_fold_checkpoints: delete each fold's .pth after evaluation (saves disk during sweeps).
    confusion_matrix_path / title: passed to display_final_results; None → ./confusion_matrix.png
    """
    strat_kfold = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=RANDOM_SEED)
    targets = np.array(full_dataset.targets)

    val_accuracies  = []
    test_accuracies = []
    all_test_preds  = []
    all_test_labels = []

    print(f"Starting Stratified {k_folds}-Fold (Train/Val/Test) Analysis...")

    for fold, (train_val_ids, test_ids) in enumerate(strat_kfold.split(np.zeros(len(targets)), targets)):
        print(f"\n{'='*20} FOLD {fold + 1} {'='*20}")

        # 3-way split: test=20%, val=16%, train=64%
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=0.2,
            stratify=targets[train_val_ids],
            random_state=RANDOM_SEED,
        )

        train_data       = ApplyTransform(Subset(full_dataset, train_ids),  transform=train_ts)
        train_clean_data = ApplyTransform(Subset(full_dataset, train_ids),  transform=val_ts)
        val_data         = ApplyTransform(Subset(full_dataset, val_ids),    transform=val_ts)
        test_data        = ApplyTransform(Subset(full_dataset, test_ids),   transform=val_ts)

        sampler = get_weighted_sampler(Subset(full_dataset, train_ids), full_dataset)

        train_loader       = DataLoader(train_data,       batch_size=BATCH_SIZE, sampler=sampler,     num_workers=NUM_WORKERS, pin_memory=True)
        train_clean_loader = DataLoader(train_clean_data, batch_size=BATCH_SIZE, shuffle=False,       num_workers=NUM_WORKERS, pin_memory=True)
        val_loader         = DataLoader(val_data,         batch_size=BATCH_SIZE, shuffle=False,       num_workers=NUM_WORKERS, pin_memory=True)
        test_loader        = DataLoader(test_data,        batch_size=BATCH_SIZE, shuffle=False,       num_workers=NUM_WORKERS, pin_memory=True)

        model = model_fn().to(DEVICE)

        # Differential learning rates: fine-tune layer4 gently, train head fast
        backbone_params = [p for name, p in model.named_parameters() if "fc" not in name and p.requires_grad]
        head_params     = [p for name, p in model.named_parameters() if "fc" in name]
        optimizer = torch.optim.Adam([
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params,     "lr": head_lr},
        ])

        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # Cosine restarts: warm up every T_0 epochs, doubling period each restart
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        save_filename = f"best_model_fold_{fold + 1}.pth"
        ckpt_root = MODEL_DIR if checkpoint_subdir is None else os.path.join(MODEL_DIR, checkpoint_subdir)
        os.makedirs(ckpt_root, exist_ok=True)
        full_save_path = os.path.join(ckpt_root, save_filename)

        model, history = train_model(
            model, train_loader, val_loader, train_clean_loader,
            criterion, optimizer, scheduler,
            save_path=full_save_path,
            num_epochs=num_epochs,
            early_stopping_patience=15,
        )
        val_accuracies.append(max(history["val_acc"]))

        print(f"Running Blind Test for Fold {fold + 1}...")
        fold_test_acc, y_true, y_pred = evaluate_test_set(model, test_loader)
        test_accuracies.append(fold_test_acc)
        all_test_preds.extend(y_pred)
        all_test_labels.extend(y_true)
        print(f"Fold {fold + 1} Test Acc: {fold_test_acc:.4f}")

        if remove_fold_checkpoints and os.path.isfile(full_save_path):
            os.remove(full_save_path)

        print(f"Cleaning up Fold {fold + 1} memory...")
        del model, optimizer, scheduler, train_loader, train_clean_loader, val_loader, test_loader
        gc.collect()
        torch.cuda.empty_cache()

    cm_title = confusion_matrix_title or "Aggregate Confusion Matrix (Overall Project Performance)"
    stats_out = display_final_results(
        val_accuracies,
        test_accuracies,
        all_test_labels,
        all_test_preds,
        CLASS_NAMES,
        confusion_matrix_path=confusion_matrix_path,
        matrix_title=cm_title,
        show_plot=False,
    )
    macro_f1 = float(f1_score(all_test_labels, all_test_preds, average="macro"))
    weighted_f1 = float(f1_score(all_test_labels, all_test_preds, average="weighted"))
    stats_out["macro_f1"] = macro_f1
    stats_out["weighted_f1"] = weighted_f1
    return stats_out


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    # 1. Get the Full Dataset
    full_dataset, train_aug, val_ts = prepare_carleton_dataloaders(DATA_DIR)
    
    # --- HEADER PRINT ---
    print("\n" + "="*50)
    print("--- CNN Training: Carleton Building Classifier ---")
    print(f"Device : {DEVICE}")
    print(f"Classes: {len(full_dataset.classes)} ({', '.join(full_dataset.classes[:3])}...)")
    print(f"Folds  : {K_FOLDS} (Stratified 3-way split)")
    print("="*50 + "\n")
    
    # 2. Define the Model "Factory"
    # We pass the function itself (no parentheses) so the K-Fold loop 
    # can create a fresh ResNet50 for every fold.
    def model_factory():
        return get_carleton_model(num_classes=len(full_dataset.classes))

    # 3. Run the Master Strategy
    # This will handle Train, Val, Test, Stats, and Confusion Matrices for all 5 folds.
    print(f"--- Starting Carleton Building Recognition Training ({len(full_dataset)} Image Total) ---")
    
    cross_validate_with_test(
        full_dataset=full_dataset,
        train_ts=train_aug,
        val_ts=val_ts,
        model_fn=model_factory,
        num_epochs=50,  # ceiling; early stopping (patience=15) will terminate each fold sooner
        k_folds=K_FOLDS,
    )
