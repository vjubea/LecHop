import gc
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

# Local application imports
from data_loader import ApplyTransform, get_weighted_sampler
from inference import display_final_results
from config import BATCH_SIZE, CLASS_NAMES, MODEL_DIR, RANDOM_SEED, DEVICE

# --- 1. CORE TRAINING ENGINE ---
def train_model(model, train_loader, val_loader, train_clean_loader, criterion, optimizer, scheduler, save_path, num_epochs=25):
    """
    Enhanced training loop with unique save paths and proper weight reloading.
    """
    model.to(DEVICE)
    device_type = DEVICE.type if isinstance(DEVICE, torch.device) else DEVICE
    is_cuda = device_type == 'cuda'  # Use AMP only if we're on CUDA
    scaler = GradScaler(device_type) if is_cuda else None
    
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'train_clean_loss': [], 'train_clean_acc': []}

    for epoch in range(num_epochs):
        for phase in ['train', 'val', 'train_clean']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            elif phase == 'val':
                model.eval()
                dataloader = val_loader
            else:
                model.eval()
                dataloader = train_clean_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloader:
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                # 1. Only clear gradients if we are actually training
                if phase == 'train':
                    optimizer.zero_grad()
                
                # 2. Forward Pass
                with torch.set_grad_enabled(phase == 'train'):
                    with autocast(device_type=device_type, enabled=is_cuda):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                    # 3. Backward Pass and Optimizations
                    if phase == 'train':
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

            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            elif phase == 'val':
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                scheduler.step(epoch_loss)
            elif phase == 'train_clean':
                history['train_clean_loss'].append(epoch_loss)
                history['train_clean_acc'].append(epoch_acc.item())

        val_acc = history['val_acc'][-1]
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train (Augmented) -> Loss: {history['train_loss'][-1]:.4f} | Acc: {history['train_acc'][-1]:.4f}")
        print(f"  Train (Clean)     -> Loss: {history['train_clean_loss'][-1]:.4f} | Acc: {history['train_clean_acc'][-1]:.4f}")
        print(f"  Val (Clean)       -> Loss: {history['val_loss'][-1]:.4f} | Acc: {val_acc:.4f}") 

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  [*] New best accuracy: {best_acc:.4f} saved to {save_path}")

    # POINT 3 FIX: Load the best state found during THIS specific fold before returning
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    return model, history

# --- 2. BLIND EVALUATION ---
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

# --- 3. THE K-FOLD STRATEGY (3-WAY SPLIT) ---
def cross_validate_with_test(full_dataset, train_ts, val_ts, model_fn, num_epochs=15, k_folds=5):
    """
    Executes a 5-Fold Stratified CV with a 3-way split (Train/Val/Test).
    Ensures each fold is balanced via Weighted Sampling and augmented via ApplyTransform.
    """
    strat_kfold = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=RANDOM_SEED)
    targets = np.array(full_dataset.targets)
    
    val_accuracies = []
    test_accuracies = []
    all_test_preds = []
    all_test_labels = []

    print(f"🌀 Starting Stratified {k_folds}-Fold (Train/Val/Test) Analysis...")

    for fold, (train_val_ids, test_ids) in enumerate(strat_kfold.split(np.zeros(len(targets)), targets)):
        print(f"\n{'='*20} FOLD {fold + 1} {'='*20}")

        # 1. 3-WAY SPLIT: Isolate Test (20%), then split remainder into Train (64%) and Val (16%)
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=0.2,
            stratify=targets[train_val_ids],
            random_state=RANDOM_SEED
        )

        # 2. APPLY TRANSFORM WRAPPERS
        # Train gets the 'heavy' augmentation; Val/Test stay clean
        train_data = ApplyTransform(Subset(full_dataset, train_ids), transform=train_ts)
        train_clean_data = ApplyTransform(Subset(full_dataset, train_ids), transform=val_ts)
        val_data = ApplyTransform(Subset(full_dataset, val_ids), transform=val_ts)
        test_data = ApplyTransform(Subset(full_dataset, test_ids), transform=val_ts)

        # 3. BALANCING: Create weighted sampler based ONLY on current training indices
        sampler = get_weighted_sampler(Subset(full_dataset, train_ids), full_dataset)

        # 4. CREATE LOADERS
        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2)
        train_clean_loader = DataLoader(train_clean_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        # 5. INITIALIZE COMPONENTS
        model = model_fn().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2)

        # 6. TRAIN & VALIDATE
        save_filename = f"best_model_fold_{fold+1}.pth"
        full_save_path = os.path.join(MODEL_DIR, save_filename)
        
        model, history = train_model(
            model, train_loader, val_loader, train_clean_loader, criterion, 
            optimizer, scheduler, save_path=full_save_path, num_epochs=num_epochs
        )
        val_accuracies.append(max(history['val_acc']))

        # 7. BLIND TEST (The Audit)
        print(f"Running Blind Test for Fold {fold+1}...")
        fold_test_acc, y_true, y_pred = evaluate_test_set(model, test_loader)
        test_accuracies.append(fold_test_acc)
        
        all_test_preds.extend(y_pred)
        all_test_labels.extend(y_true)
        print(f"Fold {fold+1} Test Acc: {fold_test_acc:.4f}")
        
        print(f"🧹 Cleaning up Fold {fold+1} memory...")
        del model, optimizer, scheduler, train_loader, train_clean_loader, val_loader, test_loader
        gc.collect()            # Python garbage collection
        torch.cuda.empty_cache() # Clear PyTorch's reserved VRAM

    # --- FINAL METRICS & CONFIDENCE INTERVALS ---
    display_final_results(val_accuracies, test_accuracies, all_test_labels, all_test_preds, CLASS_NAMES)
