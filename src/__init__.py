# Local application imports
from config import DATA_DIR, K_FOLDS
from data_loader import prepare_carleton_dataloaders
from model_builder import get_carleton_model
from train import cross_validate_with_test

if __name__ == "__main__":
    # 1. Get the Full Dataset
    full_dataset, train_ts, val_ts = prepare_carleton_dataloaders(DATA_DIR)
    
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
        train_ts=train_ts,
        val_ts=val_ts,
        model_fn=model_factory,
        num_epochs=50,  # ceiling; early stopping (patience=15) will terminate each fold sooner
        k_folds=K_FOLDS,
    )
