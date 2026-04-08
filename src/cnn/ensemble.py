import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os
import torch
import torch.nn.functional as F
from PIL import Image

from config import DEVICE, CLASS_NAMES, K_FOLDS, MODEL_DIR, NUM_CLASSES, DATA_DIR
from cnn.model import get_carleton_model
from data_loader import prepare_carleton_dataloaders

def load_ensemble(num_folds=5):
    """Loads all saved fold models into a list."""
    models = []
    print(f"Loading {num_folds} models for the ensemble...")
    
    for fold in range(1, num_folds + 1):
        save_filename = f"best_model_fold_{fold}.pth"
        full_path = os.path.join(MODEL_DIR, save_filename)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Missing {full_path}!")
            
        # Initialize a fresh model structure
        model = get_carleton_model(num_classes=NUM_CLASSES)
        
        # Load the specific fold's weights safely mapping to your device
        model.load_state_dict(torch.load(full_path, map_location=DEVICE))
        model.to(DEVICE)
        
        # CRITICAL: Set to evaluation mode to disable Dropout
        model.eval() 
        
        models.append(model)
        print(f"Loaded Fold {fold} weights.")
        
    return models

def predict_with_ensemble(models, image_path, transform):
    """Passes an image through all models and averages their probabilities."""
    # 1. Load and format the image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    # Initialize a tensor to hold the sum of probabilities
    ensemble_probs = torch.zeros(1, NUM_CLASSES).to(DEVICE)
    
    print(f"\nAnalyzing: {image_path}")
    
    # 2. Get predictions from each model
    with torch.no_grad():
        for i, model in enumerate(models):
            outputs = model(image_tensor)
            probs = F.softmax(outputs, dim=1)
            ensemble_probs += probs
            
            # Print what each individual fold thought (fun for debugging/demos)
            fold_pred = CLASS_NAMES[torch.argmax(probs, dim=1).item()]
            print(f"   Fold {i+1} votes: {fold_pred} ({torch.max(probs).item():.2%})")
            
    # 3. Average the probabilities by dividing by the number of models
    ensemble_probs /= len(models)
    
    # 4. Extract the final ensemble decision
    final_confidence, final_idx = torch.max(ensemble_probs, 1)
    final_class = CLASS_NAMES[final_idx.item()]
    
    print("-" * 40)
    print(f"FINAL ENSEMBLE DECISION: {final_class}")
    print(f"Overall Confidence:      {final_confidence.item():.2%}")
    print("-" * 40)
    
    return final_class, final_confidence.item()

if __name__ == "__main__":
    # We only need the validation transform (val_ts) for inference
    _, _, val_ts = prepare_carleton_dataloaders(DATA_DIR)
    
    try:
        # 1. Load the "Council of 5"
        ensemble_models = load_ensemble(num_folds=K_FOLDS)
        
        # 2. Set the path to a test image on your computer
        # UPDATE THIS STRING TO A REAL IMAGE PATH
        sample_image = os.path.join(DATA_DIR, "Tory_Building", "ToryBuilding_010.jpg")
        
        if os.path.exists(sample_image):
            predict_with_ensemble(ensemble_models, sample_image, val_ts)
        else:
            print(f"\nWarning: setup successful, but could not find the image: '{sample_image}'")
            print("Please update the 'sample_image' variable on line 64 to test it!")
            
    except Exception as e:
        print(f"\nERROR: Ensemble Setup Failed: {e}")