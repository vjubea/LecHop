import os
import torch

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================
ROOT_DIR = "."
DATA_DIR = os.path.join(ROOT_DIR, "img_data", "campus_images_top4")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

# Ensure the models directory exists immediately
os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================
# 2. DYNAMIC CLASS DISCOVERY
# ==========================================
if os.path.exists(DATA_DIR):
    # os.listdir(DATA_DIR) gets all files/folders
    # os.path.isdir filters to only keep the folders (buildings)
    # sorted() is CRITICAL for index-to-class consistency
    CLASS_NAMES = sorted([
        f for f in os.listdir(DATA_DIR) 
        if os.path.isdir(os.path.join(DATA_DIR, f))
    ])
    NUM_CLASSES = len(CLASS_NAMES)
else:
    CLASS_NAMES = []
    NUM_CLASSES = 0
    print(f"🚨 Warning: DATA_DIR not found at {DATA_DIR}")

# ==========================================
# 3. HYPERPARAMETERS & REPRODUCIBILITY
# ==========================================
# Use this seed in StratifiedKFold(random_state=RANDOM_SEED) to lock your folds
RANDOM_SEED = 42 
BATCH_SIZE = 16
K_FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#print(f"🚀 Project initialized on: {DEVICE}")
# Image size for ResNet50
IMG_SIZE = 224