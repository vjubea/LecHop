import os
import torch

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================
# Anchor to repo root (parent of this file's directory) so scripts work whether
# you run from project-group-99/ or project-group-99/src/.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_SRC_DIR)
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
BATCH_SIZE = 32       # RTX 3060 12GB can comfortably handle 32 with ResNet50
NUM_WORKERS = 4       # 16 vCPUs available; 4 is a safe balance
K_FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Image size for ResNet50
IMG_SIZE = 224

# ==========================================
# 4. CAE (CONVOLUTIONAL AUTOENCODER) CONFIG
# ==========================================
CAE_LATENT_DIM = 256
CAE_MODEL_PATH = os.path.join(MODEL_DIR, "cae_best.pth")
CAE_THRESHOLD_PATH = os.path.join(MODEL_DIR, "cae_threshold.npy")