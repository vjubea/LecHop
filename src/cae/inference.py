"""
CAE Inference — Anomaly Detection for Building Photo Validation

Typical call flow (from the main app)
--------------------------------------
1.  model, threshold = load_cae()
2.  is_valid, error, embedding = is_valid_building_image(model, threshold, image_path)
3.  If is_valid → pass image to ResNet50 classifier
    Else        → reject and prompt the user to re-take the photo

Optional: class centroids in latent space
------------------------------------------
The 256-d `embedding` from `get_reconstruction_error` can be compared to
per-class centroids via `build_embedding_index` + `nearest_building` in this
module. The production web API uses a separate ResNet-feature logistic gate
instead; CAE recon error is mainly for experiments and `eval_cae_vs_pets.py`.
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from cae.model import ConvolutionalAutoencoder, LATENT_DIM
from config import DEVICE, CAE_MODEL_PATH, CAE_THRESHOLD_PATH


# Images fed to the CAE are raw [0, 1] — no ImageNet normalisation
_CAE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------
def load_cae(
    model_path: str = CAE_MODEL_PATH,
    threshold_path: str = CAE_THRESHOLD_PATH,
):
    """
    Load the trained CAE and its anomaly threshold.

    Returns
    -------
    model     : ConvolutionalAutoencoder (eval mode, on DEVICE)
    threshold : float — reconstruction MSE above this value → anomaly
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"CAE weights not found at {model_path}. "
            "Run train_cae.py first."
        )
    if not os.path.exists(threshold_path):
        raise FileNotFoundError(
            f"CAE threshold not found at {threshold_path}. "
            "Run train_cae.py first."
        )

    model = ConvolutionalAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    threshold = float(np.load(threshold_path))
    return model, threshold


# ------------------------------------------------------------------
# Core inference
# ------------------------------------------------------------------
def get_reconstruction_error(
    model: ConvolutionalAutoencoder,
    image_tensor: torch.Tensor,
):
    """
    Compute the per-image reconstruction MSE and latent embedding.

    Parameters
    ----------
    image_tensor : [C, H, W] float tensor in [0, 1] (output of _CAE_TRANSFORM)

    Returns
    -------
    error     : float — MSE between input and reconstruction
    embedding : np.ndarray, shape (LATENT_DIM,)
    """
    model.eval()
    with torch.no_grad():
        x = image_tensor.unsqueeze(0).to(DEVICE)           # [1, C, H, W]
        recon, z = model(x)
        error = F.mse_loss(recon, x).item()
    return error, z.squeeze(0).cpu().numpy()


def is_valid_building_image(
    model: ConvolutionalAutoencoder,
    threshold: float,
    image_path: str,
):
    """
    Decide whether an image is a valid campus building photo.

    Returns
    -------
    is_valid  : bool   — True if the image passes the anomaly gate
    error     : float  — raw reconstruction MSE (useful for logging)
    embedding : np.ndarray shape (LATENT_DIM,) — latent vector for
                downstream nearest-building matching if needed
    """
    img = Image.open(image_path).convert("RGB")
    tensor = _CAE_TRANSFORM(img)
    error, embedding = get_reconstruction_error(model, tensor)
    is_valid = error <= threshold
    return is_valid, error, embedding


def is_valid_building_tensor(
    model: ConvolutionalAutoencoder,
    threshold: float,
    image_tensor: torch.Tensor,
):
    """
    Same as is_valid_building_image but accepts a pre-loaded tensor.
    Useful when the image is already in memory (e.g. from a live camera feed).
    """
    error, embedding = get_reconstruction_error(model, image_tensor)
    return error <= threshold, error, embedding


# ------------------------------------------------------------------
# Optional: build an embedding index for nearest-neighbour matching
# ------------------------------------------------------------------
def build_embedding_index(
    model: ConvolutionalAutoencoder,
    data_loader,
    class_names: list,
):
    """
    Compute mean embeddings per building class from a DataLoader.

    Returns
    -------
    index : dict  {class_name: np.ndarray(LATENT_DIM)}
            One centroid per building class, averaged over all training images.
    """
    model.eval()
    from collections import defaultdict
    sums   = defaultdict(lambda: np.zeros(LATENT_DIM))
    counts = defaultdict(int)

    with torch.no_grad():
        for imgs, labels in data_loader:
            imgs = imgs.to(DEVICE)
            _, embeddings = model(imgs)
            embeddings = embeddings.cpu().numpy()
            for emb, lbl in zip(embeddings, labels.numpy()):
                name = class_names[lbl]
                sums[name]   += emb
                counts[name] += 1

    return {name: sums[name] / counts[name] for name in sums}


def nearest_building(
    embedding: np.ndarray,
    index: dict,
):
    """
    Find the closest building to a query embedding using cosine similarity.

    Returns
    -------
    best_name : str   — class name of the nearest building
    distance  : float — cosine distance (0=identical, 2=opposite)
    """
    best_name = None
    best_sim  = -float("inf")

    q = embedding / (np.linalg.norm(embedding) + 1e-8)
    for name, centroid in index.items():
        c   = centroid / (np.linalg.norm(centroid) + 1e-8)
        sim = float(np.dot(q, c))
        if sim > best_sim:
            best_sim  = sim
            best_name = name

    return best_name, 1.0 - best_sim  # cosine distance


# ------------------------------------------------------------------
# Quick smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python cae_inference.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    model, threshold = load_cae()
    is_valid, error, _ = is_valid_building_image(model, threshold, image_path)

    print(f"Image        : {image_path}")
    print(f"Recon error  : {error:.6f}")
    print(f"Threshold    : {threshold:.6f}")
    print(f"Decision     : {'VALID building' if is_valid else 'ANOMALY — rejected'}")
