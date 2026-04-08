import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASS_NAMES, DEVICE

def display_final_results(
    val_accuracies,
    test_accuracies,
    all_labels,
    all_preds,
    class_names,
    confusion_matrix_path: str | None = None,
    matrix_title: str = "Aggregate Confusion Matrix (Overall Project Performance)",
    show_plot: bool = False,
):
    """
    Called by train.py after K-Fold completion.
    Provides statistical validation and the aggregate confusion matrix.
    If confusion_matrix_path is None, saves to ./confusion_matrix.png (legacy).
    """
    mean_test_acc = np.mean(test_accuracies)
    sem = stats.sem(test_accuracies)
    ci_bound = sem * stats.t.ppf((1 + 0.95) / 2., len(test_accuracies) - 1)

    print("\n" + "=" * 50)
    print("FINAL CROSS-VALIDATION SUMMARY")
    print("=" * 50)
    print(f"Mean Val Accuracy:  {np.mean(val_accuracies):.2%}")
    print(f"Mean Test Accuracy: {mean_test_acc:.2%} ± {ci_bound:.2%} (95% CI)")
    print("=" * 50)

    out_path = confusion_matrix_path or "confusion_matrix.png"
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title(matrix_title)
    plt.ylabel("Actual Building")
    plt.xlabel("Predicted Building")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Confusion matrix saved to {out_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()

    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    return {
        "mean_val_acc": float(np.mean(val_accuracies)),
        "mean_test_acc": float(mean_test_acc),
        "ci95_half_width": float(ci_bound),
        "fold_test_accs": [float(x) for x in test_accuracies],
    }

# To be used for single-image inference in the future
def predict_single_image(model, image_path, transform):
    """
    Use this to test a single photo taken from your phone.
    """
    model.eval()
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)

    predicted_class = CLASS_NAMES[predicted_idx.item()]
    print(f"Prediction: {predicted_class} ({confidence.item():.2%})")
    
    return predicted_class, confidence.item()


if __name__ == "__main__":
    print("Running Smoke Test for Evaluation Module...")
    
    # 1. Create Dummy Data (Simulating 5 Folds)
    fake_val_accs = [0.82, 0.85, 0.88, 0.84, 0.86]
    fake_test_accs = [0.80, 0.83, 0.87, 0.81, 0.84]
    
    # 2. Create Dummy Labels/Preds (3 Classes)
    # 0: Tory, 1: Azrieli, 2: Library
    # Let's pretend the model missed a few Tory Building shots
    fake_labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    fake_preds  = [0, 0, 1, 1, 1, 1, 2, 2, 0] 
    fake_classes = ["Tory_Building", "Azrieli_Theatre", "Library"]

    try:
        results = display_final_results(
            val_accuracies=fake_val_accs,
            test_accuracies=fake_test_accs,
            all_labels=fake_labels,
            all_preds=fake_preds,
            class_names=fake_classes,
            confusion_matrix_path="smoke_test_cm.png",
            show_plot=True # This will pop up a window to verify the colors
        )
        print("\nSmoke Test Passed: Statistics calculated and Matrix saved.")
        
    except Exception as e:
        print(f"\nSmoke Test Failed: {e}")