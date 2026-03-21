import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

# Local application imports
from config import CLASS_NAMES, DEVICE

def display_final_results(val_accuracies, test_accuracies, all_labels, all_preds, class_names):
    """
    Called by train.py after K-Fold completion.
    Provides statistical validation and the aggregate confusion matrix.
    """
    # 1. Statistical Summary (95% Confidence Interval)
    mean_test_acc = np.mean(test_accuracies)
    sem = stats.sem(test_accuracies)
    # Using t-distribution for small sample size (k=5)
    ci_bound = sem * stats.t.ppf((1 + 0.95) / 2., len(test_accuracies) - 1)

    print("\n" + "="*50)
    print("🚀 FINAL CROSS-VALIDATION SUMMARY")
    print("="*50)
    print(f"Mean Val Accuracy:  {np.mean(val_accuracies):.2%}")
    print(f"Mean Test Accuracy: {mean_test_acc:.2%} ± {ci_bound:.2%} (95% CI)")
    print("="*50)

    # 2. Aggregate Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Aggregate Confusion Matrix (Overall Project Performance)")
    plt.ylabel("Actual Building")
    plt.xlabel("Predicted Building")
    plt.savefig("confusion_matrix.png", bbox_inches='tight')
    print("✅ Confusion matrix saved to confusion_matrix.png")
    plt.show()

    # 3. Detailed Report
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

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
    print("Inference module loaded. Use train.py to start the training process.")