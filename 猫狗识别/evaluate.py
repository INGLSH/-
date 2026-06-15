import os
import torch
import torch.cuda.amp as amp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

from config import BEST_MODEL_PATH, LOG_DIR
from data import create_dataloaders
from model import build_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        with amp.autocast():
            outputs = model(images).squeeze(1)

        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    return np.array(all_probs), np.array(all_labels)


def plot_confusion_matrix(cm, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    plt.colorbar(im, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Cat", "Dog"])
    ax.set_yticklabels(["Cat", "Dog"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return roc_auc


def plot_prediction_distribution(y_prob, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y_prob[y_prob < 0.5], bins=50, alpha=0.7, label="Cat", color="blue")
    ax.hist(y_prob[y_prob >= 0.5], bins=50, alpha=0.7, label="Dog", color="orange")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)

    _, val_loader = create_dataloaders()

    y_prob, y_true = collect_predictions(model, val_loader, device)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = plot_roc_curve(y_true, y_prob, os.path.join(LOG_DIR, "roc_curve.png"))
    plot_confusion_matrix(cm, os.path.join(LOG_DIR, "confusion_matrix.png"))
    plot_prediction_distribution(y_prob, os.path.join(LOG_DIR, "pred_distribution.png"))

    report = classification_report(y_true, y_pred, target_names=["Cat", "Dog"])

    lines = [
        "Evaluation Results",
        "=" * 40,
        f"Accuracy:  {acc:.4f}",
        f"Precision: {prec:.4f}",
        f"Recall:    {rec:.4f}",
        f"F1 Score:  {f1:.4f}",
        f"AUC:       {roc_auc:.4f}",
        "",
        "Confusion Matrix:",
        str(cm),
        "",
        "Classification Report:",
        report,
    ]
    text = "\n".join(lines)

    report_path = os.path.join(LOG_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(text)

    print(text)
    print(f"\nReport saved to: {report_path}")
    print(f"Plots saved to: {LOG_DIR}")


if __name__ == "__main__":
    main()
