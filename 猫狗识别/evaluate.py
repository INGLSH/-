import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

from config import BEST_MODEL_PATH, LOG_DIR, TRAIN_DIR, IMG_SIZE, VALIDATION_SPLIT, RANDOM_SEED


def get_validation_data():
    from sklearn.model_selection import train_test_split

    files = os.listdir(TRAIN_DIR)
    paths, labels = [], []
    for f in files:
        if not f.endswith(".jpg"):
            continue
        paths.append(os.path.join(TRAIN_DIR, f))
        labels.append(0 if f.startswith("cat") else 1)

    paths, labels = np.array(paths), np.array(labels)
    _, val_paths, _, val_labels = train_test_split(
        paths, labels,
        test_size=VALIDATION_SPLIT,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    return val_paths, val_labels


def preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    return img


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


def main():
    model = tf.keras.models.load_model(BEST_MODEL_PATH)
    val_paths, val_labels = get_validation_data()

    dataset = tf.data.Dataset.from_tensor_slices(val_paths)
    dataset = dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(32).prefetch(tf.data.AUTOTUNE)

    y_prob = model.predict(dataset).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(val_labels, y_pred)
    prec = precision_score(val_labels, y_pred)
    rec = recall_score(val_labels, y_pred)
    f1 = f1_score(val_labels, y_pred)
    cm = confusion_matrix(val_labels, y_pred)
    roc_auc = plot_roc_curve(val_labels, y_prob, os.path.join(LOG_DIR, "roc_curve.png"))
    plot_confusion_matrix(cm, os.path.join(LOG_DIR, "confusion_matrix.png"))

    report = classification_report(val_labels, y_pred, target_names=["Cat", "Dog"])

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
