import os
import random
import torch
import torch.cuda.amp as amp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from config import (
    TEST_DIR, BEST_MODEL_PATH, SUBMISSION_PATH,
    IMG_SIZE, LOG_DIR,
)
from data import create_test_dataloader
from model import build_model


def load_model(device):
    model = build_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_all(model, loader, device):
    all_probs, all_ids = [], []

    for images, ids in loader:
        images = images.to(device, non_blocking=True)

        with amp.autocast():
            outputs = model(images).squeeze(1)

        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs.extend(probs)
        all_ids.extend(ids.numpy())

    return np.array(all_ids), np.array(all_probs)


def plot_random_predictions(test_dir, ids, probs, n=10, save_path="demo_predictions.png"):
    indices = random.sample(range(len(ids)), n)
    indices.sort()

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flat

    inv_normalize = transforms.Compose([
        transforms.Normalize(mean=[0., 0., 0.], std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
    ])

    for ax, idx in zip(axes, indices):
        img_id = ids[idx]
        prob = probs[idx]
        fname = f"{img_id}.jpg"
        path = os.path.join(test_dir, fname)

        img = Image.open(path).convert("RGB")
        ax.imshow(img)

        label = "Dog" if prob >= 0.5 else "Cat"
        conf = prob if prob >= 0.5 else 1 - prob
        color = "green" if label == "Dog" else "red"
        ax.set_title(f"{label} ({conf:.1%})", color=color, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Test Set Predictions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Predictions visualization saved to: {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    loader = create_test_dataloader()

    ids, probs = predict_all(model, loader, device)
    labels = (probs >= 0.5).astype(int)

    df = pd.DataFrame({"id": ids, "label": labels})
    df.to_csv(SUBMISSION_PATH, index=False)

    print(f"Predictions saved to: {SUBMISSION_PATH}")
    print(f"Total: {len(labels)}  Cat(0): {(labels == 0).sum()}  Dog(1): {(labels == 1).sum()}")
    print(f"Confidence - Mean: {probs.mean():.4f}  Std: {probs.std():.4f}")

    vis_path = os.path.join(LOG_DIR, "demo_predictions.png")
    plot_random_predictions(TEST_DIR, ids, probs, n=10, save_path=vis_path)


if __name__ == "__main__":
    main()
