import os
import random
import torch
import torch.cuda.amp as amp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from config import TEST_DIR, BEST_MODEL_PATH, IMG_SIZE
from model import build_model


def load_model(device):
    model = build_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(path):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)


@torch.no_grad()
def predict_image(model, path, device):
    tensor = preprocess_image(path).to(device)
    with amp.autocast():
        output = model(tensor).squeeze(1)
    prob = torch.sigmoid(output).item()
    return prob


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    files = [f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")]
    selected = random.sample(files, 10)
    selected.sort(key=lambda x: int(os.path.splitext(x)[0]))

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))

    for ax, fname in zip(axes.flat, selected):
        path = os.path.join(TEST_DIR, fname)
        prob = predict_image(model, path, device)

        img = Image.open(path).convert("RGB")
        ax.imshow(img)

        label = "Dog" if prob >= 0.5 else "Cat"
        conf = prob if prob >= 0.5 else 1 - prob
        color = "green" if label == "Dog" else "red"
        ax.set_title(f"{label} ({conf:.1%})", color=color, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Demo Predictions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig("demo_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved to demo_predictions.png")


if __name__ == "__main__":
    main()
