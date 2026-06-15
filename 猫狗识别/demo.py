import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from config import TEST_DIR, BEST_MODEL_PATH, IMG_SIZE


def load_and_preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img / 255.0


def main():
    model = tf.keras.models.load_model(BEST_MODEL_PATH)

    files = [f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")]
    selected = random.sample(files, 10)
    selected.sort(key=lambda x: int(os.path.splitext(x)[0]))

    paths = [os.path.join(TEST_DIR, f) for f in selected]
    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(10)

    preds = model.predict(dataset).flatten()

    fig, axes = plt.subplots(2, 5, figsize=(15, 7))
    for ax, path, prob in zip(axes.flat, paths, preds):
        raw_img = tf.io.decode_jpeg(tf.io.read_file(path)).numpy()
        ax.imshow(raw_img)
        label = "Dog" if prob >= 0.5 else "Cat"
        color = "green" if label == "Dog" else "red"
        ax.set_title(f"{label} ({prob:.2f})", color=color, fontsize=12)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("demo_predictions.png", dpi=150)
    plt.close()
    print("Saved to demo_predictions.png")


if __name__ == "__main__":
    main()
