import os
import numpy as np
import pandas as pd
import tensorflow as tf

from config import TEST_DIR, BEST_MODEL_PATH, SUBMISSION_PATH, IMG_SIZE


def load_test_images():
    files = sorted(
        [f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")],
        key=lambda x: int(os.path.splitext(x)[0]),
    )
    ids = [int(os.path.splitext(f)[0]) for f in files]
    paths = [os.path.join(TEST_DIR, f) for f in files]
    return ids, paths


def preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    return img


def main():
    model = tf.keras.models.load_model(BEST_MODEL_PATH)
    ids, paths = load_test_images()

    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(32).prefetch(tf.data.AUTOTUNE)

    predictions = model.predict(dataset)
    labels = (predictions.flatten() >= 0.5).astype(int)

    df = pd.DataFrame({"id": ids, "label": labels})
    df.to_csv(SUBMISSION_PATH, index=False)

    print(f"Predictions saved to: {SUBMISSION_PATH}")
    print(f"Total: {len(labels)}  Cat(0): {(labels == 0).sum()}  Dog(1): {(labels == 1).sum()}")
    print(f"Confidence - Mean: {predictions.mean():.4f}  Std: {predictions.std():.4f}")


if __name__ == "__main__":
    main()
