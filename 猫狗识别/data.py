import os
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

from config import TRAIN_DIR, IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT, RANDOM_SEED


def get_file_paths_and_labels():
    files = [f for f in os.listdir(TRAIN_DIR) if f.endswith(".jpg")]
    paths = [os.path.join(TRAIN_DIR, f) for f in files]
    labels = [0 if f.startswith("cat") else 1 for f in files]
    return np.array(paths), np.array(labels)


def decode_and_resize(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


def create_datasets():
    paths, labels = get_file_paths_and_labels()

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels,
        test_size=VALIDATION_SPLIT,
        stratify=labels,
        random_state=RANDOM_SEED,
    )

    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    train_ds = train_ds.shuffle(buffer_size=len(train_paths), seed=RANDOM_SEED)
    train_ds = train_ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.cache()
    train_ds = train_ds.batch(BATCH_SIZE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    val_ds = val_ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.cache()
    val_ds = val_ds.batch(BATCH_SIZE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def get_data_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])
