import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from config import (
    CHECKPOINT_DIR, LOG_DIR, BEST_MODEL_PATH,
    EPOCHS,
)
from data import create_datasets
from model import build_model


def setup_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU available: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"  {gpu}")
    else:
        print("WARNING: No GPU detected, training will be slow on CPU!")
    return bool(gpus)


def plot_training_history(history, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["loss"], label="train")
    ax1.plot(history.history["val_loss"], label="val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history.history["accuracy"], label="train")
    ax2.plot(history.history["val_accuracy"], label="val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close()


def main():
    has_gpu = setup_gpu()

    if has_gpu:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    train_ds, val_ds = create_datasets()

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, "epoch_{epoch:02d}.h5"),
            save_best_only=False,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(LOG_DIR, "training_log.csv"),
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_training_history(history, LOG_DIR)

    train_acc = history.history["accuracy"][-1]
    val_acc = history.history["val_accuracy"][-1]
    train_loss = history.history["loss"][-1]
    val_loss = history.history["val_loss"][-1]
    best_val_acc = max(history.history["val_accuracy"])
    best_epoch = history.history["val_accuracy"].index(best_val_acc) + 1

    print(f"\nFinal Train Accuracy: {train_acc:.4f}  Loss: {train_loss:.4f}")
    print(f"Final Val   Accuracy: {val_acc:.4f}  Loss: {val_loss:.4f}")
    print(f"Best  Val   Accuracy: {best_val_acc:.4f} (epoch {best_epoch})")
    print(f"Model saved to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
