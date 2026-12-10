import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Required for headless SSH servers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
import tensorflow as tf
from tensorflow.keras import layers, models

# Prevent TensorFlow from hogging all VRAM on the shared Shavak GPU
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


def load_image_paths(folder: Path):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def load_images(paths, img_size=256):
    imgs = []
    for p in paths:
        img = tf.keras.utils.load_img(p, target_size=(img_size, img_size))
        arr = tf.keras.utils.img_to_array(img) / 255.0
        imgs.append(arr)
    return np.array(imgs, dtype=np.float32)


def build_autoencoder(img_size=256):
    inputs = layers.Input(shape=(img_size, img_size, 3))

    # Encoder
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, strides=2, padding="same", activation="relu")(x)
    encoded = layers.BatchNormalization()(x)

    # Decoder
    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Conv2DTranspose(3, 3, strides=2, padding="same", activation="sigmoid")(x)

    return models.Model(inputs, outputs, name="mvtec_cae")


def ssim_mse_loss(y_true, y_pred):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    ssim = tf.reduce_mean(1.0 - tf.image.ssim(y_true, y_pred, max_val=1.0))
    return 0.5 * mse + 0.5 * ssim


def save_heatmap(orig, recon, error_map, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig)
    axes[0].set_title("Original (Defective)")
    axes[1].imshow(recon)
    axes[1].set_title("Reconstruction")
    axes[2].imshow(error_map, cmap="hot")
    axes[2].set_title("Anomaly Heatmap")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/mvtec_ad")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    cat_dir = Path(args.data_dir) / args.category
    train_paths = load_image_paths(cat_dir / "train" / "good")
    if not train_paths:
        raise FileNotFoundError(f"No training images found in {cat_dir / 'train' / 'good'}")

    print(f"[{args.category}] Loading {len(train_paths)} normal training images...")
    x_train = load_images(train_paths, args.img_size)

    model = build_autoencoder(args.img_size)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=ssim_mse_loss)

    ckpt_path = Path("checkpoints") / f"{args.category}_cae.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True, monitor="val_loss"),
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor="val_loss"),
    ]

    model.fit(
        x_train, x_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
    )

    # Evaluate on test set (good = 0, defect = 1)
    test_dir = cat_dir / "test"
    test_paths, y_true = [], []
    for sub in sorted(test_dir.iterdir()):
        if not sub.is_dir():
            continue
        paths = load_image_paths(sub)
        label = 0 if sub.name == "good" else 1
        test_paths.extend(paths)
        y_true.extend([label] * len(paths))

    x_test = load_images(test_paths, args.img_size)
    recons = model.predict(x_test, batch_size=args.batch_size)

    # Pixel-wise L1 error -> image-level anomaly score (99th percentile catches localized defects)
    error_maps = np.mean(np.abs(x_test - recons), axis=-1)
    scores = np.percentile(error_maps.reshape(len(x_test), -1), 99, axis=1)

    auroc = roc_auc_score(y_true, scores)
    print(f"\n[{args.category}] Test Image-Level AUROC: {auroc:.4f}")

    # Save a sample heatmap for the highest-scoring defective image
    defect_indices = [i for i, y in enumerate(y_true) if y == 1]
    if defect_indices:
        idx = max(defect_indices, key=lambda i: scores[i])
        out_img = Path("outputs") / f"{args.category}_sample_heatmap.png"
        save_heatmap(x_test[idx], recons[idx], error_maps[idx], out_img)
        print(f"Saved sample heatmap to {out_img}")


if __name__ == "__main__":
    main()