
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from tensorflow.keras import layers, models


# --------------------------------------------------
# 1. GPU MEMORY CONFIGURATION
# --------------------------------------------------

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


# --------------------------------------------------
# 2. LOAD IMAGE PATHS
# --------------------------------------------------

def load_image_paths(folder):

    extensions = {".png", ".jpg", ".jpeg", ".bmp"}

    return sorted([
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in extensions
    ])


# --------------------------------------------------
# 3. LOAD IMAGES
# --------------------------------------------------

def load_dataset(paths, labels, img_size):

    images = []

    for path in paths:

        img = tf.keras.utils.load_img(
            path,
            target_size=(img_size, img_size)
        )

        img = tf.keras.utils.img_to_array(img) / 255.0

        images.append(img)

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=np.int32)
    )


# --------------------------------------------------
# 4. CUSTOM RESIDUAL BLOCK
# --------------------------------------------------

def residual_block(x, filters, stride=1):

    shortcut = x

    # First convolution
    x = layers.Conv2D(
        filters,
        kernel_size=3,
        strides=stride,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Second convolution
    x = layers.Conv2D(
        filters,
        kernel_size=3,
        strides=1,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    # Match shortcut dimensions when required
    if stride != 1 or shortcut.shape[-1] != filters:

        shortcut = layers.Conv2D(
            filters,
            kernel_size=1,
            strides=stride,
            padding="same",
            use_bias=False
        )(shortcut)

        shortcut = layers.BatchNormalization()(shortcut)

    # Residual connection
    x = layers.Add()([x, shortcut])

    x = layers.ReLU()(x)

    return x


# --------------------------------------------------
# 5. BUILD CUSTOM RESNET FROM SCRATCH
# --------------------------------------------------

def build_resnet(img_size=256):

    inputs = layers.Input(
        shape=(img_size, img_size, 3)
    )

    # Initial convolution
    x = layers.Conv2D(
        32,
        kernel_size=7,
        strides=2,
        padding="same",
        use_bias=False
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPooling2D(
        pool_size=3,
        strides=2,
        padding="same"
    )(x)

    # Residual Stage 1
    x = residual_block(x, 32)
    x = residual_block(x, 32)

    # Residual Stage 2
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 64)

    # Residual Stage 3
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128)

    # Residual Stage 4
    x = residual_block(x, 256, stride=2)
    x = residual_block(x, 256)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="defect_probability"
    )(x)

    return models.Model(
        inputs,
        outputs,
        name="custom_resnet"
    )


# --------------------------------------------------
# 6. SAVE CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(y_true, y_pred, out_path):

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Custom ResNet Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Good", "Defect"])
    ax.set_yticklabels(["Good", "Defect"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# --------------------------------------------------
# 7. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/mvtec_ad"
    )

    parser.add_argument(
        "--category",
        type=str,
        default="bottle"
    )

    parser.add_argument(
        "--img_size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16
    )

    args = parser.parse_args()

    cat_dir = Path(args.data_dir) / args.category

    # ----------------------------------------------
    # TRAIN DATA
    # ----------------------------------------------

    train_paths = []
    train_labels = []

    train_dir = cat_dir / "train"

    for sub in sorted(train_dir.iterdir()):

        if not sub.is_dir():
            continue

        paths = load_image_paths(sub)

        label = 0 if sub.name == "good" else 1

        train_paths.extend(paths)
        train_labels.extend([label] * len(paths))

    if not train_paths:
        raise FileNotFoundError("Training images not found")

    print("Loading training images...")

    x_train, y_train = load_dataset(
        train_paths,
        train_labels,
        args.img_size
    )

    print("Training shape:", x_train.shape)

    # ----------------------------------------------
    # TEST DATA
    # ----------------------------------------------

    test_paths = []
    test_labels = []

    test_dir = cat_dir / "test"

    for sub in sorted(test_dir.iterdir()):

        if not sub.is_dir():
            continue

        paths = load_image_paths(sub)

        label = 0 if sub.name == "good" else 1

        test_paths.extend(paths)
        test_labels.extend([label] * len(paths))

    x_test, y_test = load_dataset(
        test_paths,
        test_labels,
        args.img_size
    )

    # ----------------------------------------------
    # BUILD RESNET
    # ----------------------------------------------

    model = build_resnet(args.img_size)

    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    # ----------------------------------------------
    # CALLBACKS
    # ----------------------------------------------

    checkpoint_dir = Path("checkpoints")
    output_dir = Path("outputs")

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        checkpoint_dir /
        f"{args.category}_resnet.keras"
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]

    # ----------------------------------------------
    # TRAIN MODEL
    # ----------------------------------------------

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks
    )

    # ----------------------------------------------
    # EVALUATION
    # ----------------------------------------------

    probabilities = model.predict(
        x_test,
        batch_size=args.batch_size
    ).ravel()

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Good", "Defect"],
            zero_division=0
        )
    )

    if len(np.unique(y_test)) == 2:

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        print(f"Test AUROC: {auc:.4f}")

    save_confusion_matrix(
        y_test,
        predictions,
        output_dir / f"{args.category}_resnet_cm.png"
    )

    # ----------------------------------------------
    # SAVE TRAINING HISTORY
    # ----------------------------------------------

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)

    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")

    plt.title("Training Loss")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")

    plt.title("Training Accuracy")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir / f"{args.category}_resnet_training.png"
    )

    plt.close()

    print("\nModel saved:", checkpoint_path)


if __name__ == "__main__":
    main()
