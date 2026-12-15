
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from tensorflow.keras import layers, models


# ==================================================
# 1. GPU CONFIGURATION
# ==================================================

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


# ==================================================
# 2. LOAD IMAGE PATHS
# ==================================================

def load_image_paths(folder):

    extensions = {".png", ".jpg", ".jpeg", ".bmp"}

    return sorted([
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in extensions
    ])


# ==================================================
# 3. LOAD IMAGES
# ==================================================

def load_images(paths, img_size=256):

    images = []

    for path in paths:

        img = tf.keras.utils.load_img(
            path,
            target_size=(img_size, img_size)
        )

        img = tf.keras.utils.img_to_array(img) / 255.0

        images.append(img)

    return np.array(images, dtype=np.float32)


# ==================================================
# 4. BUILD VAE ENCODER
# ==================================================

def build_encoder(img_size=256, latent_dim=256):

    inputs = layers.Input(
        shape=(img_size, img_size, 3)
    )

    x = inputs

    # Convolutional feature extraction
    for filters in [32, 64, 128, 256]:

        x = layers.Conv2D(
            filters,
            kernel_size=3,
            strides=2,
            padding="same",
            use_bias=False
        )(x)

        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.Flatten()(x)

    x = layers.Dense(512, activation="relu")(x)

    # Latent distribution parameters
    z_mean = layers.Dense(
        latent_dim,
        name="z_mean"
    )(x)

    z_log_var = layers.Dense(
        latent_dim,
        name="z_log_var"
    )(x)

    return models.Model(
        inputs,
        [z_mean, z_log_var],
        name="vae_encoder"
    )


# ==================================================
# 5. REPARAMETERIZATION TRICK
# ==================================================

def sampling(z_mean, z_log_var):

    epsilon = tf.random.normal(
        shape=tf.shape(z_mean)
    )

    return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# ==================================================
# 6. BUILD VAE DECODER
# ==================================================

def build_decoder(img_size=256, latent_dim=256):

    inputs = layers.Input(
        shape=(latent_dim,)
    )

    # 256 -> 16 x 16 feature map
    x = layers.Dense(
        16 * 16 * 256,
        activation="relu"
    )(inputs)

    x = layers.Reshape((16, 16, 256))(x)

    # Upsampling
    for filters in [128, 64, 32]:

        x = layers.Conv2DTranspose(
            filters,
            kernel_size=3,
            strides=2,
            padding="same",
            use_bias=False
        )(x)

        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    # Final reconstruction
    outputs = layers.Conv2DTranspose(
        3,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="sigmoid"
    )(x)

    return models.Model(
        inputs,
        outputs,
        name="vae_decoder"
    )


# ==================================================
# 7. CUSTOM VARIATIONAL AUTOENCODER
# ==================================================

@tf.keras.utils.register_keras_serializable(package="MVTec")

class VariationalAutoencoder(tf.keras.Model):

    def __init__(
        self,
        encoder,
        decoder,
        beta=0.0001,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta

        self.total_loss_tracker = tf.keras.metrics.Mean(
            name="loss"
        )

        self.reconstruction_tracker = tf.keras.metrics.Mean(
            name="reconstruction_loss"
        )

        self.kl_tracker = tf.keras.metrics.Mean(
            name="kl_loss"
        )

    @property
    def metrics(self):

        return [
            self.total_loss_tracker,
            self.reconstruction_tracker,
            self.kl_tracker
        ]

    def call(self, inputs, training=False):

        z_mean, z_log_var = self.encoder(
            inputs,
            training=training
        )

        if training:
            z = sampling(z_mean, z_log_var)
        else:
            # Deterministic reconstruction during testing
            z = z_mean

        reconstruction = self.decoder(
            z,
            training=training
        )

        return reconstruction

    # ----------------------------------------------
    # VAE LOSS
    # ----------------------------------------------

    def calculate_losses(self, x, reconstruction):

        # MSE reconstruction loss
        mse = tf.reduce_mean(
            tf.square(x - reconstruction),
            axis=[1, 2, 3]
        )

        # SSIM reconstruction loss
        ssim = 1.0 - tf.image.ssim(
            x,
            reconstruction,
            max_val=1.0
        )

        reconstruction_loss = (
            0.5 * mse + 0.5 * ssim
        )

        # KL divergence
        z_mean, z_log_var = self.encoder(
            x,
            training=False
        )

        kl_loss = -0.5 * tf.reduce_sum(
            1 + z_log_var
            - tf.square(z_mean)
            - tf.exp(z_log_var),
            axis=1
        )

        total_loss = tf.reduce_mean(
            reconstruction_loss + self.beta * kl_loss
        )

        return (
            total_loss,
            tf.reduce_mean(reconstruction_loss),
            tf.reduce_mean(kl_loss)
        )

    # ----------------------------------------------
    # TRAINING STEP
    # ----------------------------------------------

    def train_step(self, data):

        x, y, sample_weight = tf.keras.utils.unpack_x_y_sample_weight(data)

        if y is not None:
            x = y

        with tf.GradientTape() as tape:

            reconstruction = self(x, training=True)

            total_loss, recon_loss, kl_loss = (
                self.calculate_losses(x, reconstruction)
            )

        gradients = tape.gradient(
            total_loss,
            self.trainable_variables
        )

        self.optimizer.apply_gradients(
            zip(gradients, self.trainable_variables)
        )

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_tracker.update_state(recon_loss)
        self.kl_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_tracker.result(),
            "kl_loss": self.kl_tracker.result()
        }

    # ----------------------------------------------
    # VALIDATION STEP
    # ----------------------------------------------

    def test_step(self, data):

        x, y, sample_weight = tf.keras.utils.unpack_x_y_sample_weight(data)

        if y is not None:
            x = y

        reconstruction = self(x, training=False)

        total_loss, recon_loss, kl_loss = (
            self.calculate_losses(x, reconstruction)
        )

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_tracker.update_state(recon_loss)
        self.kl_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_tracker.result(),
            "kl_loss": self.kl_tracker.result()
        }

    # ----------------------------------------------
    # MODEL SERIALIZATION
    # ----------------------------------------------

    def get_config(self):

        config = super().get_config()

        config.update({
            "encoder": tf.keras.utils.serialize_keras_object(
                self.encoder
            ),
            "decoder": tf.keras.utils.serialize_keras_object(
                self.decoder
            ),
            "beta": self.beta
        })

        return config

    @classmethod
    def from_config(cls, config):

        encoder = tf.keras.utils.deserialize_keras_object(
            config.pop("encoder")
        )

        decoder = tf.keras.utils.deserialize_keras_object(
            config.pop("decoder")
        )

        return cls(
            encoder=encoder,
            decoder=decoder,
            **config
        )


# ==================================================
# 8. BUILD COMPLETE VAE
# ==================================================

def build_vae(img_size=256, latent_dim=256, beta=0.0001):

    encoder = build_encoder(
        img_size,
        latent_dim
    )

    decoder = build_decoder(
        img_size,
        latent_dim
    )

    vae = VariationalAutoencoder(
        encoder,
        decoder,
        beta=beta,
        name="mvtec_vae"
    )

    return vae


# ==================================================
# 9. SAVE ANOMALY HEATMAP
# ==================================================

def save_heatmap(orig, recon, error_map, out_path):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4)
    )

    axes[0].imshow(orig)
    axes[0].set_title("Original Image")

    axes[1].imshow(recon)
    axes[1].set_title("VAE Reconstruction")

    axes[2].imshow(
        error_map,
        cmap="hot"
    )

    axes[2].set_title("Anomaly Heatmap")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(out_path, dpi=150)

    plt.close()


# ==================================================
# 10. MAIN FUNCTION
# ==================================================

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
        "--latent_dim",
        type=int,
        default=256
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.0001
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

    # ----------------------------------------------
    # LOAD NORMAL TRAINING IMAGES
    # ----------------------------------------------

    train_paths = load_image_paths(
        cat_dir / "train" / "good"
    )

    if len(train_paths) < 2:
        raise ValueError("Not enough normal training images.")

    print(
        f"\n[{args.category}] "
        f"Loading {len(train_paths)} normal images..."
    )

    train_paths, val_paths = train_test_split(
        train_paths,
        test_size=0.1,
        random_state=42
    )

    x_train = load_images(
        train_paths,
        args.img_size
    )

    x_val = load_images(
        val_paths,
        args.img_size
    )

    print("Training shape:", x_train.shape)
    print("Validation shape:", x_val.shape)

    # ----------------------------------------------
    # BUILD AND COMPILE VAE
    # ----------------------------------------------

    model = build_vae(
        img_size=args.img_size,
        latent_dim=args.latent_dim,
        beta=args.beta
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        )
    )

    model.summary()

    # ----------------------------------------------
    # CALLBACKS
    # ----------------------------------------------

    checkpoint_path = (
        checkpoint_dir /
        f"{args.category}_vae.keras"
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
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
            min_lr=1e-6,
            verbose=1
        )
    ]

    # ----------------------------------------------
    # TRAIN VAE
    # ----------------------------------------------

    history = model.fit(
        x_train,
        x_train,
        validation_data=(x_val, x_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks
    )

    # Save restored best model
    model.save(checkpoint_path)

    print("\nTraining completed.")

    # ----------------------------------------------
    # LOAD TEST DATA
    # ----------------------------------------------

    test_dir = cat_dir / "test"

    test_paths = []
    y_true = []

    for sub in sorted(test_dir.iterdir()):

        if not sub.is_dir():
            continue

        paths = load_image_paths(sub)

        label = 0 if sub.name == "good" else 1

        test_paths.extend(paths)

        y_true.extend(
            [label] * len(paths)
        )

    if not test_paths:
        raise ValueError("No test images found.")

    print(
        f"\nLoading {len(test_paths)} test images..."
    )

    x_test = load_images(
        test_paths,
        args.img_size
    )

    y_true = np.array(
        y_true,
        dtype=np.int32
    )

    # ----------------------------------------------
    # RECONSTRUCTION
    # ----------------------------------------------

    print("\nGenerating reconstructions...")

    recons = model.predict(
        x_test,
        batch_size=args.batch_size,
        verbose=1
    )

    # ----------------------------------------------
    # ANOMALY SCORES
    # ----------------------------------------------

    error_maps = np.mean(
        np.abs(x_test - recons),
        axis=-1
    )

    # 99th percentile catches localized defects
    scores = np.percentile(
        error_maps.reshape(len(x_test), -1),
        99,
        axis=1
    )

    # ----------------------------------------------
    # EVALUATION
    # ----------------------------------------------

    if len(np.unique(y_true)) == 2:

        auroc = roc_auc_score(
            y_true,
            scores
        )

        print(
            f"\n[{args.category}] "
            f"Test Image-Level AUROC: {auroc:.4f}"
        )

    else:

        print("AUROC unavailable: test set needs both classes.")

    # ----------------------------------------------
    # SAVE DEFECT HEATMAP
    # ----------------------------------------------

    defect_indices = np.where(
        y_true == 1
    )[0]

    if len(defect_indices) > 0:

        idx = defect_indices[
            np.argmax(scores[defect_indices])
        ]

        heatmap_path = (
            output_dir /
            f"{args.category}_vae_heatmap.png"
        )

        save_heatmap(
            x_test[idx],
            recons[idx],
            error_maps[idx],
            heatmap_path
        )

        print(
            "Saved heatmap:",
            heatmap_path
        )

    # ----------------------------------------------
    # SAVE TRAINING CURVES
    # ----------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("VAE Training and Validation Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_dir /
        f"{args.category}_vae_training.png",
        dpi=150
    )

    plt.close()

    print("\nVAE model saved:", checkpoint_path)


if __name__ == "__main__":
    main()
