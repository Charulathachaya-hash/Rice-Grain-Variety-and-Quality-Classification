
from pathlib import Path
import tensorflow as tf

# Project folder
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Prepared datasets
DATA_DIR = PROJECT_DIR / "data/processed"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE

def load_dataset(dataset_name):
    print(f"\nLoading {dataset_name} dataset...")

    dataset_path = DATA_DIR / dataset_name

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED
    )

    validation_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path / "validation",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    class_names = train_ds.class_names

    # Normalize pixel values from 0-255 to 0-1
    def normalize_images(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        return images, labels

    train_ds = train_ds.map(
        normalize_images,
        num_parallel_calls=AUTOTUNE
    )

    validation_ds = validation_ds.map(
        normalize_images,
        num_parallel_calls=AUTOTUNE
    )

    test_ds = test_ds.map(
        normalize_images,
        num_parallel_calls=AUTOTUNE
    )

    # Prepare batches efficiently
    train_ds = train_ds.prefetch(AUTOTUNE)
    validation_ds = validation_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    print("Classes:", class_names)

    # Check one batch
    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Pixel value range:",
              float(tf.reduce_min(images)),
              "to",
              float(tf.reduce_max(images)))

    return train_ds, validation_ds, test_ds, class_names

if __name__ == "__main__":
    variety_data = load_dataset("variety")
    quality_data = load_dataset("quality")

    print("\nBoth datasets loaded successfully!")