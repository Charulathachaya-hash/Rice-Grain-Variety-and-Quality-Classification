
from pathlib import Path
import tensorflow as tf
import matplotlib.pyplot as plt

from load_datasets import load_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs/plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load rice quality images
train_ds, val_ds, test_ds, class_names = load_dataset("quality")

# Build CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        len(class_names),
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    MODEL_DIR / "rice_quality_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint]
)

# Evaluate using unseen test images
test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nQuality test accuracy: {test_accuracy * 100:.2f}%")

# Accuracy graph
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Rice Quality CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig(OUTPUT_DIR / "quality_accuracy.png")
plt.close()

# Loss graph
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Rice Quality CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(OUTPUT_DIR / "quality_loss.png")
plt.close()

print("\nQuality model training completed!")