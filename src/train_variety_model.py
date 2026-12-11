
from pathlib import Path
import tensorflow as tf
import matplotlib.pyplot as plt

from load_datasets import load_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs/plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the prepared variety dataset
train_ds, val_ds, test_ds, class_names = load_dataset("variety")

# Build the CNN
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

# Configure model training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best model during training
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    MODEL_DIR / "rice_variety_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint]
)

# Evaluate on unseen test images
test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")

# Plot accuracy
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Rice Variety CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig(OUTPUT_DIR / "variety_accuracy.png")
plt.close()

# Plot loss
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Rice Variety CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(OUTPUT_DIR / "variety_loss.png")
plt.close()

print("\nVariety model training completed!")