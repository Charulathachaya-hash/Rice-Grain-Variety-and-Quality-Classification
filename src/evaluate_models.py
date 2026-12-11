
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE = Path(__file__).resolve().parent.parent
PLOTS = BASE / "outputs" / "plots"
REPORTS = BASE / "outputs" / "reports"

PLOTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

for task in ["variety", "quality"]:
    print(f"\nEvaluating {task.upper()} model...")

    test_dir = BASE / "data" / "processed" / task / "test"
    model_path = BASE / "models" / f"rice_{task}_best.keras"

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=(128, 128),
        batch_size=32,
        shuffle=False
    )

    class_names = test_ds.class_names

    test_ds = test_ds.map(
        lambda x, y: (x / 255.0, y)
    )

    model = tf.keras.models.load_model(model_path)

    y_true = np.concatenate([
        labels.numpy() for images, labels in test_ds
    ])

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    print(report)

    with open(REPORTS / f"{task}_classification_report.txt", "w") as f:
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(len(class_names))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(xticks_rotation=45)
    plt.title(f"{task.title()} Model - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS / f"{task}_confusion_matrix.png", dpi=200)
    plt.close()

print("\nEvaluation completed! Results saved in outputs folder.")