
from pathlib import Path
import numpy as np
import tensorflow as tf
import shap
import matplotlib.pyplot as plt

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)

# Class labels
CLASS_NAMES = {
    "variety": ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"],
    "quality": [
        "entero (whole)",
        "mancha (stained)",
        "quebrado (broken)",
        "tiza (chalky)"
    ]
}


def load_sample_image(model_type):
    """Load one image from the test dataset."""
    test_folder = DATA_DIR / model_type / "test"

    class_folder = next(
        folder for folder in sorted(test_folder.iterdir())
        if folder.is_dir()
    )

    image_path = next(
        file for file in class_folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image = tf.keras.utils.img_to_array(image)
    image = image.astype("float32") / 255.0

    return image, image_path


def explain_model(model_type):
    print(f"\nStarting SHAP analysis for {model_type}...")

    model_path = MODEL_DIR / f"rice_{model_type}_best.keras"
    model = tf.keras.models.load_model(model_path)

    image, image_path = load_sample_image(model_type)
    image_batch = np.expand_dims(image, axis=0)

    prediction = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(prediction))

    print("Image:", image_path.name)
    print("Predicted class:", CLASS_NAMES[model_type][predicted_index])
    print("Confidence:", round(float(prediction[predicted_index]) * 100, 2), "%")

    # Use a small image masker and explain the predicted class.
    masker = shap.maskers.Image("blur(16,16)", image.shape)

    explainer = shap.Explainer(
        model.predict,
        masker,
        output_names=CLASS_NAMES[model_type]
    )

    print("Calculating SHAP values. This may take some time...")

    shap_values = explainer(
        image_batch,
        max_evals=100,
        batch_size=4,
        outputs=shap.Explanation.argsort.flip[:1]
    )

    # Save SHAP visualization
    shap.image_plot(
        shap_values,
        show=False
    )

    output_path = OUTPUT_DIR / f"{model_type}_shap.png"
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close("all")

    print("SHAP image saved:", output_path)


if __name__ == "__main__":
    explain_model("variety")
    explain_model("quality")

    print("\nSHAP analysis completed!")
