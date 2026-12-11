from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent
IMG_SIZE = (128, 128)

def predict_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        print("Image not found:", image_path)
        return

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE
    )

    image = tf.keras.utils.img_to_array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    variety_model = tf.keras.models.load_model(
        BASE / "models" / "rice_variety_best.keras"
    )

    quality_model = tf.keras.models.load_model(
        BASE / "models" / "rice_quality_best.keras"
    )

    variety_classes = [
        "Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"
    ]

    quality_classes = [
        "entero (whole)", "mancha (stained)",
        "quebrado (broken)", "tiza (chalky)"
    ]

    variety_result = variety_model.predict(image, verbose=0)[0]
    quality_result = quality_model.predict(image, verbose=0)[0]

    variety_index = np.argmax(variety_result)
    quality_index = np.argmax(quality_result)

    print("\n--- RICE ANALYSIS ---")
    print("Variety:", variety_classes[variety_index])
    print("Variety confidence:", round(float(variety_result[variety_index]) * 100, 2), "%")

    print("Quality:", quality_classes[quality_index])
    print("Quality confidence:", round(float(quality_result[quality_index]) * 100, 2), "%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: py src\\predict_rice.py "path_to_rice_image"')
    else:
        predict_image(sys.argv[1])