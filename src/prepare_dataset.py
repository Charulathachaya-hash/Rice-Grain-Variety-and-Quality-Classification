
from pathlib import Path
import random
import shutil

# Find the main project folder automatically
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Original dataset locations
VARIETY_DIR = (
    PROJECT_DIR
    / "data/raw/variety/rice_variety_dataset.zip/Rice_Image_Dataset"
)

QUALITY_DIR = (
    PROJECT_DIR
    / "data/raw/quality/rice_quality_dataset.zip/dataset"
)

# Where the prepared dataset will be stored
OUTPUT_DIR = PROJECT_DIR / "data/processed"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

def split_dataset(dataset_name, source_dir):
    print(f"\nPreparing {dataset_name} dataset...")

    if not source_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {source_dir}"
        )

    # Remove only the previous generated split for this dataset
    destination = OUTPUT_DIR / dataset_name

    if destination.exists():
        shutil.rmtree(destination)

    rng = random.Random(RANDOM_SEED)

    class_folders = [
        folder for folder in source_dir.iterdir()
        if folder.is_dir()
    ]

    total_images = 0

    for class_folder in sorted(class_folders):
        images = [
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        rng.shuffle(images)

        total = len(images)
        train_count = int(total * TRAIN_RATIO)
        val_count = int(total * VAL_RATIO)

        train_images = images[:train_count]
        val_images = images[train_count:train_count + val_count]
        test_images = images[train_count + val_count:]

        split_groups = {
            "train": train_images,
            "validation": val_images,
            "test": test_images,
        }

        for split_name, split_images in split_groups.items():
            class_output = (
                destination / split_name / class_folder.name
            )
            class_output.mkdir(parents=True, exist_ok=True)

            for image_file in split_images:
                shutil.copy2(
                    image_file,
                    class_output / image_file.name
                )

        print(
            f"{class_folder.name}: "
            f"train={len(train_images)}, "
            f"validation={len(val_images)}, "
            f"test={len(test_images)}"
        )

        total_images += total

    print(f"Total images prepared: {total_images}")

if __name__ == "__main__":
    split_dataset("variety", VARIETY_DIR)
    split_dataset("quality", QUALITY_DIR)

    print("\nDataset splitting completed!")
    