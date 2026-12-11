
from pathlib import Path

VARIETY_DIR = Path("data/raw/variety/rice_variety_dataset.zip/Rice_Image_Dataset")
QUALITY_DIR = Path("data/raw/quality/rice_quality_dataset.zip/dataset")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def explore_dataset(dataset_path, dataset_name):
    print(f"\n{'=' * 45}")
    print(f"{dataset_name} DATASET")
    print(f"{'=' * 45}")

    if not dataset_path.exists():
        print(f"Folder not found: {dataset_path}")
        return

    class_folders = [
        folder for folder in dataset_path.iterdir()
        if folder.is_dir()
    ]

    if not class_folders:
        print("No class folders found.")
        print("Please check the extracted dataset structure.")
        return

    total_images = 0

    for folder in sorted(class_folders):
        count = sum(
            1 for file in folder.rglob("*")
            if file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total_images += count

        print(f"{folder.name}: {count} images")

    print(f"\nTotal images: {total_images}")


if __name__ == "__main__":
    explore_dataset(VARIETY_DIR, "Rice Variety")
    explore_dataset(QUALITY_DIR, "Rice Quality")
