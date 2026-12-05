
from pathlib import Path
import pandas as pd
from PIL import Image

# Dataset configuration
DATA_ROOT = Path(
    "/home/deep/MedicineAI/datasets/ePillID/ePillID_data"
)

IMAGE_ROOT = DATA_ROOT / "classification_data"
CSV_PATH = DATA_ROOT / "all_labels.csv"

# Load metadata
df = pd.read_csv(CSV_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Total images:", len(df))
print("Unique pill types:", df["pilltype_id"].nunique())
print("Unique labels:", df["label"].nunique())

# Correct folder distribution
print("\n========== IMAGE FOLDER DISTRIBUTION ==========")
folder_counts = (
    df["image_path"]
    .str.rsplit("/", n=1)
    .str[0]
    .value_counts()
)
print(folder_counts.to_string())

# Class distribution
print("\n========== CLASS DISTRIBUTION ==========")
class_counts = df["pilltype_id"].value_counts()

print("Minimum images per class:", class_counts.min())
print("Maximum images per class:", class_counts.max())
print("Average images per class:", round(class_counts.mean(), 2))

# Verify images
print("\n========== IMAGE VALIDATION ==========")

valid = 0
invalid = 0

for relative_path in df["image_path"]:
    path = IMAGE_ROOT / relative_path

    if path.is_file():
        valid += 1
    else:
        invalid += 1

print("Valid images:", valid)
print("Missing images:", invalid)

# Inspect one actual image
print("\n========== SAMPLE IMAGE ==========")

sample = df.iloc[0]
image_path = IMAGE_ROOT / sample["image_path"]

with Image.open(image_path) as image:
    print("Filename:", sample["images"])
    print("Pill type:", sample["pilltype_id"])
    print("Image dimensions:", image.size)
    print("Image mode:", image.mode)

print("\nDataset inspection completed.")
