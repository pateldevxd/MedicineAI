
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_ROOT = Path(
    "/home/deep/MedicineAI/datasets/ePillID/ePillID_data"
)

IMAGE_ROOT = DATA_ROOT / "classification_data"
CSV_PATH = DATA_ROOT / "all_labels.csv"

OUTPUT_DIR = Path("/home/deep/MedicineAI/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
NUM_WORKERS = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

class PillDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = IMAGE_ROOT / row["image_path"]

        try:
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)

        except Exception as error:
            raise RuntimeError(
                f"Failed to load {image_path}: {error}"
            )

        return image, index


# ==========================================
# 3. LOAD RESNET50
# ==========================================

print("Using device:", DEVICE)

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)

# Remove classification layer
model.fc = nn.Identity()

model = model.to(DEVICE)
model.eval()

transform = weights.transforms()

# ==========================================
# 4. LOAD CSV
# ==========================================

df = pd.read_csv(CSV_PATH)

print("Total images:", len(df))
print("Unique pill types:", df["pilltype_id"].nunique())

dataset = PillDataset(df, transform)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

# ==========================================
# 5. FEATURE EXTRACTION
# ==========================================

all_features = np.empty(
    (len(df), 2048),
    dtype=np.float32
)

print("\nStarting feature extraction...")

with torch.inference_mode():

    for images, indices in tqdm(loader):

        images = images.to(DEVICE)

        features = model(images)

        features = features.cpu().numpy()

        all_features[indices.numpy()] = features

# ==========================================
# 6. SAVE FEATURES AND METADATA
# ==========================================

np.save(
    OUTPUT_DIR / "resnet50_embeddings.npy",
    all_features
)

df.to_csv(
    OUTPUT_DIR / "metadata.csv",
    index=False
)

print("\n========== EXTRACTION COMPLETE ==========")

print("Feature shape:", all_features.shape)
print("Saved embeddings:", OUTPUT_DIR / "resnet50_embeddings.npy")
print("Saved metadata:", OUTPUT_DIR / "metadata.csv")

print("Feature extraction successful!")
