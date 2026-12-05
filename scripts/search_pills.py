
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import faiss

from PIL import Image
from torchvision import models


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path("/home/deep/MedicineAI")

FEATURES_DIR = BASE_DIR / "features"
DATA_ROOT = BASE_DIR / "datasets/ePillID/ePillID_data"

INDEX_PATH = FEATURES_DIR / "pill_similarity.index"
METADATA_PATH = FEATURES_DIR / "indexed_metadata.csv"

IMAGE_ROOT = DATA_ROOT / "classification_data"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TOP_K = 5


# ==========================================
# 2. LOAD RESNET50
# ==========================================

print("Loading ResNet50...")
print("Device:", DEVICE)

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)
model.fc = nn.Identity()

model = model.to(DEVICE)
model.eval()

transform = weights.transforms()


# ==========================================
# 3. LOAD FAISS INDEX
# ==========================================

print("\nLoading FAISS index...")

if not INDEX_PATH.exists():
    raise FileNotFoundError(INDEX_PATH)

if not METADATA_PATH.exists():
    raise FileNotFoundError(METADATA_PATH)

index = faiss.read_index(str(INDEX_PATH))

metadata = pd.read_csv(METADATA_PATH)

if index.ntotal != len(metadata):
    raise ValueError("Index and metadata counts do not match.")

print("Indexed images:", index.ntotal)


# ==========================================
# 4. EXTRACT QUERY IMAGE FEATURES
# ==========================================

def extract_features(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Query image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():
        features = model(image_tensor)

    features = features.cpu().numpy().astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(features)

    return features


# ==========================================
# 5. SEARCH SIMILAR PILLS
# ==========================================

def search_pills(image_path, top_k=TOP_K):

    query_features = extract_features(image_path)

    scores, indices = index.search(
        query_features,
        top_k
    )

    print("\n========== SEARCH RESULTS ==========")

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]), start=1
    ):

        if idx < 0:
            continue

        result = metadata.iloc[int(idx)]

        print(f"\nRank: {rank}")
        print("Pill Type ID:", result["pilltype_id"])
        print("Label:", result["label"])
        print("Product Code:", result["prod_code_id"])
        print("Front Image:", result["is_front"])

        print("Similarity:", round(float(score), 4))

        print(
            "Image:",
            IMAGE_ROOT / result["image_path"]
        )

    print("\n====================================")


# ==========================================
# 6. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Find visually similar pills"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to query pill image"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    search_pills(args.image, args.top_k)
