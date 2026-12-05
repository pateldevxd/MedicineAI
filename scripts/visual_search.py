
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import faiss
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models


# Paths
BASE_DIR = Path("/home/deep/MedicineAI")
FEATURES_DIR = BASE_DIR / "features"
DATA_ROOT = BASE_DIR / "datasets/ePillID/ePillID_data"

INDEX_PATH = FEATURES_DIR / "pill_similarity.index"
METADATA_PATH = FEATURES_DIR / "indexed_metadata.csv"
IMAGE_ROOT = DATA_ROOT / "classification_data"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():
    weights = models.ResNet50_Weights.DEFAULT

    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()

    model = model.to(DEVICE)
    model.eval()

    return model, weights.transforms()


def extract_query_features(image_path, model, transform):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        features = model(tensor)

    features = features.cpu().numpy().astype("float32")
    faiss.normalize_L2(features)

    return features


def main(query_path, top_k=5):

    # Load model
    print("Loading ResNet50...")
    model, transform = load_model()

    # Load index and metadata
    print("Loading FAISS index...")
    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(METADATA_PATH)

    if index.ntotal != len(metadata):
        raise ValueError("Index and metadata do not match.")

    # Extract query features
    print("Extracting query image features...")
    query_features = extract_query_features(
        query_path, model, transform
    )

    # Search
    scores, indices = index.search(query_features, top_k)

    # Display query and matches
    fig, axes = plt.subplots(
        1, top_k + 1, figsize=(4 * (top_k + 1), 5)
    )

    query_image = Image.open(query_path).convert("RGB")

    axes[0].imshow(query_image)
    axes[0].set_title("Query Image")
    axes[0].axis("off")

    print("\nTop matching images:")

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]), start=1
    ):

        if idx < 0:
            axes[rank].axis("off")
            continue

        row = metadata.iloc[int(idx)]

        image_path = IMAGE_ROOT / row["image_path"]

        if not image_path.exists():
            print("Missing image:", image_path)
            axes[rank].axis("off")
            continue

        result_image = Image.open(image_path).convert("RGB")

        axes[rank].imshow(result_image)
        axes[rank].set_title(
            f"Rank {rank}\n"
            f"Similarity: {score:.4f}\n"
            f"Pill ID: {row['pilltype_id']}"
        )
        axes[rank].axis("off")

        print(
            f"{rank}. Pill ID: {row['pilltype_id']} | "
            f"Similarity: {score:.4f} | "
            f"Image: {image_path}"
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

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

    main(args.image, args.top_k)
