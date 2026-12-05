
import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------
# PATHS AND PROJECT IMPORTS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "code/ePillID-benchmark/src"

sys.path.insert(0, str(SRC_DIR))

# Compatibility with the old LabelEncoder pickle
import sklearn.preprocessing._label as current_label_module
sys.modules["sklearn.preprocessing.label"] = current_label_module

from models.embedding_model import EmbeddingModel
from models.multihead_model import MultiheadModel
from pillid_datasets import SingleImgPillID


# ---------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=str(
            PROJECT_ROOT /
            "classification_results/lr0.0001_dr0.0_lrpatience2_lrfactor0.5_resnet50_202611280006/"
            "pilltypeid_nih_sidelbls0.01_metric_5folds_3.csv.pth"
        )
    )

    parser.add_argument(
        "--data-root",
        default=str(PROJECT_ROOT / "datasets/ePillID/ePillID_data")
    )

    parser.add_argument("--batch-size", type=int, default=16)

    return parser.parse_args()


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def load_data(data_root):
    base = (
        Path(data_root) /
        "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
    )

    all_df = pd.read_csv(
        base / "pilltypeid_nih_sidelbls0.01_metric_5folds_all.csv"
    )

    val_df = pd.read_csv(
        base / "pilltypeid_nih_sidelbls0.01_metric_5folds_3.csv"
    )

    test_df = pd.read_csv(
        base / "pilltypeid_nih_sidelbls0.01_metric_5folds_4.csv"
    )

    for df in (all_df, val_df, test_df):
        df["image_path"] = df["image_path"].apply(
            lambda p: str(Path(data_root) / "classification_data" / p)
        )

    excluded_paths = set(val_df["image_path"]) | set(test_df["image_path"])

    train_df = all_df[
        ~all_df["image_path"].isin(excluded_paths)
    ].copy()

    ref_df = train_df[train_df["is_ref"].astype(bool)].copy()

    # The test fold contains consumer queries only.
    test_df = test_df[
        ~test_df["is_ref"].astype(bool)
    ].copy()

    print("\nDATASET CHECK")
    print("All images:", len(all_df))
    print("Reference gallery:", len(ref_df))
    print("Test queries:", len(test_df))
    print("Test identities:", test_df["pilltype_id"].nunique())

    return ref_df, test_df, base


# ---------------------------------------------------------
# LOAD LABEL ENCODER
# ---------------------------------------------------------

def load_encoder(base):
    encoder_path = base / "label_encoder.pickle"

    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)

    print("Number of classes:", len(encoder.classes_))

    return encoder


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

def load_model(checkpoint, encoder):
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    n_classes = len(encoder.classes_)

    embedding_model = EmbeddingModel(
        network="resnet50",
        pooling="GAvP",
        dropout_p=0.0,
        cont_dims=2048,
        pretrained=False
    )

    model = MultiheadModel(
        embedding_model,
        n_classes,
        train_with_side_labels=True
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    print("\nMODEL LOADED")
    print("Device:", device)
    print("Checkpoint:", checkpoint)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    return model, device


# ---------------------------------------------------------
# IMAGE TRANSFORM
# ---------------------------------------------------------

def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ---------------------------------------------------------
# EXTRACT EMBEDDINGS
# ---------------------------------------------------------

def extract_embeddings(model, dataframe, encoder, device, batch_size):
    dataset = SingleImgPillID(
        dataframe.reset_index(drop=True),
        encoder,
        train=False,
        transform=get_transform(),
        labelcol="label"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=False
    )

    embeddings = []
    labels = []
    sides = []
    paths = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)

            output = model.get_embedding(images)

            embeddings.append(output.cpu())
            labels.append(batch["label"].cpu())
            sides.append(batch["is_front"].cpu())
            paths.extend(batch["image_name"])

    return {
        "embeddings": torch.cat(embeddings, dim=0),
        "labels": torch.cat(labels, dim=0).long(),
        "sides": torch.cat(sides, dim=0).long(),
        "paths": paths
    }


# ---------------------------------------------------------
# BUILD IDENTITY-LEVEL COSINE SCORES
# ---------------------------------------------------------

def build_identity_scores(query_embeddings, ref_embeddings,
                          query_labels, ref_labels, n_classes):

    ref_counts = torch.bincount(
        ref_labels,
        minlength=n_classes
    )

    if not torch.all(ref_counts == 2):
        raise ValueError(
            "Expected exactly two reference images per identity."
        )

    unique_ref_labels = torch.unique(ref_labels, sorted=True)

    expected = torch.arange(n_classes)

    if not torch.equal(unique_ref_labels, expected):
        raise ValueError(
            "Reference labels are missing or incorrectly ordered."
        )

    # Sort references by encoded identity.
    order = torch.argsort(ref_labels)

    ref_embeddings = ref_embeddings[order]
    ref_labels = ref_labels[order]

    # Normalize for cosine similarity.
    query_norm = torch.nn.functional.normalize(
        query_embeddings.float(), dim=1
    )

    ref_norm = torch.nn.functional.normalize(
        ref_embeddings.float(), dim=1
    )

    # Query x all reference images.
    similarities = query_norm @ ref_norm.T

    # Every identity has exactly two references.
    # Shape: queries x identities x two references.
    similarities = similarities.reshape(
        len(query_embeddings), n_classes, 2
    )

    # Keep the highest similarity for each identity.
    identity_scores = similarities.max(dim=2).values

    return identity_scores


# ---------------------------------------------------------
# METRICS AND PREDICTIONS
# ---------------------------------------------------------

def calculate_metrics(scores, labels, paths, output_name, output_dir):
    scores = scores.float()
    labels = labels.long()

    if scores.ndim != 2 or len(scores) != len(labels):
        raise ValueError("Invalid score or label dimensions.")

    n_queries, n_classes = scores.shape

    if n_queries == 0:
        raise ValueError(f"{output_name}: no queries to evaluate.")

    if labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError("Query labels are outside the gallery class range.")

    order = torch.argsort(scores, dim=1, descending=True)

    ranks = (
        order == labels.unsqueeze(1)
    ).nonzero(as_tuple=False)[:, 1] + 1

    top1 = (ranks <= 1).float().mean().item()
    top5 = (ranks <= 5).float().mean().item()
    mrr = (1.0 / ranks.float()).mean().item()

    # There is exactly one relevant identity per query.
    # Therefore AP for a query equals reciprocal rank.
    metrics = {
        "evaluation": output_name,
        "queries": int(n_queries),
        "classes": int(n_classes),
        "top1": top1,
        "top5": top5,
        "mAP": mrr,
        "MRR": mrr
    }

    predicted = order[:, 0]

    results = pd.DataFrame({
        "query": paths,
        "true_label": labels.numpy(),
        "predicted_label": predicted.numpy(),
        "correct_rank": ranks.numpy(),
        "top1_correct": (ranks == 1).numpy(),
        "top5_correct": (ranks <= 5).numpy()
    })

    results.to_csv(
        output_dir / f"{output_name}_predictions.csv",
        index=False
    )

    print(f"\n{output_name.upper()}")
    print(f"Queries: {n_queries}")
    print(f"Top-1: {top1:.4f}")
    print(f"Top-5: {top5:.4f}")
    print(f"mAP:   {mrr:.4f}")

    return metrics


# ---------------------------------------------------------
# MAIN EVALUATION
# ---------------------------------------------------------

def main():
    args = parse_args()

    output_dir = PROJECT_ROOT / "features" / "trained_model_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    ref_df, test_df, base = load_data(args.data_root)

    encoder = load_encoder(base)

    if len(encoder.classes_) != 4902:
        raise ValueError("Expected 4,902 encoded classes.")

    print("\nLoading checkpoint...")
    model, device = load_model(args.checkpoint, encoder)

    print("\nExtracting reference embeddings...")
    ref = extract_embeddings(
        model, ref_df, encoder, device, args.batch_size
    )

    print("\nExtracting test embeddings...")
    query = extract_embeddings(
        model, test_df, encoder, device, args.batch_size
    )

    n_classes = len(encoder.classes_)

    print("\nBuilding identity-level similarity scores...")
    identity_scores = build_identity_scores(
        query["embeddings"],
        ref["embeddings"],
        query["labels"],
        ref["labels"],
        n_classes
    )

    labels = query["labels"]
    sides = query["sides"]
    paths = query["paths"]

    # Side convention from the dataset:
    # is_front == 1: front
    # is_front == 0: back

    front_indices = torch.where(sides == 1)[0]
    back_indices = torch.where(sides == 0)[0]

    all_metrics = []

    # 1. Front-only, unique images.
    all_metrics.append(
        calculate_metrics(
            identity_scores[front_indices],
            labels[front_indices],
            [paths[i] for i in front_indices.tolist()],
            "front_only",
            output_dir
        )
    )

    # 2. Back-only, unique images.
    all_metrics.append(
        calculate_metrics(
            identity_scores[back_indices],
            labels[back_indices],
            [paths[i] for i in back_indices.tolist()],
            "back_only",
            output_dir
        )
    )

    # Build front/back indices per identity.
    front_by_label = {}
    back_by_label = {}

    for i in range(len(labels)):
        label = int(labels[i])

        if int(sides[i]) == 1:
            front_by_label.setdefault(label, []).append(i)
        else:
            back_by_label.setdefault(label, []).append(i)

    # 3. Original all-combinations two-side evaluation.
    pair_scores = []
    pair_labels = []
    pair_paths = []

    for label in sorted(set(front_by_label) & set(back_by_label)):
        for f_idx, b_idx in product(
            front_by_label[label],
            back_by_label[label]
        ):
            pair_scores.append(
                (
                    identity_scores[f_idx] +
                    identity_scores[b_idx]
                ) / 2.0
            )
            pair_labels.append(label)
            pair_paths.append(
                f"{paths[f_idx]} || {paths[b_idx]}"
            )

    if not pair_scores:
        raise ValueError("No front/back query pairs found.")

    pair_scores = torch.stack(pair_scores)
    pair_labels = torch.tensor(pair_labels, dtype=torch.long)

    if len(pair_scores) != 626:
        raise ValueError(
            f"Expected 626 pairs, found {len(pair_scores)}. "
            "Check the test CSV."
        )

    all_metrics.append(
        calculate_metrics(
            pair_scores,
            pair_labels,
            pair_paths,
            "two_side_all_pairs",
            output_dir
        )
    )

    # 4. Identity-balanced two-side evaluation.
    balanced_scores = []
    balanced_labels = []
    balanced_paths = []

    for label in sorted(set(front_by_label) & set(back_by_label)):
        front_ids = front_by_label[label]
        back_ids = back_by_label[label]

        # Average all front images for this identity.
        front_mean = identity_scores[front_ids].mean(dim=0)

        # Average all back images for this identity.
        back_mean = identity_scores[back_ids].mean(dim=0)

        # Equal contribution from front and back.
        combined = (front_mean + back_mean) / 2.0

        balanced_scores.append(combined)
        balanced_labels.append(label)

        balanced_paths.append(
            f"identity:{label}"
        )

    balanced_scores = torch.stack(balanced_scores)
    balanced_labels = torch.tensor(
        balanced_labels, dtype=torch.long
    )

    if len(balanced_scores) != 145:
        raise ValueError(
            f"Expected 145 two-sided identities, "
            f"found {len(balanced_scores)}."
        )

    all_metrics.append(
        calculate_metrics(
            balanced_scores,
            balanced_labels,
            balanced_paths,
            "two_side_identity_balanced",
            output_dir
        )
    )

    # Save metrics.
    metrics_df = pd.DataFrame(all_metrics)

    metrics_df.to_csv(
        output_dir / "evaluation_metrics.csv",
        index=False
    )

    with open(output_dir / "evaluation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=4)

    print("\n" + "=" * 55)
    print("EVALUATION COMPLETED")
    print("=" * 55)
    print(metrics_df.to_string(index=False))
    print("\nResults saved in:", output_dir)


if __name__ == "__main__":
    main()
