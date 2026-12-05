
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path("/home/deep/MedicineAI")
FEATURES_DIR = BASE_DIR / "features"

EMBEDDINGS_PATH = FEATURES_DIR / "resnet50_embeddings.npy"
METADATA_PATH = FEATURES_DIR / "metadata.csv"

RANDOM_SEED = 42
TOP_K = 5


# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading embeddings and metadata...")

embeddings = np.load(EMBEDDINGS_PATH)
metadata = pd.read_csv(METADATA_PATH)

if len(embeddings) != len(metadata):
    raise ValueError("Embedding and metadata counts differ.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values.")

print("Total images:", len(metadata))
print("Unique pill types:", metadata["pilltype_id"].nunique())


# ==========================================
# 3. CREATE QUERY / GALLERY SPLIT
# ==========================================

rng = np.random.default_rng(RANDOM_SEED)

query_indices = []
gallery_indices = []

for pill_id, group in metadata.groupby("pilltype_id"):

    indices = group.index.to_numpy()

    if len(indices) < 2:
        continue

    # Select one image as the query.
    query_idx = rng.choice(indices)

    query_indices.append(query_idx)

    # All remaining images become gallery images.
    gallery_indices.extend(
        idx for idx in indices if idx != query_idx
    )


query_indices = np.array(query_indices, dtype=np.int64)
gallery_indices = np.array(gallery_indices, dtype=np.int64)

print("\n========== DATA SPLIT ==========")
print("Query images:", len(query_indices))
print("Gallery images:", len(gallery_indices))
print("================================")


# ==========================================
# 4. BUILD GALLERY INDEX
# ==========================================

gallery_vectors = np.ascontiguousarray(
    embeddings[gallery_indices].astype("float32")
)

query_vectors = np.ascontiguousarray(
    embeddings[query_indices].astype("float32")
)

faiss.normalize_L2(gallery_vectors)
faiss.normalize_L2(query_vectors)

dimension = gallery_vectors.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(gallery_vectors)

print("\nGallery index created:", index.ntotal)


# ==========================================
# 5. SEARCH
# ==========================================

search_k = min(TOP_K, index.ntotal)

scores, positions = index.search(
    query_vectors,
    search_k
)


# ==========================================
# 6. EVALUATE RESULTS
# ==========================================

top1_correct = 0
top5_correct = 0
reciprocal_ranks = []

results = []

for query_position, query_idx in enumerate(query_indices):

    actual_pill_id = metadata.iloc[query_idx]["pilltype_id"]

    retrieved_positions = positions[query_position]

    retrieved_original_indices = [
        gallery_indices[pos]
        for pos in retrieved_positions
        if pos >= 0
    ]

    retrieved_pill_ids = [
        metadata.iloc[idx]["pilltype_id"]
        for idx in retrieved_original_indices
    ]

    matches = [
        pill_id == actual_pill_id
        for pill_id in retrieved_pill_ids
    ]

    first_match_rank = next(
        (
            rank
            for rank, match in enumerate(matches, start=1)
            if match
        ),
        None
    )

    top1 = bool(matches and matches[0])
    top5 = any(matches)

    top1_correct += int(top1)
    top5_correct += int(top5)

    reciprocal_ranks.append(
        1.0 / first_match_rank
        if first_match_rank is not None
        else 0.0
    )

    results.append({
        "query_image": metadata.iloc[query_idx]["image_path"],
        "pilltype_id": actual_pill_id,
        "top1_match": top1,
        "top5_match": top5,
        "first_match_rank": first_match_rank,
        "top1_similarity": float(scores[query_position][0])
    })


# ==========================================
# 7. METRICS
# ==========================================

total = len(query_indices)

top1_accuracy = top1_correct / total
top5_accuracy = top5_correct / total
mrr = float(np.mean(reciprocal_ranks))

print("\n========== HELD-OUT EVALUATION ==========")

print("Total query images:", total)
print(f"Top-1 accuracy: {top1_accuracy:.4f}")
print(f"Top-5 accuracy: {top5_accuracy:.4f}")
print(f"MRR: {mrr:.4f}")

print("========================================")


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

output_path = FEATURES_DIR / "heldout_evaluation.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
