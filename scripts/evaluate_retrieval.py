
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path("/home/deep/MedicineAI")
FEATURES_DIR = BASE_DIR / "features"

EMBEDDINGS_PATH = FEATURES_DIR / "resnet50_embeddings.npy"
METADATA_PATH = FEATURES_DIR / "indexed_metadata.csv"
INDEX_PATH = FEATURES_DIR / "pill_similarity.index"

TOP_K = 5


# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading embeddings and metadata...")

embeddings = np.load(EMBEDDINGS_PATH)
metadata = pd.read_csv(METADATA_PATH)

index = faiss.read_index(str(INDEX_PATH))

if len(embeddings) != len(metadata):
    raise ValueError("Embeddings and metadata counts differ.")

if index.ntotal != len(metadata):
    raise ValueError("FAISS index and metadata counts differ.")

if "pilltype_id" not in metadata.columns:
    raise ValueError("pilltype_id column is missing.")

print("Total images:", len(metadata))
print("Unique pill types:", metadata["pilltype_id"].nunique())


# ==========================================
# 3. NORMALIZE QUERY VECTORS
# ==========================================

query_vectors = np.ascontiguousarray(
    embeddings.astype("float32")
)

faiss.normalize_L2(query_vectors)


# ==========================================
# 4. SEARCH
# ==========================================

print("\nSearching for similar images...")

# Retrieve one extra result so that we can
# remove the query image itself.
scores, indices = index.search(
    query_vectors,
    TOP_K + 1
)


# ==========================================
# 5. CALCULATE RETRIEVAL METRICS
# ==========================================

top1_correct = 0
top5_correct = 0
reciprocal_ranks = []

results = []

for query_id in range(len(metadata)):

    actual_pill_id = metadata.iloc[query_id]["pilltype_id"]

    retrieved_ids = []

    for candidate_id in indices[query_id]:

        if candidate_id < 0:
            continue

        # Exclude the query image itself.
        if candidate_id == query_id:
            continue

        retrieved_ids.append(candidate_id)

        if len(retrieved_ids) == TOP_K:
            break

    retrieved_pill_ids = [
        metadata.iloc[idx]["pilltype_id"]
        for idx in retrieved_ids
    ]

    matches = [
        pill_id == actual_pill_id
        for pill_id in retrieved_pill_ids
    ]

    first_match_rank = next(
        (rank for rank, match in enumerate(matches, 1) if match),
        None
    )

    if matches and matches[0]:
        top1_correct += 1

    if any(matches):
        top5_correct += 1
        reciprocal_ranks.append(1.0 / first_match_rank)
    else:
        reciprocal_ranks.append(0.0)

    results.append({
        "query_index": query_id,
        "pilltype_id": actual_pill_id,
        "top1_match": bool(matches and matches[0]),
        "top5_match": any(matches),
        "first_match_rank": first_match_rank
    })


# ==========================================
# 6. PRINT RESULTS
# ==========================================

total = len(metadata)

top1_accuracy = top1_correct / total
top5_accuracy = top5_correct / total
mrr = float(np.mean(reciprocal_ranks))

print("\n========== RETRIEVAL EVALUATION ==========")

print("Total queries:", total)
print(f"Top-1 accuracy: {top1_accuracy:.4f}")
print(f"Top-5 accuracy: {top5_accuracy:.4f}")
print(f"Mean Reciprocal Rank: {mrr:.4f}")

print("==========================================")

# Save per-query results
results_df = pd.DataFrame(results)

output_path = FEATURES_DIR / "retrieval_evaluation.csv"
results_df.to_csv(output_path, index=False)

print("\nDetailed results saved to:", output_path)
