
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

BASE = Path("/home/deep/MedicineAI")
FEATURES = BASE / "features"

embeddings = np.load(FEATURES / "resnet50_embeddings.npy")
metadata = pd.read_csv(FEATURES / "metadata.csv")

TOP_K = 5
SEED = 42

# Reproduce the same query/gallery split
rng = np.random.default_rng(SEED)

query_indices = []
gallery_indices = []

for pill_id, group in metadata.groupby("pilltype_id"):
    indices = group.index.to_numpy()

    if len(indices) < 2:
        continue

    query_idx = rng.choice(indices)
    query_indices.append(query_idx)

    gallery_indices.extend(
        idx for idx in indices if idx != query_idx
    )

query_indices = np.array(query_indices, dtype=np.int64)
gallery_indices = np.array(gallery_indices, dtype=np.int64)

# Prepare normalized vectors
gallery = np.ascontiguousarray(
    embeddings[gallery_indices].astype("float32")
)

queries = np.ascontiguousarray(
    embeddings[query_indices].astype("float32")
)

faiss.normalize_L2(gallery)
faiss.normalize_L2(queries)

# Build index
index = faiss.IndexFlatIP(gallery.shape[1])
index.add(gallery)

scores, positions = index.search(queries, TOP_K)

records = []

for q_pos, query_idx in enumerate(query_indices):

    query = metadata.iloc[query_idx]
    true_id = query["pilltype_id"]

    for rank, (position, score) in enumerate(
        zip(positions[q_pos], scores[q_pos]), start=1
    ):

        if position < 0:
            continue

        original_idx = gallery_indices[position]
        candidate = metadata.iloc[original_idx]

        records.append({
            "query_image": query["image_path"],
            "true_pilltype_id": true_id,
            "retrieved_image": candidate["image_path"],
            "retrieved_pilltype_id": candidate["pilltype_id"],
            "rank": rank,
            "similarity": float(score),
            "correct": candidate["pilltype_id"] == true_id
        })

results = pd.DataFrame(records)

output = FEATURES / "retrieval_error_analysis.csv"
results.to_csv(output, index=False)

# Find queries where no top-five result was correct
query_summary = results.groupby(
    ["query_image", "true_pilltype_id"]
).agg(
    top5_correct=("correct", "any"),
    best_similarity=("similarity", "max")
).reset_index()

failures = query_summary[
    ~query_summary["top5_correct"]
]

failures.to_csv(
    FEATURES / "failed_queries.csv",
    index=False
)

print("\n========== ERROR ANALYSIS ==========")
print("Total queries:", len(query_summary))
print("Failed top-5 queries:", len(failures))
print("Successful top-5 queries:",
      query_summary["top5_correct"].sum())

print("\nFirst 10 failed queries:")
print(failures.head(10).to_string(index=False))

print("\nDetailed results:", output)
print("Failed queries:", FEATURES / "failed_queries.csv")
