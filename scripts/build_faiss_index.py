
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_DIR = BASE_DIR / "features"

EMBEDDINGS_FILE = FEATURES_DIR / "resnet50_embeddings.npy"
METADATA_FILE = FEATURES_DIR / "metadata.csv"

INDEX_FILE = FEATURES_DIR / "pill_similarity.index"

# 1. Check input files
if not EMBEDDINGS_FILE.exists():
    raise FileNotFoundError(f"Missing embeddings: {EMBEDDINGS_FILE}")

if not METADATA_FILE.exists():
    raise FileNotFoundError(f"Missing metadata: {METADATA_FILE}")

# 2. Load embeddings and metadata
embeddings = np.load(EMBEDDINGS_FILE)
metadata = pd.read_csv(METADATA_FILE)

print("Embeddings shape:", embeddings.shape)
print("Metadata shape:", metadata.shape)

# 3. Validate data
if embeddings.ndim != 2:
    raise ValueError("Embeddings must be a 2D array.")

if len(embeddings) != len(metadata):
    raise ValueError("Embedding count and metadata row count do not match.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values.")

# 4. Convert to FAISS-compatible format
embeddings = np.ascontiguousarray(
    embeddings.astype("float32")
)

# 5. Normalize vectors for cosine similarity
faiss.normalize_L2(embeddings)

# 6. Build the similarity index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# 7. Save index and metadata
faiss.write_index(index, str(INDEX_FILE))
metadata.to_csv(FEATURES_DIR / "indexed_metadata.csv", index=False)

print("\nFAISS index created successfully!")
print("Number of indexed images:", index.ntotal)
print("Feature dimensions:", dimension)
print("Saved index:", INDEX_FILE)
