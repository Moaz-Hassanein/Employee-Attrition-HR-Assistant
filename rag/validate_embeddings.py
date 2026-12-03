import json
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).parent
EMBEDDINGS_DIR = BASE_DIR / "corpus" / "embeddings"

embeddings = np.load(EMBEDDINGS_DIR / "embeddings.npy")

with (EMBEDDINGS_DIR / "embedding_metadata.json").open(
    "r", encoding="utf-8"
) as file:
    metadata = json.load(file)

print(f"Shape: {embeddings.shape}")
print(f"Total embeddings: {len(embeddings)}")
print(f"Dimensions: {embeddings.shape[1]}")
print(f"Data type: {embeddings.dtype}")

print(f"Contains NaN: {np.isnan(embeddings).any()}")
print(f"Contains Inf: {np.isinf(embeddings).any()}")
print(f"All finite: {np.isfinite(embeddings).all()}")

norms = np.linalg.norm(embeddings, axis=1)

print(f"Minimum norm: {norms.min():.6f}")
print(f"Maximum norm: {norms.max():.6f}")
print(f"Average norm: {norms.mean():.6f}")

print(f"Metadata count: {metadata['total_embeddings']}")
print(f"Metadata dimensions: {metadata['embedding_dimension']}")
print(f"Model: {metadata['model']}")

assert embeddings.shape == (461, 384)
assert np.isfinite(embeddings).all()
assert len(metadata["chunk_ids"]) == len(embeddings)

print("\nEmbedding validation passed!")
