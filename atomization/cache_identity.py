"""Provenance for centroid clustering caches."""

import hashlib
import json
from pathlib import Path

import numpy as np


def atom_fingerprint(atoms, model_name):
    """Hash ordered paper/text pairs, including the embedding model."""
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    for atom in atoms:
        row = json.dumps([atom["paper_id"], atom["text"]], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        digest.update(len(row).to_bytes(8, "big"))
        digest.update(row)
    return digest.hexdigest()


def embedding_fingerprint(embeddings):
    """Hash the embedding shape, dtype and bytes (without a large copy)."""
    x = np.ascontiguousarray(embeddings)
    digest = hashlib.sha256()
    digest.update(str(x.shape).encode("ascii"))
    digest.update(x.dtype.str.encode("ascii"))
    digest.update(memoryview(x).cast("B"))
    return digest.hexdigest()


def cache_metadata_path(path):
    return Path(str(path) + ".meta.json")


def save_cache_metadata(path, atom_id, embeddings):
    metadata = {"atom_fingerprint": atom_id,
                "embedding_fingerprint": embedding_fingerprint(embeddings)}
    cache_metadata_path(path).write_text(json.dumps(metadata) + "\n")


def verified_cache(path, atom_id, embeddings):
    try:
        metadata = json.loads(cache_metadata_path(path).read_text())
        return (metadata["atom_fingerprint"] == atom_id
                and metadata["embedding_fingerprint"] == embedding_fingerprint(embeddings))
    except (OSError, ValueError, KeyError, TypeError):
        return False
