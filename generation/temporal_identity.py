"""Validation for cached temporal candidate scores (no model runtime needed)."""
import hashlib
import json
import math

import numpy as np


def candidate_identity(clusters, cutoff, k, top_k_authors):
    """Bind score rows to the exact clustering artifact and enumeration rule."""
    raw = json.dumps(clusters, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return {
        "schema": 1,
        "clusters_sha256": hashlib.sha256(raw).hexdigest(),
        "atom_ids": sorted(int(c) for c in clusters["clusters"]),
        "cutoff": cutoff,
        "k": k,
        "top_k_authors": top_k_authors,
        "enumeration": "itertools.combinations(sorted(atom_ids), k)",
    }


def validate_scores(coherence, unavailability, count):
    for name, values in (("coherence", coherence), ("unavailability", unavailability)):
        if values.shape != (count,) or not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"{name} must contain exactly {count} scalar scores")
        if np.iscomplexobj(values) or not np.isfinite(values).all():
            raise ValueError(f"{name} contains invalid scores")


def load_scores(path, expected, allow_legacy=False):
    with np.load(path, allow_pickle=False) as saved:
        if "identity" in saved:
            if json.loads(saved["identity"].item()) != expected:
                raise ValueError("Saved scores do not match this clustering or scoring configuration")
            verified = True
        elif allow_legacy:
            verified = False
        else:
            raise ValueError("Unversioned scores; use --allow-legacy-scores only for reproduction")
        coherence, unavailability = saved["coherence"], saved["unavailability"]
    validate_scores(coherence, unavailability,
                    math.comb(len(expected["atom_ids"]), expected["k"]))
    return coherence, unavailability, verified


def save_scores(path, coherence, unavailability, identity=None):
    payload = dict(coherence=coherence, unavailability=unavailability)
    if identity is not None:
        payload["identity"] = np.asarray(json.dumps(identity, sort_keys=True))
    np.savez_compressed(path, **payload)
