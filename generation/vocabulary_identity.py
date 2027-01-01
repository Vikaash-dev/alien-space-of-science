"""Semantic identity for a frozen atom vocabulary, independent of row order."""
import hashlib
import json


def vocabulary_fingerprint(clusters, cutoff=None):
    rows = []
    for row in clusters["atom_assignments"]:
        if cutoff is not None:
            year = row.get("venue_year")
            if year is None:
                raise ValueError("Cannot identify a frozen vocabulary with unknown years")
            if year > cutoff:
                continue
        rows.append((row["paper_id"], row["text"], int(row["cluster"])))
    payload = {"clusters": clusters["clusters"], "assignments": sorted(rows)}
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def check_vocabulary(mapping, expected, *, allow_legacy=False):
    identity = mapping.get("vocabulary_sha256")
    if identity is None:
        if allow_legacy:
            return False
        raise ValueError("Unversioned token mapping; explicitly allow legacy vocabulary for reproduction")
    if identity != expected:
        raise ValueError("Token mapping belongs to a different semantic atom vocabulary")
    return True
