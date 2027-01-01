import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generation.make_datasets import split_samples
from generation.datasets.coherence import _filter_papers_by_venue_year, compute_vocab_partition
from generation.temporal import paper_atom_sets
from generation.temporal_identity import candidate_identity, load_scores, save_scores
from generation.vocabulary_identity import vocabulary_fingerprint, check_vocabulary
from generation.datasets.token_mapping import create_cluster_to_token_mapping, save_token_mapping, load_token_mapping


class IntegrityTests(unittest.TestCase):
    def test_paper_split(self):
        samples = [dict(paper_id=str(p), perm=i) for p in range(100) for i in range(10)]
        train, val = split_samples(samples, .9, 42)
        train_ids = {r["paper_id"] for r in train}
        val_ids = {r["paper_id"] for r in val}
        self.assertEqual((len(train_ids), len(val_ids)), (90, 10))
        self.assertFalse(train_ids & val_ids)
        self.assertEqual(len(train) + len(val), len(samples))
        self.assertEqual((train, val), split_samples(samples, .9, 42))
        old_train, old_val = split_samples(samples, .9, 42, mode="sample")
        self.assertTrue({r["paper_id"] for r in old_train} & {r["paper_id"] for r in old_val})
        with self.assertRaises(ValueError):
            split_samples(samples[:10], .9, 42)

    def test_unknown_year(self):
        atoms = {"old": [0], "future": [1], "unknown": [2], "missing": [3]}
        years = {"old": 2024, "future": 2025, "unknown": None}
        self.assertEqual(_filter_papers_by_venue_year(atoms, years, 2024), {"old": [0]})
        partition = compute_vocab_partition(atoms, years, 2024)
        self.assertEqual(partition["pre_cutoff_clusters"], [0])
        self.assertEqual(partition["post_cutoff_only_clusters"], [1])
        self.assertEqual(partition["unknown_year_only_clusters"], [2, 3])
        rows = [dict(paper_id=p, venue_year=years.get(p), cluster=a[0]) for p,a in atoms.items()]
        with self.assertRaisesRegex(ValueError, "Unknown publication year"):
            paper_atom_sets({"atom_assignments": rows}, 2024)
        self.assertEqual(paper_atom_sets({"atom_assignments": rows[:2]}, 2024),
                         ({"old": frozenset([0])}, {"future": frozenset([1])}))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            paper_atom_sets({"atom_assignments": [rows[0], dict(rows[0], venue_year=2025)]}, 2024)

    def test_model_vocabulary_identity(self):
        rows = [dict(paper_id="a", text="attention", cluster=0, venue_year=2024),
                dict(paper_id="b", text="distillation", cluster=1, venue_year=2024)]
        clusters = {"clusters": {"0": {}, "1": {}}, "atom_assignments": rows}
        expected = vocabulary_fingerprint(clusters)
        projected = dict(clusters, atom_assignments=rows[::-1] + [
            dict(paper_id="c", text="new", cluster=1, venue_year=2025)])
        self.assertEqual(expected, vocabulary_fingerprint(projected, 2024))
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / "vocab.json"
            vocab.write_text(json.dumps({"a": 0, "b": 1}))
            mapping = create_cluster_to_token_mapping(clusters, str(vocab))
            path = Path(tmp) / "mapping.json"
            save_token_mapping(mapping, str(path))
            self.assertTrue(check_vocabulary(load_token_mapping(str(path)), expected))
        changed = dict(clusters, atom_assignments=[dict(rows[0], cluster=1), rows[1]])
        with self.assertRaisesRegex(ValueError, "different semantic"):
            check_vocabulary(mapping, vocabulary_fingerprint(changed))
        with self.assertRaises(ValueError):
            check_vocabulary({}, expected)
        self.assertFalse(check_vocabulary({}, expected, allow_legacy=True))

    def test_score_cache(self):
        clusters = {"clusters": {"0": {"name": "A"}, "1": {"name": "B"}, "2": {"name": "C"}}}
        identity = candidate_identity(clusters, 2024, 2, 10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.npz"
            values = np.arange(3, dtype=float)
            save_scores(path, values, values + 1, identity)
            c, u, verified = load_scores(path, identity)
            self.assertTrue(verified)
            np.testing.assert_array_equal(c, values)
            np.testing.assert_array_equal(u, values + 1)
            new = json.loads(json.dumps(clusters))
            new["clusters"]["0"]["name"] = "different"
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_scores(path, candidate_identity(new, 2024, 2, 10))
            with self.assertRaises(ValueError):
                load_scores(path, candidate_identity(clusters, 2023, 2, 10))
            for invalid in (np.array([1]), np.array([1, 2, np.nan]), np.ones((3, 1))):
                save_scores(path, values, invalid, identity)
                with self.assertRaises(ValueError):
                    load_scores(path, identity)
            save_scores(path, values, values)
            with self.assertRaisesRegex(ValueError, "Unversioned"):
                load_scores(path, identity)
            self.assertFalse(load_scores(path, identity, allow_legacy=True)[2])


if __name__ == "__main__":
    unittest.main()
