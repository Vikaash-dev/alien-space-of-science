import unittest
from unittest.mock import patch
import sys
import types

import numpy as np

from atomization.centroid_clustering import cluster_centroids


class CentroidClusteringTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = np.vstack([
            rng.normal([4, 0, 0], 0.05, (100, 3)),
            rng.normal([0, 4, 0], 0.05, (100, 3)),
            rng.normal([0, 0, 4], 0.05, (100, 3)),
        ])

    def test_kmeans_baseline(self):
        labels = cluster_centroids(self.x, "kmeans", 3)
        self.assertEqual(labels.shape, (300,))
        self.assertEqual(len(set(labels)), 3)
        self.assertTrue(all(len(set(group)) == 1 for group in np.split(labels, 3)))
        np.testing.assert_array_equal(labels, cluster_centroids(self.x, "kmeans", 3))

    def test_validation(self):
        for bad in (None, 0, 301, 2.5):
            with self.subTest(n_clusters=bad), self.assertRaises(ValueError):
                cluster_centroids(self.x, "emeans", bad)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(epochs=bad), self.assertRaises(ValueError):
                cluster_centroids(self.x, "emeans", 3, epochs=bad)
        for bad in (np.zeros((2, 3)), np.array([[np.nan, 1, 2]]), np.array([])):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                cluster_centroids(bad, "emeans", 1)

    def test_single_cluster(self):
        np.testing.assert_array_equal(
            cluster_centroids(self.x, "emeans", 1), np.zeros(300, dtype=int)
        )

    def test_emeans_uses_final_assignment(self):
        calls = []
        class FakeEmeans:
            def __init__(self, d, k, **kwargs):
                calls.append((d, k, kwargs))
            def train(self, x):
                self.x = x
                return None, np.full(len(x), -1)
            def assign(self, x):
                np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6)
                self.assert_same_input(x)
                return np.zeros(len(x)), np.repeat([0, 1, 2], 100)
            def assert_same_input(self, x):
                assert self.x is x
        module = types.ModuleType("faiss.contrib.e_means")
        module.NumpyEmeans = FakeEmeans
        with patch.dict(sys.modules, {"faiss.contrib.e_means": module}):
            labels = cluster_centroids(self.x, "emeans", 3, epochs=2.5, seed=7)
        self.assertEqual(calls, [(3, 3, {"nepochs": 2.5, "seed": 7})])
        np.testing.assert_array_equal(labels, np.repeat([0, 1, 2], 100))

    def test_real_emeans_if_installed(self):
        try:
            from faiss.contrib.e_means import NumpyEmeans
        except ImportError:
            self.skipTest("optional FAISS e-means backend not installed")
        labels = cluster_centroids(self.x, "emeans", 3)
        self.assertEqual(labels.shape, (300,))
        self.assertEqual(len(set(labels)), 3)
        self.assertTrue(all(len(set(group)) == 1 for group in np.split(labels, 3)))


if __name__ == "__main__":
    unittest.main()
