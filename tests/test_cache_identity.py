import tempfile
import unittest
from pathlib import Path

import numpy as np

from atomization.cache_identity import (
    atom_fingerprint, embedding_fingerprint, save_cache_metadata, verified_cache,
)


class CacheIdentityTests(unittest.TestCase):
    def test_atom_order_and_model(self):
        atoms = [{"paper_id": "a", "text": "one"}, {"paper_id": "b", "text": "two"}]
        a = atom_fingerprint(atoms, "bge")
        self.assertNotEqual(a, atom_fingerprint(atoms[::-1], "bge"))
        self.assertNotEqual(a, atom_fingerprint(atoms, "other"))
        self.assertNotEqual(a, atom_fingerprint([atoms[0], {"paper_id": "b", "text": "new"}], "bge"))

    def test_cache_bytes_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.npy"
            vectors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
            self.assertFalse(verified_cache(path, "atoms", vectors))
            save_cache_metadata(path, "atoms", vectors)
            self.assertTrue(verified_cache(path, "atoms", vectors))
            self.assertFalse(verified_cache(path, "different", vectors))
            self.assertFalse(verified_cache(path, "atoms", vectors[::-1]))
            self.assertNotEqual(embedding_fingerprint(vectors), embedding_fingerprint(vectors.reshape(1, 4)))


if __name__ == "__main__":
    unittest.main()
