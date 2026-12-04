import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from advpur.common.artifacts import file_hash
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs


class MstarStandardCacheTests(unittest.TestCase):
    def test_matches_by_id_and_rejects_wrong_split_or_classifier(self):
        with TemporaryDirectory() as work:
            root = Path(work)

            def write(path, value):
                (root / path).write_text(json.dumps(value), encoding="utf-8")

            ids = ["test/A/a.png", "test/A/b.png"]
            records = [{"output": sid, "model_split": "test", "class": "A", "png_sha256": sid} for sid in ids]
            write("conversion.json", {"records": records})
            manifest_hash = file_hash(root / "conversion.json")
            data = SimpleNamespace(split="test", classes=["A"], manifest_sha256=manifest_hash,
                                   class_to_idx={"A": 0}, manifest_path=root / "conversion.json",
                                   channels=1, expected_size=2)
            write("metadata.json", {"command": "mstar-standard-attacks", "status": "complete", "run_id": "example"})
            write("inputs.json", {"split": "test", "class_names": ["A"], "conversion_manifest_sha256": manifest_hash,
                                  "samples": [{"id": i, "path": sid, "label": 0, "png_sha256": sid}
                                              for i, sid in enumerate(reversed(ids))]})
            group = "resnet18/pgd_8_255"
            (root / group).mkdir(parents=True)
            arrays = np.broadcast_to(np.array([0.02, 0.01], dtype=np.float32).reshape(2, 1, 1, 1), (2, 1, 2, 2))
            images = root / group / "adv_images.npy"
            np.save(images, arrays)
            classifier = {"architecture": "resnet18", "sha256": "classifier-digest"}
            write(f"{group}/manifest.json", {"checkpoint_sha256": classifier["sha256"], "architecture": "resnet18",
                                             "shape": list(arrays.shape), "adv_sha256": file_hash(images),
                                             "attack": {"name": "pgd", "norm": "Linf", "epsilon": 8 / 255}})
            cases = [{"name": "pgd8", "cache_group": group, "target": "classifier", "algorithm": "pgd",
                      "norm": "linf", "epsilon": 8 / 255}]

            output = MstarStandardAttackInputs(root, data, cases, classifier).batch(
                "pgd8", torch.zeros(2, 1, 2, 2), torch.zeros(2, dtype=torch.long), ids,
            )
            torch.testing.assert_close(output[:, 0, 0, 0], torch.tensor([0.01, 0.02]))
            with self.assertRaisesRegex(ValueError, "Classifier"):
                MstarStandardAttackInputs(root, data, cases, {**classifier, "sha256": "other"})
            data.split = "val"
            with self.assertRaisesRegex(ValueError, "data split"):
                MstarStandardAttackInputs(root, data, cases, classifier)
