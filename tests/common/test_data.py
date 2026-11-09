from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from PIL import Image

from advpur.common.data import MstarDataset, PairedDataset, dataset_fingerprint
from advpur.common.artifacts import file_hash
from tests.helpers import make_mstar


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = make_mstar(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_balanced_limit_and_input_range(self):
        dataset = MstarDataset(self.root, "train", limit=2, expected_size=16)
        self.assertEqual([dataset[i][1] for i in range(2)], [0, 1])
        self.assertEqual(tuple(dataset[0][0].shape), (1,16,16))
        self.assertTrue(0 <= dataset[0][0].min() <= dataset[0][0].max() <= 1)

    def test_manifest_duplicate_rejected(self):
        self.manifest["records"].append(self.manifest["records"][0])
        (self.root/"conversion_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            MstarDataset(self.root,"train",expected_size=16)

    def test_v3_recorded_png_digest_detects_modified_image(self):
        for record in self.manifest['records']:
            record['png_sha256']=file_hash(self.root/record['output'])
        (self.root/'conversion_manifest.json').write_text(json.dumps(self.manifest),encoding='utf-8')
        Image.fromarray(np.zeros((16,16),dtype=np.uint8)).save(self.root/'train/class_a/sample0.png')
        with self.assertRaisesRegex(ValueError,'PNG differs'):
            MstarDataset(self.root,'train',expected_size=16)

    def test_content_fingerprint_changes_when_png_changes(self):
        before=dataset_fingerprint(MstarDataset(self.root,"train",expected_size=16))
        Image.fromarray(np.zeros((16,16),dtype=np.uint8)).save(self.root/"train/class_a/sample0.png")
        after=dataset_fingerprint(MstarDataset(self.root,"train",expected_size=16))
        self.assertEqual(before["manifest_sha256"],after["manifest_sha256"])
        self.assertNotEqual(before["content_sha256"],after["content_sha256"])

    def test_reference_pairing_by_id_and_hash(self):
        data=MstarDataset(self.root,"train",expected_size=16)
        derived=self.root/"derived"
        derived.mkdir()
        rows=[]
        for record in reversed(data.records):
            destination=derived/record["output"].replace('.png','.npy')
            destination.parent.mkdir(parents=True,exist_ok=True)
            np.save(destination,np.full((1,16,16),.25,dtype=np.float32))
            rows.append({"sample_id":record["output"],"output":str(destination.relative_to(derived)),"sha256":file_hash(destination)})
        (derived/"manifest.json").write_text(json.dumps({"source_manifest_sha256":file_hash(data.manifest_path),"records":rows}),encoding='utf-8')
        paired=PairedDataset(data,derived)
        self.assertEqual(paired[0][3], data[0][2])
        self.assertAlmostEqual(float(paired[0][1].mean()), .25)
        (derived/rows[0]['output']).write_bytes(b'changed')
        with self.assertRaises(ValueError):PairedDataset(data,derived)

    def test_incompatible_image_size_rejected(self):
        data=MstarDataset(self.root,"train",expected_size=128)
        with self.assertRaises(ValueError):data[0]
