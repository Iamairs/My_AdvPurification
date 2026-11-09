from pathlib import Path
import json
import tempfile
import unittest
import yaml

from advpur.comparisons.report import compare


class ComparisonTests(unittest.TestCase):
    def make_run(self, root, name, ids='same', status='completed', attacks=None):
        directory=root/name;directory.mkdir()
        meta={'status':status,'profile':'smoke','method':name,'run_id':name,'seed':0,'artifacts':{
            'data':{'manifest_sha256':'manifest','sample_ids_sha256':ids,'content_sha256':'content','classes':['a','b']},
            'models':{'classifier':{'sha256':'weight'}},
            'summary':{'count':2,'prediction_repeats':1,'clean_accuracy':1.,'empirical_union_accuracy':.5,'clean_seconds_per_image':.01,'purification_nfe_per_draw':2,'attacks':{}}}}
        (directory/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
        (directory/'config.resolved.yaml').write_text(yaml.safe_dump({'attacks':attacks or []}),encoding='utf-8')
        return directory

    def config(self,root):return {'paths':{'outputs':str(root/'output')},'dataset':{'name':'mstar'},'classifier':{'name':'r18'},'comparison':{'include_smoke':True}}

    def test_differing_samples_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            a=self.make_run(root,'diffpure')
            b=self.make_run(root,'rrpd',ids='different')
            with self.assertRaises(ValueError):compare(self.config(root),[a,b])

    def test_same_weights_with_different_normalization_are_not_same_classifier(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); a = self.make_run(root, 'diffpure'); b = self.make_run(root, 'rrpd')
            for path, mean in ((a, .1), (b, .9)):
                p = path/'metadata.json'; meta = json.loads(p.read_text(encoding='utf-8'))
                meta['artifacts']['models']['classifier'].update(mean=mean, std=1.)
                p.write_text(json.dumps(meta), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Classifiers differ'):
                compare(self.config(root), [a, b])

    def test_failed_run_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);a=self.make_run(root,'diffpure',status='failed')
            with self.assertRaises(ValueError):compare(self.config(root),[a])

    def test_real_expert_identity_is_checked_for_historical_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);a=self.make_run(root,'diffpure');b=self.make_run(root,'rrpd')
            path=b/'metadata.json';meta=json.loads(path.read_text(encoding='utf-8'))
            meta['artifacts']['models']['experts']=[{'role':'adversarial','sha256':'another_weight'}]
            path.write_text(json.dumps(meta),encoding='utf-8')
            cfg=self.config(root);cfg['comparison']['allow_different_classifiers']=False
            with self.assertRaisesRegex(ValueError,'Classifiers differ'):compare(cfg,[a,b])

    def test_differing_batch_sizes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            a=self.make_run(root,'diffpure');b=self.make_run(root,'rrpd')
            for path,size in ((a,1),(b,2)):
                (path/'config.resolved.yaml').write_text(yaml.safe_dump({'evaluation':{'batch_size':size},'attacks':[]}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'batch sizes'):
                compare(self.config(root),[a,b])

    def test_matching_runs_generate_traceable_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            a=self.make_run(root,'diffpure');b=self.make_run(root,'rrpd')
            output=compare(self.config(root),[a,b])
            self.assertTrue((output/'results.csv').is_file())
            self.assertEqual(len(json.loads((output/'comparison.json').read_text(encoding='utf-8'))['sources']),2)
