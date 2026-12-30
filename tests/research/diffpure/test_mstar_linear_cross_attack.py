"""Small CPU checks of pairing, linear probes, offline interventions and cache identity."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from advpur.research.diffpure.mstar_linear import first_geometry as fg
from advpur.research.diffpure.mstar_linear.cross_attack import engine as e, probes as pr, protocol as p
from advpur.research.diffpure.mstar_linear.cross_attack import response as r


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.fc = nn.Linear(16,10)

    def forward(self,x):
        return self.backbone.fc((2*x-1).flatten(1))


class PairedProbeTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(322)
        self.labels = torch.arange(10).repeat(3)

    def test_fixed_ids_do_not_depend_on_order_or_scores(self):
        ids = [f"chip-{i}" for i in range(30)]
        args = (ids, self.labels.tolist())
        out = p.select(*args, range(30), ids[:10], 2)
        self.assertEqual(out,p.select(*args, range(29,-1,-1), ids[:10], 2))
        self.assertEqual(set(out),set(ids[10:]))
        self.assertEqual([ids.index(k)%10 for k in out], list(range(10))*2)
        with self.assertRaises(ValueError):
            p.select(*args, range(30), ids[:11], 2)
        with self.assertRaises(ValueError):
            p.select(*args, [1,1], [], 1)

    def test_ridge_matches_native_primal_high_and_low_rank(self):
        for width in (7,80):
            x = torch.randn((30,width),generator=self.rng)
            x[:,0] = 1
            baseline = fg.fit(x, self.labels)
            z = pr.ridge(x,self.labels)
            torch.testing.assert_close(z,baseline,rtol=1.e-9,atol=1.e-9)
        with self.assertRaises(ValueError):
            pr.ridge(x[1:9],self.labels[1:9])

    def test_margins_ignore_clean_errors_and_include_ties(self):
        x = torch.eye(10,dtype=torch.double)
        model = dict(heads=dict(probe=(x,torch.zeros(10))),separation=2.)
        y = torch.arange(10)
        a = x.clone()
        a[0] = x[1]
        b = a.clone()
        b[1] = x[2]
        b[2] = (x[2]+x[3])/2
        b[3] = .75*x[3]+.25*x[4]
        g = pr.movement(a,b,model,y)
        self.assertEqual(int(g["ok"].sum()),9)
        self.assertEqual(g["crossed"].nonzero().flatten().tolist(),[1,2])
        self.assertEqual(g["pressure"][:4].tolist(),[0.,2.,1.,.5])
        self.assertAlmostEqual(float(g["harmful_cos"][1]),1.)
        self.assertTrue(all(torch.isfinite(v).all() for v in g.values()))

    def test_feature_intervention_and_class_roll(self):
        x = torch.eye(10).repeat(3,1)
        model = pr.fit(x,self.labels)
        actual = x.roll(1,0)
        part = pr.paired_features(x,actual,model,self.labels)
        self.assertTrue(torch.equal(part["same_class"].argmax(1),self.labels.roll(1)))
        with self.assertRaises(ValueError):
            pr.paired_features(x,actual,model,self.labels.roll(1))
        matches = pr.direction_controls(x,actual,2*actual-x,model)
        torch.testing.assert_close(matches["short_actual"],matches["short_frozen"])
        self.assertTrue(torch.equal(self.labels,pr.decode(pr.encode(self.labels))))

    def test_tap_includes_native_normalization_only_once(self):
        net = Reader().eval()
        x = torch.rand((30,1,4,4), generator=self.rng)
        obs = e.collect({"resnet18":net}, x, x, e.raw, "cpu")
        tap = obs["features"]["raw","resnet18"]
        torch.testing.assert_close(tap,(2*x-1).flatten(1))
        self.assertFalse(net.backbone.fc._forward_pre_hooks)
        heads = e.models(obs,self.labels,diagnostics=("raw",))
        result = e.evaluate({"resnet18":net},obs,obs,heads,self.labels)
        obj = result["stages"]["raw"]["readers"]["resnet18"]
        self.assertTrue(obj["geom"]["same"].all())
        self.assertEqual(int(obj["geom"]["crossed"].sum()),0)
        self.assertTrue(torch.equal(obj["pred"]["probe"],obj["pred"]["raw_probe"]))

    def test_interventions_match_norms_despite_clipping(self):
        x = torch.randn((4,1,8,8),generator=self.rng)
        delta = .04*torch.randn(x.shape,generator=self.rng)
        delta[0] = 0
        alt = x-.5*delta
        g, ratio = r.projection(delta,alt-x)
        self.assertEqual(g[0],0)
        torch.testing.assert_close(g[1:],torch.full_like(g[1:],-.5),atol=1.e-6,rtol=0)
        torch.testing.assert_close(g,-ratio,atol=1.e-6,rtol=0)
        tests = r.counterfactual(delta,x,alt)
        base = x.clamp(0,1)
        torch.testing.assert_close(tests["orthogonal"],base)
        torch.testing.assert_close(tests["reflected"],(x+.5*delta).clamp(0,1))
        torch.testing.assert_close(r.norm(tests["matched_frozen"]-base),r.norm(tests["matched_real"]-base))
        self.assertTrue(all(torch.equal(t[0],base[0]) for t in tests.values()))

    def test_stationary_denoising_uses_clean_training_spectrum(self):
        train = torch.ones(5,1,6,6)*.125
        x = torch.randn(train.shape,generator=self.rng)
        filt = r.linear_filter(train,.1)
        torch.testing.assert_close(r.filter_image(filt,x),train)

    def test_results_bind_both_stamp_and_file(self):
        with TemporaryDirectory() as tmp:
            path = e.filename(Path(tmp),"a","attack")
            obj = {"labels":self.labels}
            result = e.persist(path,{"sample":"A"},obj)
            torch.testing.assert_close(result,obj)
            with self.assertRaises(ValueError):
                e.restore(path,{"sample":"B"})
            path.write_bytes(b"partial")
            with self.assertRaises(ValueError):
                e.restore(path,{"sample":"A"})

class RestoreTests(unittest.TestCase):
    def test_guidance_partners_exist_only_on_training_routes(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import restore as m
        for phase in m.PHASES:
            for key in p.READERS:
                self.assertTrue(set(m.stages(phase,key)) <= set(m.stages(phase)))
                self.assertLessEqual(len(m.targets(phase,key)),1)
        self.assertEqual(m.targets("direct75_20","mobilenet_v1"),())
        self.assertEqual(m.stages("spatial","vgg19"),["local","joint"])
        self.assertEqual(m.stages("shared","mobilenet_v1"),["ddim01","ddim10","ddim20","shared__mobilenet_v1"])
        with self.assertRaises(ValueError):
            m.stages("unknown")

    def test_bias_and_paired_decomposition_with_unmodified_examples(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import restore as m
        x = torch.zeros((2,1,3,3))
        d = torch.ones_like(x)*.125
        d[0] = 0
        normal = dict(images={"v":x+.25*d})
        observed = dict(images={"v":x+.75*d})
        details = m.quality(observed,normal,x+d,x)["v"]
        self.assertEqual(details["nonzero"].tolist(),[False,True])
        self.assertEqual(details["bias"].tolist(),[0.,.25])
        self.assertEqual(details["gain"].tolist(),[0.,.5])
        self.assertEqual(details["error"].tolist(),[0.,.75])

class AnalysisTests(unittest.TestCase):
    def test_complete_contrasts_have_one_row_per_pair(self):
        from types import SimpleNamespace
        from advpur.research.diffpure.mstar_linear.cross_attack import analysis as an
        pairs=an.contrasts(SimpleNamespace(items={"shared":{}}))
        self.assertEqual(len(pairs),len(set(pairs)))
        self.assertEqual(pairs.count(("first","ddim20")),1)
        self.assertIn(("shared_guided_original","direct75_120_guided_original"),pairs)

    def test_paired_repeated_views_average_before_resampling(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import analysis as an
        from advpur.research.diffpure.mstar_linear.spatial import audit
        st=an.Study.__new__(an.Study)
        st.labels=torch.arange(10).repeat(2)
        st.draws=audit.indices(len(st.labels))
        a,b=st.labels<4,st.labels<6
        val=an.paired(a,b)
        self.assertEqual(val,dict(first_only=0,second_only=4,both=8,neither=8))
        entry=next(st.compare("check",{("A","one"):(a,b),("B","two"):(b,a)}))
        self.assertEqual(entry["routes"],2)
        self.assertEqual(entry["n"],20)
        self.assertEqual((entry["delta"],entry["low"],entry["high"]),(0.,0.,0.))

    def test_digest_normalizes_checkout_endings_and_separates_readers(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import analysis as an
        with TemporaryDirectory() as folder:
            path=Path(folder)/"table"
            path.write_bytes(b"x\r\ny\r\n")
            before=an.normalized_hash(path)
            path.write_bytes(b"x\ny\n")
            self.assertEqual(before,an.normalized_hash(path))
        self.assertEqual(an.view("direct75_120__vgg19"),"direct75_120_guided")
        self.assertEqual(an.view("joint"),"joint")

class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.rng=torch.Generator().manual_seed(861)
        self.y=torch.arange(10).repeat(3)

    def test_no_self_products_or_bias_in_class_contrast(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import diagnostics as d
        u,v=[torch.randn((30,11),generator=self.rng,dtype=torch.double) for _ in range(2)]
        same=self.y[:,None]==self.y[None,:]
        inner=u@v.T
        expected=inner[same & ~torch.eye(30,dtype=torch.bool)].mean()-inner[~same].mean()
        self.assertAlmostEqual(d.class_contrast(u,v,self.y),float(expected))
        self.assertAlmostEqual(d.class_contrast(u+28,v-9,self.y),float(expected))
        self.assertAlmostEqual(d.class_contrast(v,u,self.y),float(expected))
        with self.assertRaises(ValueError):
            d.class_contrast(u[:-1],v[:-1],self.y[:-1])
        known=torch.eye(10).repeat(3,1)
        rows=list(d.alignment({"clean":known,"flipped":-known},self.y))
        self.assertAlmostEqual(rows[1]["relative"],-1.)
        self.assertAlmostEqual(rows[2]["relative"],1.)

    def test_stationary_affine_surrogate_recovers_translated_inputs(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import diagnostics as d
        x=torch.randn((6,1,16,16),generator=self.rng,dtype=torch.double)
        y=torch.randn((3,1,16,16),generator=self.rng,dtype=torch.double)
        filt=d.Approximation.fit(x,2*x.roll(1,-1)+1)
        torch.testing.assert_close(filt.predict(y)["stationary"],2*y.roll(1,-1)+1)
        torch.testing.assert_close(filt.change(y),2*y.roll(1,-1))
        filt=d.Approximation.fit(x,3.-x)
        torch.testing.assert_close(filt.predict(y)["affine"],3.-y)
        with self.assertRaises(ValueError):
            d.Approximation.fit(x*0,x)

    def test_fourier_energy_and_projection_partition(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import diagnostics as d
        x,y=[torch.randn((12,1,32,32),generator=self.rng,dtype=torch.double) for _ in range(2)]
        result=list(d.spectral(x,y))
        self.assertEqual(len(result),4)
        self.assertAlmostEqual(sum(v["share"] for v in result),1.)
        signed=sum(v["share"]*v["gain"] for v in result)
        self.assertAlmostEqual(signed,float((x*y).sum()/x.square().sum()))
        power=sum(v["share"]*v["length_ratio"]**2 for v in result)
        self.assertAlmostEqual(power,float(y.square().sum()/x.square().sum()))

    def test_all_equal_directions_respect_box_and_zero_examples(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import diagnostics as d
        x,t,z=[torch.randn((30,1,32,32),generator=self.rng) for _ in range(3)]
        t[0]=0
        out=d.substitute(t,x,x+.5*t,z)
        lengths=[r.norm(v-x.clamp(0,1)) for k,v in out.items() if k.startswith("equal_")]
        for length in lengths:
            self.assertEqual(float(length[0]),0.)
            torch.testing.assert_close(length,lengths[0],atol=1.e-6,rtol=3.e-6)
        self.assertTrue(all(v.min()>=0 and v.max()<=1 for v in out.values()))

class AuditTests(unittest.TestCase):
    def test_source_paired_exact_tail_and_single_direction(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import checks
        self.assertEqual(checks.mcnemar(0,0),1.)
        self.assertEqual(checks.mcnemar(0,5),.0625)
        self.assertEqual(checks.mcnemar(1,4),checks.mcnemar(4,1))
        self.assertEqual(checks.mcnemar(4,4),1.)
        with self.assertRaises(ValueError):
            checks.mcnemar(-1,5)

    def test_per_chip_transfer_ignores_correct_cases_in_recovery_denominator(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import checks
        from unittest.mock import patch
        route=("resnet18","pgd_8_255")
        class Stub:
            items={"first":{route:{"stages":{"first":{}}}}}
            def hit(self,pair,stage,key=None,head=None,phase=None):
                if pair==(None,None):
                    return torch.tensor([True,True,False,True])
                if stage=="raw":
                    return torch.tensor([False,True,False,False])
                return torch.tensor([True,False,True,False])
        with patch.object(checks.a,"groups",return_value=[route]):
            rows=list(checks.transfer(Stub()))
        self.assertEqual(len(rows),6)
        row=rows[0]
        self.assertEqual((row["gained"],row["recovered"],row["lost"],row["eligible"]),(2,1,1,2))
        self.assertEqual((row["both_eligible"],row["both_recovered"]),(2,1))

    def test_scaling_preserves_baseline_but_exposes_unstable_channels(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import diagnostics as d
        y=torch.arange(10).repeat(3)
        x=torch.randn((30,60),generator=torch.Generator().manual_seed(264))
        x[:,0]=0
        x[0,0]=1.e-4
        variants=d.scale_models(x,y)
        self.assertEqual(variants["rare"],1)
        torch.testing.assert_close(variants["heads"]["channel"],pr.ridge(x,y))
        w,_=variants["heads"]["suppress_rare"]
        self.assertEqual(float(w[0].norm()),0.)
        self.assertTrue(all(abs(float(fg.scores(h,x).mean(0).sum())-1.)<1.e-7
                            for h in variants["heads"].values()))

class ConsistencyTests(unittest.TestCase):
    def test_intersections_require_the_same_original_under_all_routes(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import consistency
        hit=torch.ones((4,5,10),dtype=torch.bool)
        for i in range(4):
            hit[i,i,i]=False
        result=consistency.intersect(hit)
        self.assertEqual(result["all_joint"],6)
        self.assertEqual(result["all_per_reader"],90.)
        self.assertEqual(result["none_joint"],0)
        with self.assertRaises(ValueError):
            consistency.intersect(hit.float())

    def test_factors_share_corruption_and_prediction(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import extension as ex
        y=torch.randn((3,1,9,9),generator=torch.Generator().manual_seed(7))
        e=y.flip(-1)
        a,b=ex.subtract_pair(y,e,.2,.35)
        torch.testing.assert_close(a-b,.15*e)
        with self.assertRaises(ValueError):
            ex.subtract_pair(y,e,.35,.2)
        self.assertEqual(ex.FACTOR[100],("matched100","over100","weak","first"))

    def test_absolute_and_within_treatment_denominators_are_distinct(self):
        from advpur.research.diffpure.mstar_linear.cross_attack import consistency
        inputs=[dict(source=k,stage="raw",left="clean",right="clean",clean_signal=10) for k in p.READERS]
        inputs.append(dict(source="resnet18",stage="first",left="clean",right="cw",
                           clean_signal=2,right_signal=2,alignment=2))
        row,=list(consistency.signal(inputs))
        self.assertEqual(row["clean_attacked"],1.)
        self.assertEqual(row["cross_relative_to_raw"],.2)
        self.assertEqual(row["difference"],0.)


class FailureCohortTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        self.masks = runpy.run_path(str(root / "scripts/research/diffpure/mstar_linear/cross_attack/verify.py"))["failure_masks"]

    def test_intersection_requires_both_raw_heads_clean_correct_and_every_attack_wrong(self):
        clean = dict(probe=[[1, 1, 0, 1, 1]], original=[[1, 1, 1, 0, 1]])
        attacked = dict(probe=[[0]*5, [0, 1, 0, 0, 0]], original=[[0, 0, 0, 0, 1], [0]*5])
        self.assertEqual(self.masks(clean, attacked),
                         dict(all=set(range(5)), probe_failed={0, 2, 3, 4},
                              clean_probe_failed={0, 3, 4}, both_failed={0}))

    def test_missing_head_condition_or_chip_rejected(self):
        rows = dict(probe=[[True, True]], original=[[True, True]])
        with self.assertRaises(ValueError):
            self.masks(rows, dict(probe=[[False, False]], original=[[False]]))
        with self.assertRaises(ValueError):
            self.masks(rows, dict(probe=[[False, False]]*2, original=[[False, False]]))
