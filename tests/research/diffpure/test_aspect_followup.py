"""Controls that separate feature choice, actual angle labels and paired statistics."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT/"scripts/research/diffpure/aspect_discrimination"
with patch.object(sys,"path",[str(ROOT/"src"),str(SCRIPT),*sys.path]):
    from advpur.research.diffpure.aspect_discrimination import prototypes as p
    from advpur.research.diffpure.aspect_discrimination import objectives
    from advpur.research.diffpure.aspect_discrimination.cached_screen import EndpointScreen
    from advpur.research.diffpure.aspect_discrimination.matched_readouts import measure
    from advpur.research.diffpure.aspect_discrimination.chain import Pipeline
    from advpur.research.diffpure.aspect_discrimination.reference import ReferenceChain, Restore
    from advpur.research.diffpure.aspect_discrimination.templates import BoundedFusion, TemplateClassifier, quantize
    from adversarial_tune import attack_and_observe, plan
    from feature_only import criterion
    from tests.research.diffpure.test_aspect_discrimination import DummyPurifier
    from summarize_adaptive import matched, verify_batch
    from summarize_extra import summarize_seeds
    from second_cohort import draw
    from replay_candidates import choose, evaluate, records
    from paired_edits import groups as edit_groups, measured
    from tune_geometry import match_edits
    from static_ablation import compose, decompose
    from verify_archive import paired_counts
    from eot_sensitivity import audit as audit_noise
    from matched_input_examples import select as select_examples
    from matched_views import sector
    import reproduce
    import adaptive
    import replay_candidates


def rows():
    return [dict(sample=str(i),split="train",az=a,label=i//6)
            for i,a in enumerate([350,1,100,120,220,250]*2)]


class TestPrototype(unittest.TestCase):
    def test_circular_sector_and_shuffle(self):
        angles = torch.tensor([359.,0.,7.49,7.5,352.5,360.,-10.])
        self.assertEqual(p.sectors(angles,24).tolist(),[0,0,0,1,0,0,23])
        records = rows()
        h = torch.eye(12)
        original = p.build_bank(h,records,"angle",3,classes=2)
        shuffled = p.build_bank(h,records,"shuffle",3,seed=81,classes=2)
        torch.testing.assert_close(original[1],shuffled[1])
        self.assertFalse(torch.equal(original[2],shuffled[2]))
        duplicate = p.build_bank(h,records,"shuffle",3,seed=81,classes=2)
        torch.testing.assert_close(shuffled[2],duplicate[2])
        self.assertEqual(original[1].tolist(),[[2,2,2],[2,2,2]])
        self.assertTrue(torch.equal(original[0][0,:,6:],torch.zeros(3,6)))

    def test_invalid_training_population(self):
        h = torch.eye(12)
        for case in ("holdout","duplicate","empty","missing"):
            records = rows()
            bins = 3
            if case=="holdout":
                records[0]["split"] = "test"
            elif case=="duplicate":
                records[0]["sample"] = "9"
            elif case=="missing":
                records[0]["az"] = float("nan")
            else:
                bins = 20
            with self.assertRaises(ValueError):
                p.build_bank(h,records,"angle",bins,classes=2)

    def test_appearance_has_no_angle_input(self):
        records = rows()
        h = torch.eye(6).repeat(2,1)
        a = p.build_bank(h,records,"cluster",3,seed=141,classes=2)
        for r in records:
            r["az"] = 0.
        b = p.build_bank(h,records,"cluster",3,seed=141,classes=2)
        torch.testing.assert_close(a[0],b[0])
        self.assertEqual(a[1].sum().item(),len(h))
        self.assertTrue((a[1]>0).all())

    def test_gallery_mass_and_gradient(self):
        records = rows()[:7]
        h = torch.tensor([[1.,0.]]*6+[[0.,1.]])
        v,c,_ = p.build_bank(h,records,"gallery",1,classes=2)
        x = torch.tensor([[.3,.3],[-.1,-.2]],requires_grad=True)
        output = p.logits(x,v,c,.1)
        self.assertAlmostEqual(float(output[0,0].detach()),float(output[0,1].detach()),places=5)
        torch.testing.assert_close(output,p.logits(x,v,c,.1,"max"))
        self.assertTrue((output[1]<0).all())
        grad, = torch.autograd.grad(output[:,0].sum(),x)
        self.assertTrue(torch.isfinite(grad).all() and (grad.norm(dim=1)>0).all())


class TestEndpointScreen(unittest.TestCase):
    def setUp(self):
        self.pur = DummyPurifier()
        self.screen = EndpointScreen(self.pur,"cpu")
        self.x = torch.rand(3,1,4,4)
        self.base = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(16,10)).eval()
        self.chain = Pipeline(self.pur,self.base).eval()

    def test_full_chain_matches_shared_endpoints(self):
        y = torch.tensor([2,5,1])
        bank = quantize(torch.rand(20,16)).view(10,2,16)
        templates = TemplateClassifier(bank)
        restorer = Restore(bank,torch.rand(20,1,4,4))
        methods = [self.chain,Pipeline(self.pur,self.base,adapter=torch.nn.Conv2d(1,1,1)),
                   Pipeline(self.pur,templates),ReferenceChain(self.pur,self.base,restorer),
                   BoundedFusion(templates,self.chain)]
        pool = {"clean":self.x,"own_margin":1-self.x}
        for i,model in enumerate(methods):
            args = (model.eval(),pool,y,20,[213,302,456],"cpu")
            reference = evaluate(*args)
            actual = evaluate(*args,screen=self.screen,check=True)
            for key in ("screen","final"):
                torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0)
            self.assertEqual(actual["checked"],len(y))
            self.assertEqual(actual["reused"],len(pool) if i else 0)
        self.assertEqual(len(self.screen.cache),len(pool))

    def test_paired_measurement_uses_actual_edits_and_original_draws(self):
        class Edit(torch.nn.Module):
            def forward(self,x):
                return x+.01
        chains = {"base":self.chain,"near":Pipeline(self.pur,self.base,adapter=Edit()).eval()}
        y = torch.arange(3)
        x = torch.full_like(self.x,.5)
        scores = measure(chains,x,y,901,example="near")
        self.assertTrue(torch.allclose(scores["rms"]["near"],torch.full((3,),2.55)))
        for name,model in chains.items():
            torch.manual_seed(901)
            mean = replay_candidates.pgd.mean_logits(model,x,5)
            rival = mean.masked_fill(torch.nn.functional.one_hot(y,10).bool(),-torch.inf).amax(1)
            torch.testing.assert_close(scores["gap"][name],mean[y,y]-rival,atol=0,rtol=0)
            torch.testing.assert_close(scores["pred"][name],mean.argmax(1))
        z = scores["preview"]["endpoint"]
        torch.testing.assert_close(scores["preview"]["edited"],z+.01,atol=0,rtol=0)
        with self.assertRaises(ValueError):
            measure(chains,x,y,901,example="base")
        with self.assertRaises(ValueError):
            measure({"base":self.chain.train()},x,y,901)

    def test_paired_gallery_groups_cannot_be_selected_by_filename(self):
        table = {}
        for i in reversed(range(200)):
            for j,key in enumerate(("pgd","image_near_8101")):
                table[key,f"{i:03d}"] = dict(label="0",cohort="a",image_near_8101=str((i//(1+j))%2))
        rows = list(select_examples(table))
        self.assertEqual([v[1] for v in rows],[50]*4)
        self.assertEqual(sorted(v[2] for v in rows),["100","101","102","103"])

    def test_reuse_only_when_images_and_seeds_match(self):
        with torch.no_grad():
            def predict(x,seed):
                return self.screen.predict(self.chain,x,x,seed)
            a = predict(self.x,1)
            b = predict(self.x.clone(),1)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertFalse(torch.equal(a,predict(self.x,2)))
            self.assertFalse(torch.equal(a,predict(1-self.x,1)))
            self.assertEqual((len(self.screen.cache),self.screen.hits),(3,1))

    def test_ce_subset_matches_an_independent_full_replay(self):
        class Reader(torch.nn.Module):
            def forward(self,x):
                return x+torch.randn_like(x)*.001
        net = Reader().eval()
        x = torch.eye(3,10)
        pool = {"clean":x,"own_margin":x*.8,"own_ce":x.roll(1,1),"ddim_margin":x*.9}
        args = (torch.arange(3),40,[311,432,543],"cpu")
        result = evaluate(net,pool,*args)
        subset = evaluate(net,{k:v for k,v in pool.items() if k!="own_ce"},*args)
        torch.testing.assert_close(result["common_final"],subset["final"],atol=0,rtol=0)
        self.assertFalse(torch.equal(result["final"],result["common_final"]))
        pool["own_ce"] = x
        same = evaluate(net,pool,*args)
        torch.testing.assert_close(same["common_final"],same["final"],atol=0,rtol=0)

    def test_disallow_gradient_training_and_invalid_inputs(self):
        with self.assertRaises(RuntimeError):
            self.screen.predict(self.chain,self.x,self.x,1)
        with torch.no_grad():
            with self.assertRaises(RuntimeError):
                self.screen.predict(self.chain.train(),self.x,self.x,1)
            with self.assertRaises(ValueError):
                self.screen.predict(self.chain.eval(),self.x,1-self.x,1)
            for net in (Pipeline(DummyPurifier(),self.base),Pipeline(self.pur,self.base,zero=True)):
                with self.assertRaises(ValueError):
                    self.screen.predict(net.eval(),self.x,self.x,1)


class TestAnalysis(unittest.TestCase):
    def test_verified_inputs_cannot_be_wrong_without_diffusion(self):
        d = [1,0,1,0,1,0]
        s = [1,1,1,1,0,0]
        r = [1,1,0,0,0,0]
        report = decompose(d,s,r)
        self.assertEqual(report["verified"],2)
        for key in ("lost_verified","lost_unverified","both_correct_unverified","saved"):
            self.assertEqual(report[key],1)
        self.assertEqual(report["harmed"],2)
        with self.assertRaises(ValueError):
            decompose(d,s,[1,1,0,0,0,1])

    def test_paired_recount_catches_reversed_and_inflated_counts(self):
        a,b = [True,True,False,True],[False,False,True,True]
        rec = matched(a,b)
        paired_counts(rec,a,b)
        for changed in (dict(saved=1),dict(harmed=2),dict(n=8),dict(exact_p=0),dict(delta_pp=0)):
            with self.assertRaises(ValueError):
                paired_counts({**rec,**changed},a,b)

    def test_nested_eot_comparison_rejects_reordered_or_mismatched_chips(self):
        ids = list(range(100))
        methods = ("ddim","image_near_8101","image_same_8101")
        def source(eot,loss,n):
            cfg = dict(batch=20,source="source",repeats=5,check=117,search=201,decision=312,
                       ids=ids[:n],code={"a":"same"},config=dict(loss=loss,eot=eot))
            return dict(config=cfg,hashes={m:m for m in methods})
        protocols = [source(2,"ce",100),source(4,"ce",40),source(4,"margin",100)]
        self.assertEqual(audit_noise(protocols),ids[:40])
        for changed in (dict(ids=ids[1:41]),dict(search=301),dict(code={}),dict(config=dict(loss="ce",eot=8))):
            with self.assertRaises(ValueError):
                middle = protocols[1]
                audit_noise([protocols[0],dict(middle,config={**middle["config"],**changed}),protocols[2]])

    def test_ablation_uses_selected_sample_and_index(self):
        pool = {"a":torch.tensor([1,2,3]),"b":torch.tensor([11,12,13])}
        self.assertEqual(compose(pool,["b","a","b"]).tolist(),[11,2,13])
        with self.assertRaises(ValueError):
            compose(pool,["a","b"])
        with self.assertRaises(ValueError):
            compose(pool,["a","b","c"])

    def test_matched_continuation_only_shrinks(self):
        z = torch.full((2,1,4,4),.5)
        a = z+torch.tensor([.03,.02])[:,None,None,None]
        b = z-torch.tensor([.01,.03])[:,None,None,None]
        first,second,results = match_edits(z,a,b)
        torch.testing.assert_close((first-z).abs(),(second-z).abs())
        torch.testing.assert_close(results["cosine"],-torch.ones(2))
        self.assertTrue((first<=a).all() and (second>=b).all())
        with self.assertRaises(ValueError):
            match_edits(z,a,z)

    def test_actual_pair_counts_and_geometry(self):
        self.assertEqual(len(edit_groups()["cross_paired"]),10)
        delta = torch.tensor([[[1.,1.],[1.,-1.],[-1.,-1.]]])
        v = measured(delta)
        torch.testing.assert_close(v["rms_distance"][0,0],torch.tensor([0.,2**.5,2.]))
        torch.testing.assert_close(v["cosine"][0,0],torch.tensor([1.,0.,-1.]))
        with self.assertRaises(ValueError):
            measured(delta*0)

    def test_analysis_reuses_training_azimuth_definition(self):
        angles = [0.,7.49,7.5,100.,180.,270.,352.5,359.9]
        self.assertEqual([sector(a) for a in angles],p.sectors(torch.tensor(angles),24).tolist())

    def test_reproduction_plan(self):
        self.assertEqual(reproduce.MAIN,list(adaptive.PRIMARY))
        self.assertEqual(reproduce.STRESS,list(replay_candidates.FIRST))
        tasks = list(reproduce.commands(reproduce.STAGES,"cuda:1"))
        self.assertGreater(len(tasks),50)
        for _,cmd in tasks:
            self.assertTrue((ROOT/cmd[2]).exists())
            if "--device" in cmd:
                self.assertEqual(cmd[cmd.index("--device")+1],"cuda:1")
        for a,b in zip(reproduce.plan("cuda:1")["adaptive"][::2],reproduce.plan("cuda:1")["adaptive"][1::2]):
            self.assertEqual(a[3:],b[1:])

    def test_next_cohort_reproduces_the_first_before_selection(self):
        groups = [[f"{k}_{i}" for i in range(33)] for k in range(10)]
        rng = np.random.default_rng(7)
        excluded = {g[0] for g in groups}
        ordered = [rng.permutation(g[1:]) for g in groups]
        initial = [str(g[i]) for i in range(10) for g in ordered]
        result = draw(groups,initial,excluded,7)
        self.assertEqual(len(result),100)
        self.assertFalse(set(result).intersection(initial+list(excluded)))
        with self.assertRaises(ValueError):
            draw(groups,initial[::-1],excluded,7)

    def test_replay_choice_keeps_real_error_even_on_ties(self):
        y = torch.tensor([0,1,1])
        data = torch.tensor([[[2.,1.],[2.,2.],[2.,2.]],[[2.,1.5],[1.,3.],[3.,1.]]])
        selected,gaps = choose(data,y)
        self.assertEqual(selected.tolist(),[1,0,1])
        self.assertEqual(gaps[1].tolist(),[-.5,-2.,2.])
        data[0,0,0] = float("nan")
        with self.assertRaises(ValueError):
            choose(data,y)

    def test_same_template_score_after_replacing_the_surround(self):
        x = torch.rand(3,1,128,128)
        a = (x+8/255).clamp(0,1)
        b = (x-8/255).clamp(0,1)
        z = replay_candidates.replace_surround(a,b)
        torch.testing.assert_close(z[:,:,40:88,40:88],a[:,:,40:88,40:88])
        torch.testing.assert_close(z[:,:,:40],b[:,:,:40])
        self.assertTrue((z-x).abs().max()<=8/255+1e-6)
        self.assertEqual(int((z!=b).sum()),3*48**2)

    def test_separate_replay_draws_and_bounds(self):
        class RandomReader(torch.nn.Module):
            def forward(self,x):
                return x+torch.randn_like(x)*.01
        y = torch.zeros(2,dtype=torch.long)
        x = torch.zeros(2,10)
        x[:,0] = 2
        alt = x.clone()
        alt[0,1] = 5
        pool = {"clean":x,"envelope":alt}
        result = evaluate(RandomReader(),pool,y,0,[712,857,967],"cpu")
        self.assertFalse(torch.equal(*result["final"]))
        bounds = torch.tensor([[False,True],[True,False]])
        rows,_ = records(result,y,bounds,"fusion_angle",list(pool),y,["a","b"])
        self.assertEqual([r["fresh_10"] for r in rows],[1,0])
        self.assertEqual(rows[0]["selected"],"envelope")
        with self.assertRaises(ValueError):
            records(result,y,bounds.flip(0),"fusion_angle",list(pool),y,["a","b"])

    def test_seeds_do_not_multiply_the_denominator(self):
        a = [[1,1,0,0],[1,0,1,0]]
        b = [[0,0,0,0],[0,0,0,1]]
        v = summarize_seeds(a,b)
        self.assertEqual((v["n"],v["seeds"]),(4,2))
        self.assertAlmostEqual(v["delta_pp"],37.5)
        self.assertEqual(v["saved"],2.)
        self.assertEqual(v["harmed"],.5)
        with self.assertRaises(ValueError):
            summarize_seeds(a,b[:1])

    def test_mcnemar(self):
        self.assertEqual(matched([1,0],[1,0])["exact_p"],1.)
        self.assertAlmostEqual(matched([1]*5,[0]*5)["exact_p"],.0625)
        self.assertEqual(matched([1,1,0,0],[0,1,0,1])["delta_pp"],0.)

    def test_budget_and_sample_alignment(self):
        x,y = torch.zeros(2,1,4,4),torch.tensor([0,1])
        ids = ["a","b"]
        rec = dict(adv=x.clone(),ids=ids,y=y,linf=torch.zeros(2),grad=torch.ones(2),
                   pred={r:y for r in ("clean","pgd","aa","adaptive")})
        verify_batch(rec,x,y,ids,8/255)
        for bad in (dict(ids=ids[::-1]),dict(grad=torch.zeros(2)),dict(adv=x+.1),
                    dict(adv=x+.1,linf=torch.tensor([.1,.1])),dict(adv=x-1.),dict(pred={"clean":y})):
            with self.assertRaises(ValueError):
                verify_batch({**rec,**bad},x,y,ids,8/255)


class TestContinuation(unittest.TestCase):
    def test_one_pass_no_replacement(self):
        cfg = dict(order=48101,batch=20)
        a,b = plan(2334,cfg),plan(2334,cfg)
        self.assertEqual((len(a),len(a[-1])),(117,14))
        torch.testing.assert_close(torch.cat(a),torch.cat(b))
        self.assertEqual(torch.cat(a).sort().values.tolist(),list(range(2334)))

    def test_remove_only_ce(self):
        idx = torch.arange(4)
        targets = torch.eye(4)
        q = torch.rand(4,4,requires_grad=True)
        pairs = dict(valid=torch.ones(4,dtype=torch.bool),near=idx.roll(1)[None],
                     same=idx.roll(2)[None],aligned=idx.roll(-1)[None])
        logits = torch.rand(4,4)
        for mode in ("near","same","self"):
            no_ce = criterion(mode,q,targets,idx,pairs,0,.2)
            primary,terms = objectives.supervised_loss(mode,logits,q,idx,idx,targets,pairs,0)
            torch.testing.assert_close(no_ce,primary-terms[0])

    def test_outer_draw_and_input_gradient(self):
        base = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(16,2)).eval().requires_grad_(False)
        adapter = torch.nn.Conv2d(1,1,1)
        torch.nn.init.ones_(adapter.weight)
        torch.nn.init.zeros_(adapter.bias)
        x,y = torch.full((2,1,4,4),.5),torch.tensor([1,0])
        cfg = dict(search=1823,outer=2401,inner=dict(norm="linf",epsilon=8/255,
                   step_size=4/255,steps=2,restarts=1,eot=2,random_start=True,loss="ce"))
        views = []
        for target in ("chain","bare"):
            z,d = attack_and_observe(DummyPurifier(),base,adapter,"image",target,x,y,cfg,0)
            self.assertEqual(len(z),4)
            self.assertTrue((d>0).all() and (d<=8/255+2e-6).all())
            self.assertFalse(z.requires_grad)
            self.assertTrue(all(a.requires_grad for a in adapter.parameters()))
            self.assertTrue(all(a.grad is None for a in adapter.parameters()))
            views.append(z[:2])
        torch.testing.assert_close(*views)
        torch.nn.functional.cross_entropy(base(adapter(z)),y.repeat(2)).backward()
        self.assertGreater(float(adapter.weight.grad.norm()),0.)
        self.assertTrue(all(a.grad is None for a in base.parameters()))
