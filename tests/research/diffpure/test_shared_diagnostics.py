import importlib
from pathlib import Path
import sys
import unittest

import numpy as np


class TestPairedDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = list(sys.path)
        cls.previous = set(sys.modules)
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"scripts/research/diffpure/shared_restore"))
        cls.transfer = importlib.import_module("diagnose_transfer")
        cls.identity = importlib.import_module("descriptor_identity")
        cls.spatial = importlib.import_module("spatial_readout")
        cls.grid = importlib.import_module("spatial_table")
        cls.energy = importlib.import_module("matched_energy")
        cls.periodic = importlib.import_module("periodic_energy")
        cls.cohort = importlib.import_module("cohort_repair")
        cls.amplitude_table = importlib.import_module("amplitude_table")
        cls.amplitude_shared = importlib.import_module("amplitude_shared")
        cls.geometry = importlib.import_module("edit_geometry")
        cls.audit = importlib.import_module("audit_results")
        cls.extension = importlib.import_module("audit_paired_position")
        cls.position = importlib.import_module("position_joint")
        cls.placements = importlib.import_module("paired_position_table")
        cls.stability = importlib.import_module("position_stability")

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.saved
        for key in set(sys.modules)-cls.previous:
            file = getattr(sys.modules.get(key), "__file__", None)
            if file and "scripts/research/diffpure" in Path(file).as_posix():
                sys.modules.pop(key, None)

    def test_independent_audit_requires_the_same_reader_and_all_five_strict_improvements(self):
        names = ("mob", "vit", "swin", "vgg")
        def sample(predictions, cosines, error):
            result = dict(zip(names, predictions))
            result.update({k+"_cos": v for k, v in zip(names, cosines)})
            return dict(**result, ssim=1-error, **{k: error for k in self.audit.ERROR})
        clean = sample([0, 0, 0, 1], [1]*4, 0)
        raw = sample([1, 1, 0, 1], [0]*4, 1)
        z = sample([0, 0, 0, 0], [1, 0, 1, 1], .1)
        def events():
            return self.audit.evidence(0, clean, raw, z, names)
        five, damaged, right, closer = events()
        self.assertTrue(five)
        self.assertEqual(len(right & closer), 3)
        self.assertEqual(damaged, {"mob", "vit"})
        self.assertEqual(damaged & right & closer, {"mob"})
        for key in self.audit.METRICS:
            saved, z[key] = z[key], raw[key]
            self.assertFalse(events()[0])
            z[key] = saved
        raw["rmse"] = 0.
        self.assertEqual(events()[1], set())

    def test_audit_extension_excludes_reused_controls_and_binds_prior_hashes(self):
        ext = self.extension
        def group(name, cached=False):
            return dict(group=name, outputs=11*2425, decisions=55*2425, routes=11, methods=1,
                        cache_blocks=2673 if cached else 0, cache_bytes=12345 if cached else 0, scores="a")
        def report(groups, tags):
            return dict(panels=[dict(tag=k) for k in tags], groups=groups, readers=["res"], analysis="same", n=2425,
                        totals={key: sum(r[key] for r in groups) for key in ext.TOTALS})
        prior = report([group("control", True)], ["primary"])
        current = report([group(k) for k in ("control", *sorted(ext.NEW))], ["primary", ext.TAG])
        extra = ext.add_payloads(current, prior, False)
        self.assertEqual(extra["added"]["outputs"], 106700)
        self.assertEqual(extra["totals"]["outputs"], 5*11*2425)
        self.assertEqual(extra["totals"]["cache_blocks"], 2673)
        current["groups"][0]["scores"] = "b"
        with self.assertRaises(ValueError):
            ext.add_payloads(current, prior, False)
        current["groups"][0]["scores"] = "a"
        current["groups"].pop()
        with self.assertRaises(ValueError):
            ext.add_payloads(current, prior, False)

    def test_shift_joint_is_an_intersection_over_the_same_examples(self):
        def view(preds, changes, errors):
            d = np.asarray(errors, dtype=float)
            return dict(mob=np.array(preds), other=np.array(preds), semantic=np.zeros(4), ssim=1-d,
                        rms=np.array(changes), displacement=np.ones(4),
                        **{k: d for k in self.audit.ERROR})
        origin = view([0, 0, 0, 0], [0]*4, [0]*4)
        second = view([1, 0, 0, 0], [1]*4, [0, 0, 1, 0])
        last = view([0, 1, 0, 0], [1]*4, [0]*4)
        raw = view([1]*4, [0]*4, [1]*4)
        outputs = {(0, 0): origin, (1, 2): second, (-1, 1): last}
        def compute():
            return self.position.events(np.zeros(4), "mob", origin, raw, outputs, list(outputs))
        v = compute()
        self.assertEqual(v["all_correct"].tolist(), [False, False, True, True])
        self.assertEqual(v["all_joint"].tolist(), [False, False, False, True])
        self.assertEqual(v["all_semantic"].sum(), 4)
        np.testing.assert_array_equal(v["relative_change"], .5)
        last["rms"][0] = 3
        with self.assertRaises(ValueError):
            compute()

    def test_amplitude_repair_cohort_and_shared_changes_add_up(self):
        def sample(repaired, worse, five):
            return dict(repaired=np.array(repaired, dtype=bool), worse=np.array(worse, dtype=bool),
                        repaired_five=np.array(five, dtype=bool), damaged=np.ones(5, dtype=bool))
        a = sample([1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [0, 1, 1, 0, 0])
        b = sample([1, 1, 0, 1, 1], [1, 1, 0, 1, 0], [0]*5)
        result = self.amplitude_shared.compare(a, b)
        self.assertEqual((result["common"], result["new"], result["lost"]), (2, 1, 2))
        self.assertEqual(result["worse_net"], -2)
        self.assertEqual(result["worse_b_lost"], 1)
        self.assertEqual(result["repaired_five_a_common"], 1)
        a["worse"][2] = True
        with self.assertRaises(ValueError):
            self.amplitude_shared.compare(a, b)

    def test_paired_placement_gate_requires_both_improvements_and_sufficient_clean(self):
        table = self.placements
        run = table.run
        self.assertEqual(len(run.pairs()), 13)
        self.assertEqual(len(set(tuple(x) for x in run.pairs())), 13)
        self.assertTrue({"paired_position_eval", "paired_position", "train_paired_position",
                         "translation_eval", "benchmark"}.issubset(run.code()))
        def examples(method, clean, correct, new, old):
            return [dict(method=method, route="clean", correct=clean),
                    dict(method=method, route="pgd", correct=correct, all_joint=new),
                    dict(method=method, route="old", all_joint=old)]
        r = examples(run.CONTROL, 411, 215, 54, 100)
        configs = [(408, 224, 55, 120), (411, 215, 58, 112), (411, 216, 75, 54), (409, 216, 55, 61)]
        for mode, args in zip(run.MODES, configs):
            r.extend(examples(run.name(mode), *args))
        self.assertEqual([v["eligible"] for v in table.rule(r)], [False, False, False, True])

    def test_paired_development_uses_all_positions_and_a_single_old_or_current_reader(self):
        table = self.placements
        def block(pred, err, delta):
            v = np.array(err, dtype=float)
            return dict(rmse=v, ssim=-v, stable_rmse=v, dark_rmse=v, contrast_rmse=v,
                        res=np.ones(3), other=np.array(pred), semantic=np.zeros(3), rms=np.full(3, delta))
        raw = block([1, 1, 0], [1]*3, 0)
        clean = block([1, 0, 0], [0]*3, 0)
        z = {p: block([0, 0, 0], [0]*3, int(any(p))) for p in table.run.OFFSETS}
        z[3, -5]["ssim"][1] = -1.
        old = table.exposure(np.zeros(3), clean, raw, z, "other", "val")
        cur = table.exposure(np.zeros(3), clean, raw, z, "res", "val")
        self.assertEqual(old["all_joint"].tolist(), [True, False, False])
        self.assertEqual(old["all_correct"].sum(), 3)
        self.assertEqual(cur["all_correct"].sum(), 0)
        self.assertEqual(old["average_delta"].sum(), 3)

    def test_error_decomposition_is_symmetric_and_equal_length_is_along_original_segments(self):
        raw = dict(rmse=np.array([5., 5., 5.]))
        # Target [3,4]. A edits horizontally by 2, B by 1 horizontally or 2 vertically.
        a = dict(displacement=np.array([2., 2., 2.]), rmse=np.sqrt([17., 17., 17.]))
        b = dict(displacement=np.array([1., 2., 1.]), rmse=np.sqrt([20., 13., 18.]))
        diff = self.geometry.compare(raw, a, b)
        reverse = self.geometry.compare(raw, b, a)
        for k in ("net", "direction", "length_effect", "shorter_gain"):
            np.testing.assert_allclose(diff[k], -reverse[k], atol=1e-12)
        np.testing.assert_allclose(diff["direction"], [0., -4., -3.], atol=1e-12)
        np.testing.assert_allclose(diff["length_effect"], [3., 0., 4.], atol=1e-12)
        np.testing.assert_allclose(diff["shorter_gain"], [0., -4., -2.], atol=1e-12)
        z = dict(displacement=np.zeros(3), rmse=raw["rmse"])
        with self.assertRaises(ValueError):
            self.geometry.compare(raw, a, z)

    def test_fixed_wrong_mixed_and_changing_wrong_are_separate_and_midpoint_is_exact(self):
        origin = np.array([3., 1., -4., 7.])
        offsets = [origin, -origin, origin/2, 2*origin]
        outputs = [[0, 1, 0, 1], [0, 1, 1, 2], [0, 1, 0, 3], [0, 1, 1, 2]]
        views = [dict(res=np.array(pred), rmse=abs(z), rms=abs(z-origin)) for pred, z in zip(outputs, offsets)]
        y = np.zeros(4)
        scores = self.stability.characterize(y, views, "res")
        for idx, key in enumerate(("right", "wrong", "mixed", "none")):
            np.testing.assert_array_equal(scores[key], np.arange(4) == idx)
        target = np.mean([((z+origin)/2)**2 for z in offsets[1:]], axis=0)
        np.testing.assert_allclose(scores["midpoint"], target)
        np.testing.assert_allclose(scores["pair_mse"], scores["spread"]+scores["midpoint"])
        views[-1]["rms"][0] = 15
        with self.assertRaises(ValueError):
            self.stability.characterize(y, views, "res")

    def test_all_semantic_and_four_correct_must_coincide_on_damaged_inputs(self):
        def mask(*indexes):
            return np.isin(np.arange(6), indexes)
        states = dict(right=mask(0, 1, 2), wrong=mask(3), mixed=mask(4), none=mask(5))
        events = dict(all_semantic=mask(0, 1, 3, 4, 5), damaged=mask(0, 2, 3, 4, 5),
                      all_five=mask(0, 1, 2, 3), all_joint=mask(0, 2))
        h = self.stability.handoff(events, states, "test")
        self.assertEqual((h["semantic"], h["eligible"], h["common"]), (5, 5, 4))
        self.assertEqual((h["right"], h["wrong"], h["mixed"], h["none"]), (1, 1, 1, 1))
        self.assertEqual((h["all_five"], h["joint"], h["joint_without_all_semantic"]), (2, 1, 1))
        events["all_joint"] = mask(0, 1, 2)
        with self.assertRaises(ValueError):
            self.stability.handoff(events, states, "test")

    def test_single_metric_blocker_is_not_equivalent_to_any_failure_and_zero_is_not_better(self):
        raw = {k: np.ones(3) for k in self.audit.METRICS}
        corrected = {k: np.zeros(3) for k in raw}
        corrected["ssim"][:] = 2.
        last = {k: v.copy() for k, v in corrected.items()}
        last["ssim"][1:] = 1.
        last["rmse"][2] = 2.
        mask = np.ones(3, dtype=bool)
        events = dict(all_semantic=mask, damaged=mask, all_five=np.array([True, False, False]))
        rows = self.stability.conditional_quality(raw, [corrected]*3+[last], events,
                                                   dict(right=mask, wrong=~mask), "test")
        ssim = next(r for r in rows if r["metric"] == "ssim" and r["group"] == "right")
        self.assertEqual((ssim["four"], ssim["only_missing"], ssim["four_worse"]), (1, 1, 0))
        self.assertTrue(all(r["mean_gain"] == "" for r in rows if r["group"] == "wrong"))

    def test_matched_input_cross_requires_both_readers_to_be_wrong_on_both_sources(self):
        def sample(a, b, d):
            return dict(res=np.array(a), mob=np.array(b), other=np.array(b), rms=np.zeros(4),
                        semantic=np.zeros(4), displacement=np.ones(4),
                        ssim=np.full(4, 1.-d), **{k: np.full(4, d) for k in self.audit.ERROR})
        yes, no = [0]*4, [1]*4
        orig = {("clean", "raw"): sample(yes, yes, 0), ("res8_pgd", "raw"): sample(no, no, 1),
                ("mob8_pgd", "raw"): sample([1, 1, 1, 0], no, 1)}
        views = {}
        for dy, dx in self.placements.run.OFFSETS:
            views["res8_pgd", dy, dx] = sample(yes, yes, 0)
            views["mob8_pgd", dy, dx] = sample(yes, [0, 1, 1, 0], 0)
        views["mob8_pgd", 3, -5]["semantic"][2] = 1.
        for block in orig.values():
            for reader in ("mob", "res"):
                block[reader+"_gap"] = np.where(block[reader] == 0, 3., -2.)
                block[reader+"_cos"] = np.zeros(4)
        scores = {}
        for rt in ("res8_pgd", "mob8_pgd"):
            z = views[rt, 0, 0].copy()
            for reader in ("res", "mob"):
                z[reader+"_gap"] = np.where(z[reader] == 0, 2., -1.)
                z[reader+"_cos"] = np.ones(4)
            scores[rt, "demo"] = z
        records, deltas, margins = self.stability.cross_sources(np.zeros(4), orig, views, "demo", scores)
        self.assertEqual(len(margins), 8)
        self.assertEqual([m["positive"] for m in margins], [3, 3, 3, 1, 2, 2, 2, 1])
        self.assertEqual(margins[-1]["needed"], .4)
        self.assertEqual([r["n"] for r in records], [3, 3, 2, 2])
        self.assertEqual([r["both_five"] for r in records], [3, 1, 2, 1])
        d = next(r for r in deltas if r["cohort"] == "damaged_semantic" and r["metric"] == "both")
        self.assertEqual((d["res_only"], d["mob_only"], d["common"], d["delta"]), (1, 0, 1, 50.))

    def test_factorial_contrasts_exclude_shared_extra_training(self):
        settings = self.stability.factors()
        uniform = dict(paired_uniform=6, paired_anchor=8, paired_symmetric=5, paired_combined=10)
        values = {k: sum(w*uniform[x] for x, w in terms.items()) for k, terms in settings.items()}
        self.assertEqual(values, dict(consistency=.5, retain_origin=3.5, interaction=3.))
        for terms in settings.values():
            self.assertEqual(sum(terms.values()), 0)

    def test_registered_amplitude_controls_and_development_offsets(self):
        study = self.amplitude_table.run
        pairs = study.pairs()
        names = {study.name(k) for k in study.MODES}
        self.assertEqual(len(names), 4)
        self.assertEqual(len({tuple(z) for z in pairs}), 5)
        self.assertTrue(all(u != v and u in names and v in names for u, v in pairs))
        self.assertEqual(set(study.ROUTES), {"clean", "pgd", "old", "pgd_half", "old_half"})
        self.assertEqual(study.OFFSETS, ((0, 0), (3, -5), (16, -16), (-29, 21)))
        self.assertTrue({"amplitude_eval", "train_amplitude", "amplitude", "translation_eval",
                         "benchmark", "stream_score", "secondary"}.issubset(study.code()))

    def test_strength_counts_exclude_originally_incorrect_and_unchanged(self):
        table = self.amplitude_table
        labels = np.zeros(5)
        def block(pred, err):
            v = np.array(err, dtype=float)
            return dict(rmse=v, ssim=-v, stable_rmse=v, dark_rmse=v, contrast_rmse=v,
                        res=np.array(pred), res_cos=-v, res_rank=v+1)
        clean = block([0, 0, 1, 0, 0], [0]*5)
        raw = block([1]*5, [1, 1, 1, 0, 2])
        z = block([0, 0, 0, 0, 1], [0, 2, 0, 0, 0])
        events = table.true_recovery(labels, clean, raw, z, "res")
        self.assertEqual(events["damaged"].sum(), 3)
        self.assertEqual(events["repaired"].sum(), 2)
        self.assertEqual(events["worse"].sum(), 1)
        self.assertEqual(events["repaired_five_closer"].sum(), 1)
        self.assertEqual(table.condition(labels, raw, z, "res")["joint"].sum(), 2)

    def test_vehicle_cohorts_match_serial_numbers_and_expected_counts(self):
        ids = [("BMP2-9566/1", 1), ("T72-A04/1", 7), ("T72-A04/2", 7)]
        groups = self.cohort.populations(ids, {"BMP2_9566": 1, "T72_a04": 2})
        self.assertEqual(groups["T72-A04"].tolist(), [False, True, True])
        self.assertEqual(groups["all"].sum(), 3)
        with self.assertRaises(ValueError):
            self.cohort.populations(ids, {"BMP2_9566": 2, "T72_a04": 1})

    def test_secondary_two_conditions_are_not_the_five_main_conditions(self):
        def sample(pred, rmse):
            v = np.array(rmse, dtype=float)
            pack = dict(rmse=v, ssim=-v, bright_iou=-v, edge_cos=-v)
            for k in ("res", *self.cohort.READERS):
                pack[k] = np.full(len(v), pred)
                pack[k+"_cos"] = -v
            return pack
        clean = sample(0, [0, 0, 0, 0])
        raw = sample(1, [1, 1, 1, 0])
        z = sample(0, [0, 0, 2, 0])
        z["edge_cos"][1] = -1.
        events = self.cohort.events(np.zeros(4), clean, raw, z)
        self.assertEqual(events["r_fixed_worse"].tolist(), [False, False, True, False])
        self.assertEqual(events["two_damaged"].sum(), 3)
        self.assertEqual(events["joint_two"].sum(), 2)
        self.assertEqual(events["joint_four"].sum(), 1)
        for k in self.cohort.READERS[:3]:
            clean[k][0] = 2
        events = self.cohort.events(np.zeros(4), clean, raw, z)
        self.assertEqual(events["joint_four"].sum(), 0)

    def test_grid_projection_is_orthogonal_idempotent_and_translation_equivariant(self):
        p = self.periodic
        x = p.center(np.random.default_rng(128).normal(size=(3, 64, 32)))
        q = p.expand(p.project(x, 16), x.shape)
        np.testing.assert_allclose(q, p.expand(p.project(q, 16), x.shape), atol=1e-14)
        np.testing.assert_allclose((q*(x-q)).mean((1, 2)), 0., atol=1e-14)
        np.testing.assert_allclose(p.norm(x), p.norm(x-q)+p.norm(q), atol=1e-14)
        shifted = np.roll(x, (3, -5), (1, 2))
        np.testing.assert_allclose(p.expand(p.project(shifted, 16), x.shape),
                                   np.roll(q, (3, -5), (1, 2)), atol=1e-14)
        with self.assertRaises(ValueError):
            p.project(x, 12)

    def test_grid_fraction_discards_dc_and_does_not_double_count_nested_periods(self):
        p = self.periodic
        stripe = np.zeros((2, 32, 32), dtype=np.float64)
        stripe[:, ::16, :] = 1.
        stripe[:, 8::16, :] = -1.
        a = p.metrics(stripe+100., stripe*.5-5.)
        b = p.metrics(stripe, stripe*.5)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(p.describe(a, 3)["true_fraction"], 0.)
        full = p.describe(a, 4)
        self.assertEqual(full["true_fraction"], 1.)
        self.assertEqual(full["cosine"], 1.)
        self.assertEqual(full["relative_reduction"], .75)
        self.assertEqual(full, p.describe(a, 5))
        with self.assertRaises(ValueError):
            p.describe(p.metrics(stripe, stripe*0), 0)

    def test_equal_rms_preserves_shorter_direction_and_zero(self):
        import torch
        x = torch.full((4, 1, 4, 4), .5)
        step = torch.tensor([.01, .02, 0., 0.])[:, None, None, None]
        move = torch.tensor([.025, .02, .005, 0.])[:, None, None, None]
        a, b = self.energy.equal(x, x+step, x-move)
        torch.testing.assert_close(a, x+step)
        torch.testing.assert_close(b, x-step)
        torch.testing.assert_close(self.energy.rms(a-x), self.energy.rms(b-x))
        torch.testing.assert_close(b[2:], x[2:], atol=0, rtol=0)
        with self.assertRaises(ValueError):
            self.energy.equal(x, x[:2], x)

    def test_truth_endpoints_and_paired_variants(self):
        import torch
        x = torch.rand(3, 1, 8, 8)
        c = torch.rand_like(x)
        images = self.energy.images(x, c, {k: torch.rand_like(x) for k in self.energy.inputs()})
        self.assertEqual(len(images), 17)
        torch.testing.assert_close(images["truth_0"], x, atol=0, rtol=0)
        torch.testing.assert_close(images["truth_10"], c, atol=0, rtol=0)
        torch.testing.assert_close(images["truth_5"], (x+c)*.5)
        for tag, a, b in self.energy.PAIRS:
            torch.testing.assert_close(self.energy.rms(images[tag+"_left"]-x),
                                       self.energy.rms(images[tag+"_right"]-x))

    def test_bounded_png_uses_nearest_admissible_grid_value(self):
        import torch
        from advpur.research.diffpure.shared_restore.gray_export import bounded_uint8
        x = torch.tensor([17.6, 20.25, 0., 255., 17., 247.])/255
        z = (x+torch.tensor([8., -8., -2., 2., -8., 8.])/255).clamp(0, 1)
        out = bounded_uint8(x, z)
        self.assertEqual(out.tolist(), [25, 13, 0, 255, 9, 255])
        levels = torch.arange(256).float()/255
        for sign in (-1, 1):
            z = (levels+sign*8/255).clamp(0, 1)
            torch.testing.assert_close(bounded_uint8(levels, z), (z*255).round().byte())
        with self.assertRaises(ValueError):
            bounded_uint8(levels, x)
        with self.assertRaises(ValueError):
            bounded_uint8(levels, levels*torch.nan)

    def test_fixed_development_and_test_decoder_panels(self):
        run = self.grid.run
        for dev, count in ((True, 15), (False, 8)):
            panels = [run.methods(mode, dev) for mode in run.spatial.MODES]
            keys = [k for entry in panels for k in entry]
            self.assertEqual(len(keys), count)
            self.assertEqual(len(keys), len(set(keys)))
            available = set(keys) | {"integrated"}
            pairs = run.compare(dev=dev)
            self.assertTrue(all(k != r and k in available and r in available for k, r in pairs))
            self.assertEqual(len(pairs), len(set(tuple(p) for p in pairs)))
        self.assertNotIn("grid_delta_mean", run.methods("delta"))
        self.assertIn("grid_delta_roll", run.methods("delta"))

    def test_development_joint_requires_wrong_input_and_all_five(self):
        labels = np.zeros(3)
        base = dict(res=np.array([0, 2, 1]), rmse=np.ones(3), ssim=np.zeros(3),
                    dark_rmse=np.ones(3), stable_rmse=np.ones(3), contrast_rmse=np.ones(3))
        restored = dict(res=np.zeros(3), rmse=np.zeros(3), ssim=np.ones(3), dark_rmse=np.zeros(3),
                        stable_rmse=np.zeros(3), contrast_rmse=np.array([0., 0., 1.]))
        out = self.grid.measure(labels, base, restored, "res")
        self.assertEqual(out["correct"].tolist(), [True, True, True])
        self.assertEqual(out["gained"].tolist(), [False, True, True])
        self.assertEqual(out["five"].tolist(), [True, True, False])
        self.assertEqual(out["joint"].tolist(), [False, True, False])

    def test_exact_self_match_versus_other_neighbors_and_chance(self):
        y = np.array([0, 0, 1, 1, 1])
        vec = np.eye(len(y))
        result = self.identity.identify(vec, vec, vec, y)
        self.assertTrue(np.all(result["rank"] == 1))
        self.assertTrue(np.all(result["peer"] != np.arange(5)))
        self.assertTrue(np.all(result["peer_layout"] == 0))
        self.assertEqual(self.identity.summarize(result)["random_expected"], 2.)
        tied = vec.copy()
        tied[1] = tied[0]
        self.assertEqual(self.identity.identify(tied, tied, vec, y)["rank"].tolist(), [2, 2, 1, 1, 1])
        with self.assertRaises(ValueError):
            self.identity.identify(vec, vec, vec, np.arange(5))

    def test_paired_fails_both_requires_clean_success_and_changed_pixels(self):
        labels = np.zeros(5)
        def block(gap, err):
            v = np.array(gap)
            f = np.full(len(v), float(err))
            return dict(mob=(v < 0).astype(float), mob_cos=-f, mob_gap=v, rmse=f, ssim=-f, dark_rmse=f,
                        contrast_rmse=f, stable_rmse=f)
        clean = block([3, 3, 3, -1, 4], 0)
        a = block([-1, 1, -3, -1, -2], 2)
        b = block([-9, -1, 1, -1, -2], 2)
        b["rmse"][-1] = 0
        z1 = block([1]*5, 1)
        z2 = block([-3, 1, 1, 1, 1], 1)
        rows, keep, _, _ = self.transfer.matched(clean, (a, z1), (b, z2), labels, "mob")
        self.assertEqual(keep.tolist(), [True, False, False, False, False])
        self.assertEqual(rows[0]["repair"], 1)
        self.assertEqual(rows[0]["strict"], 1)
        self.assertEqual(rows[1]["repair"], 0)
        self.assertEqual(rows[1]["closer"], 1)
        self.assertAlmostEqual(rows[0]["needed"], .25)
        self.assertAlmostEqual(rows[1]["needed"], .75)
        self.assertAlmostEqual(rows[1]["restored"], .5)

    def test_linear_probe_is_shared_across_space_and_pairs_are_class_restricted(self):
        import torch
        rng = torch.Generator().manual_seed(17)
        x = torch.randn(4, 5, 8, 8, generator=rng)
        y = torch.cat((2*x[:, :2]+.3, x[:, 2:3]*0+.1), 1)
        w, b = self.spatial.train(x, y, .000001)
        out = torch.nn.functional.conv2d(x, w, b)
        torch.testing.assert_close(out, y, rtol=2e-5, atol=2e-5)
        shifted = torch.nn.functional.conv2d(x.roll(2, 2), w, b)
        torch.testing.assert_close(shifted, out.roll(2, 2))
        labels = torch.tensor([0, 0, 1, 1])
        q = torch.eye(4)
        q[2] = q[0]
        self.assertEqual(self.spatial.identify(q, q, labels)[1].tolist(), [1, 1, 1, 1])
        q[1] = q[0]
        self.assertEqual(self.spatial.identify(q, q, labels)[1].tolist(), [2, 2, 1, 1])
        with self.assertRaises(ValueError):
            self.spatial.train(x, y[:3])
