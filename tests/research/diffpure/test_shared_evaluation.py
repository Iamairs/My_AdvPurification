import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn


class TestSharedEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = list(sys.path)
        cls.previous = set(sys.modules)
        scripts = Path(__file__).resolve().parents[3]/"scripts/research/diffpure/shared_restore"
        sys.path.insert(0, str(scripts))
        cls.cross = importlib.import_module("cross_reader")
        cls.frozen = importlib.import_module("frozen")
        cls.rep = importlib.import_module("representation")
        cls.choose = importlib.import_module("choose")
        cls.plan = importlib.import_module("freeze")
        cls.fmt = importlib.import_module("format_check")
        cls.fd = importlib.import_module("assess_fidelity")
        cls.denom = importlib.import_module("denominators")
        cls.fidelity = importlib.import_module("train_fidelity").fidelity
        cls.fast = importlib.import_module("fast_measure")
        cls.bench = importlib.import_module("benchmark")
        cls.signals = importlib.import_module("train_signal")
        cls.replay = importlib.import_module("replay")
        cls.generation = importlib.import_module("generate_joint")
        cls.explain = importlib.import_module("explain")
        cls.explain_table = importlib.import_module("explain_table")

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.saved
        for key in set(sys.modules)-cls.previous:
            module = sys.modules.get(key)
            file = getattr(module, "__file__", None)
            if file and "scripts/research/diffpure" in Path(file).as_posix():
                sys.modules.pop(key, None)

    def test_exact_instance_beats_same_class_and_ties_count_as_failure(self):
        net = nn.Sequential(nn.Flatten(), nn.Linear(3, 10))
        x = torch.eye(3)[:, None, None, :]
        labels = torch.tensor([2, 2, 2])
        logits, vec = self.rep.readout(net, x)
        torch.testing.assert_close(logits, net(x))
        score = self.rep.metrics({"res": net}, {"res": vec}, x, labels, torch.arange(3))
        self.assertEqual(score["res_rank"].tolist(), [1, 1, 1])
        vec[2] = vec[1]
        score = self.rep.metrics({"res": net}, {"res": vec}, x, labels, torch.arange(3))
        self.assertEqual(score["res_rank"].tolist(), [1, 2, 3])
        self.assertEqual(len(net[1]._forward_pre_hooks), 0)

    def test_frozen_prior_includes_unit_gain_floating_point_operations(self):
        from unittest.mock import patch
        generation = importlib.import_module("generate")
        model = generation.ExportPaths.__new__(generation.ExportPaths)
        a = torch.tensor([.02], dtype=torch.float32)
        b = torch.tensor([.003], dtype=torch.float32)
        c = a + (b-a)
        self.assertFalse(torch.equal(b, c))
        with patch.object(generation.base.Paths, "primary", return_value={"boost": a, "balanced": b}):
            output = model.primary(a, {}, estimates=(b, a, b))
            torch.testing.assert_close(output["balanced"], c, rtol=0, atol=0)
        with patch.object(generation.base.Paths, "controls", return_value={"low8": c}) as call:
            output = model.controls(a, {}, b, estimates=(b, a, b))
            torch.testing.assert_close(call.call_args.kwargs["estimates"][0], c, rtol=0, atol=0)
            torch.testing.assert_close(output["low8"], b, rtol=0, atol=0)

    def test_replay_does_not_replace_the_differentiable_path(self):
        runner = self.replay.ExactReplay(lambda x: dict(v=x+1))
        value = torch.rand(3, 5)
        with self.assertRaises(ValueError):
            runner(value)
        with torch.no_grad():
            torch.testing.assert_close(runner(value)["v"], value+1)
        self.assertEqual(runner.calls, 0)

    def test_dct_restoration_projection_and_no_edit_baseline(self):
        bands = importlib.import_module("band_transfer")
        selectors = np.stack([m.numpy() for m in bands.bands.bands("cpu")]).astype(np.float64)
        rng = np.random.default_rng(77)
        target = rng.standard_normal((3, 128, 128))
        gains = np.array([1., -1., 0., .3])
        edits = target[None]*gains[:, None, None, None]
        stats = bands.products(target, edits, selectors)
        for gain, row in zip(gains, stats):
            reported = bands.rows("test", "check", row, 3, 3)[-1]
            self.assertAlmostEqual(reported["removed"], gain, places=10)
            self.assertAlmostEqual(reported["output_mse"], (gain-1.)**2*reported["input_mse"], places=8)
        unchanged = bands.products(np.zeros_like(target), edits, selectors)
        self.assertEqual(bands.rows("clean", "check", unchanged[0], 3, 0)[-1]["removed"], "")
        with self.assertRaises(ValueError):
            bands.products(target, edits, selectors[:-1])

    def test_internal_prediction_and_multi_reader_repairs_use_identical_instances(self):
        handoff = importlib.import_module("handoff")
        labels = np.zeros(5)
        keys = ("a", "b", "c", "d")
        clean = {k: labels for k in keys}
        start = {k: np.ones(5) for k in keys}
        end = {k: np.zeros(5) for k in keys}
        start["a"][-1] = 0
        end["a"][-1] = 1
        for k in keys:
            start[k+"_cos"], end[k+"_cos"] = np.zeros(5), np.ones(5)
            start[k+"_rank"], end[k+"_rank"] = np.full(5, 2), np.ones(5)
        for k in ("b", "c", "d"):
            end[k+"_cos"][1] = 0
        for k in ("rmse", "dark_rmse", "stable_rmse", "contrast_rmse"):
            start[k], end[k] = np.ones(5), np.zeros(5)
        end["dark_rmse"][2] = 1
        start["ssim"], end["ssim"] = np.zeros(5), np.ones(5)
        flags = handoff.events(labels, clean, start, end, keys, np.array([0, 0, 0, 1, 0]))
        self.assertEqual(flags["strict_two"].tolist(), [True, False, False, True, True])
        self.assertEqual(flags["strict_if_direct_wrong"].tolist(), [False, False, False, True, False])
        self.assertEqual(flags["strict_two_no_loss"].tolist(), [True, False, False, True, False])

    def test_rollup_rejects_changed_archive_or_unregistered_predictions(self):
        from unittest.mock import patch
        rollup = importlib.import_module("rollup")
        entry = dict(group="a", parameters="weights", methods={"method": {}})
        expected = dict(ids="ids", models={"a": entry})
        routes, n = list(self.cross.ROUTES), 2425
        image = dict(group="a", routes=routes, batch=10, methods=["method"], n=n, panel="panel", ids="ids",
                     model=dict(entry=entry, network=dict(parameters="weights")))
        stored = dict(protocol=rollup.digest(image), files="image files", n=n*len(routes))
        score = dict(panel="panel", batch=10, inputs=rollup.digest(image), archive=stored["files"],
                     readers=list(self.cross.NAMES))
        measured = dict(protocol=rollup.digest(score), methods=image["methods"], n=n, routes=routes,
                        hashes={r: r for r in routes})
        def verify():
            with patch.object(rollup.freeze, "read", side_effect=[image, stored, score, measured]):
                return rollup.validate_group(dict(panel="panel"), "a", expected)
        self.assertEqual(verify()["outputs"], n*len(routes))
        expected["models"]["a"] = dict(entry, parameters="unregistered")
        with self.assertRaisesRegex(ValueError, "deployed model"):
            verify()
        expected["models"]["a"] = entry
        stored["files"] = "different contents"
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            verify()
        stored["files"] = score["archive"]
        measured["routes"] = routes[:-1]
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            verify()

    def test_archive_series_reuses_read_only_panel_and_checks_final_error(self):
        from unittest.mock import patch
        f = self.frozen
        panel = dict(ids=["A"], y=torch.zeros(1, dtype=torch.long), views=dict(clean=torch.ones(1)))
        with patch.object(f.panels, "pack", return_value=panel) as load:
            with patch.object(f, "finish") as check:
                with f.ArchiveSeries() as queue:
                    self.assertIs(queue.inputs(), panel)
                    for group in ("first", "second"):
                        queue.submit(dict(group=group))
                    with self.assertRaises(ValueError):
                        queue.submit(dict(group="first"))
            self.assertEqual(load.call_count, 1)
            self.assertEqual([x.args[0]["group"] for x in check.call_args_list], ["first", "second"])
            with patch.object(f, "finish", side_effect=ValueError("Invalid group")):
                with self.assertRaisesRegex(ValueError, "Invalid group"):
                    with f.ArchiveSeries() as queue:
                        queue.submit(dict(group="bad"))
            with self.assertRaisesRegex(ValueError, "Panel changed"):
                with f.ArchiveSeries() as queue:
                    queue.inputs()["views"]["clean"].add_(1)

    def test_no_forward_condition_without_trained_feedback(self):
        from types import SimpleNamespace
        model = SimpleNamespace(feedback=False)
        self.assertEqual(self.generation.validate(model, {"restore": dict(source="off")}), {"off"})
        with self.assertRaises(ValueError):
            self.generation.validate(model, {"restore": dict(source="pair")})
        with self.assertRaises(ValueError):
            self.generation.validate(model, {"restore": dict(source="off", label=2)})

    def test_interventions_remove_equal_energy_and_bound_toward(self):
        torch.manual_seed(9)
        x = torch.rand(3, 1, 128, 128)
        z = (x+.04*torch.randn_like(x)).clamp(0, 1)
        clean = (x+.03*torch.randn_like(x)).clamp(0, 1)
        support = torch.zeros_like(x, dtype=torch.bool)
        support[:, :, 30:42, 18:31] = True
        parts, info = self.explain.components(x, z, clean, support)
        torch.testing.assert_close(info["matched"], info["shift"], rtol=2e-5, atol=1e-5)
        self.assertTrue((info["matched"] > 0).all())
        self.assertTrue(((parts["toward"]-clean).abs() <= (x-clean).abs()+1e-7).all())
        self.assertLess(float(((z-parts["withdraw_matched"])*(z-parts["withdraw_shift"])).abs().max()), 1e-7)
        self.assertEqual(set(parts), set(self.explain_table.PARTS))

    def test_unchanged_autoattack_queries_have_zero_aligned_component(self):
        clean = torch.rand(3, 1, 64, 64)
        x = clean.clone()
        x[0] = (x[0]+.02).clamp(0, 1)
        support = torch.zeros_like(x, dtype=torch.bool)
        support[:, :, 25:29, 21:28] = True
        z = (x-.012).clamp(0, 1)
        out, data = self.explain.components(x, z, clean, support)
        self.assertEqual(data["unchanged"].tolist(), [0, 1, 1])
        self.assertTrue(torch.equal(out["toward"][1:], x[1:]))
        self.assertTrue(torch.equal(out["withdraw_matched"][1:], z[1:]))
        self.assertTrue(torch.equal(data["aligned"][1:], torch.zeros(2)))

    def test_projection_and_bootstrap_units(self):
        y = np.array([0, 1, 0, 1])
        values = {("res_"+k): np.array([0, 1, 1, 0]) for k in self.explain_table.PARTS}
        values.update(res_raw=1-y, res_full=y, res_gap_withdraw_shift=y, res_gap_withdraw_matched=y)
        _, changes = self.explain_table.contrasts(values, "res", y)
        np.testing.assert_array_equal(changes["full_minus_raw"], np.full(len(y), 100))
        np.testing.assert_array_equal(changes["contribution_toward"]+changes["contribution_rest"], 100*np.ones(4))
        pairs = self.cross.tables.paired_weights(y, repetitions=30)
        np.testing.assert_allclose(pairs[:, y == 1].sum(1), .5)
        raw = dict(rmse=np.array([5., 8.]))
        out = dict(rmse=np.array([3., 4.]), displacement=np.array([2., 4.]))
        _, cos, ok = self.cross.alignment.geometry(raw, out)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(cos, 1.)

    def test_packed_rows_are_exact_and_preserve_integer_rank(self):
        x = torch.rand(3, 1, 32, 32)
        z = (x*.8+.1).clamp(0, 1)
        support = torch.zeros_like(x, dtype=torch.bool)
        support[:, :, 12:16, 5:9] = True
        dark = self.fast.structure.masks(x, support)
        with torch.no_grad():
            measures = self.fast.FixedMeasures("cpu")(z, x, x, support, dark)
            torch.testing.assert_close(measures, self.fast.structure.evaluate(z, x, x, support, dark), rtol=0, atol=0)
        measures.update(reader_rank=torch.tensor([1, 2, 2425]), reader=torch.tensor([2, 4, 7]))
        rows = self.bench.to_records("pgd", "output", ["a", "b", "c"], torch.tensor([2, 8, 1]), measures)
        self.assertIsInstance(rows[2]["reader_rank"], int)
        self.assertEqual(rows[2]["reader_rank"], 2425)
        self.assertAlmostEqual(rows[2]["rmse"], float(measures["rmse"][2]), places=6)
        with self.assertRaises(ValueError):
            self.fast.columns(measures, torch.full((len(measures), 3), torch.nan))

    def test_signal_losses_use_only_active_teachers(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.normalize = nn.Identity()
                self.backbone = nn.Module()
                for key in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
                    setattr(self.backbone, key, nn.Identity())
                self.backbone.avgpool = nn.AdaptiveAvgPool2d((2, 2))

        data = torch.rand(3, 1, 8, 8, requires_grad=True)
        target = torch.rand(3, 4)
        weight = dict(current=1.5, other=0.)
        module = self.signals.signal
        score = module.paired_response({"current": Reader()}, data, {"current": target}, weight)
        compare = module.joint.angular_error(torch.nn.functional.avg_pool2d(data, 4).flatten(1), target)
        torch.testing.assert_close(score, 1.5*compare)
        self.assertGreater(torch.autograd.grad(score, data)[0].abs().sum(), 0)
        for k in ("two", "self", "off"):
            source, current, other = self.signals.RECIPES[k]
            self.assertEqual(current+other, self.signals.RECIPES["strong"][1])

    def test_development_selection_keeps_accuracy_and_joint_success_separate(self):
        def row(model, counts, five, clean=412, rmse=5.):
            return [dict(model=model, method="self", route=rt, native="self", n=413,
                         correct=count, fix_five=num, rmse=rmse, ssim=.97)
                    for rt, count, num in zip(("clean", "pgd", "old"), (clean, *counts), (0, *five))]
        records = row("good", (340, 310), (270, 239))+row("more", (355, 375), (50, 120))
        records += row("loss", (400, 400), (256, 200), rmse=8.)+row("bad", (400, 400), (380, 380), clean=405)
        raw = {k: dict(rmse=7., ssim=.96) for k in ("pgd", "old")}
        options = self.choose.candidates(records, raw)
        winners = self.choose.select(options)
        self.assertEqual(winners["primary"]["model"], "good")
        self.assertEqual(winners["recognition"]["model"], "more")

    def test_training_structure_weight_follows_returns_and_is_finite(self):
        field = torch.full((2, 1, 96, 96), .1)
        field[0, :, 12:16, 23:27] = 1.
        field[1] = field[0].flip((-2, -1))
        weights = self.fidelity.area_weights(field)
        torch.testing.assert_close(weights[0], weights[1].flip((-2, -1)), rtol=2.e-5, atol=1.e-5)
        self.assertGreater(float(weights[0, 0, 12, 24]), float(weights[0, 0, 48, 48]))
        self.assertTrue(torch.isfinite(self.fidelity.area_weights(torch.zeros_like(field))).all())
        self.assertEqual(float(self.fidelity.region_loss(field, field)), 0.)
        image = torch.rand_like(field, requires_grad=True)
        loss = self.fidelity.region_loss(image, field)
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, image)[0]).all())
        scores = torch.randn(4, 10)
        self.assertEqual(float(self.fidelity.soft_target(scores, scores)), 0.)
        self.assertGreater(float(self.fidelity.soft_target(scores, scores.flip(1))), 0.)

    def test_plans_include_both_noise_sources_and_no_duplicate_endpoint(self):
        from unittest.mock import patch
        a, b = [dict(model=k, method=opt) for k, opt in (("signal_two", "pair"), ("fidelity_self", "self_medium"))]
        for x, y in ((a, b), (a, a), (b, a), (b, b), (dict(model="fidelity_off", method="off_mild"), a)):
            with patch.object(self.plan, "selected", return_value={"primary": x, "recognition": y}), \
                    patch.object(self.plan, "identity", return_value=(3000, "fake")):
                options = self.plan.primary("development")
                keys = [name for group in options["models"] for name in group["methods"]]
                self.assertEqual(len(keys), len(set(keys)))
                for name in ("early", "primary", "low", "recognition"):
                    self.assertIn(options[name], keys)
                self.assertEqual(options["recognition"] == "integrated", x == y)
                self.assertIn("swap_single", keys)
                self.assertIn("trained_off", keys)
        with self.assertRaises(ValueError):
            self.plan.option("oracle")

    def test_truth_checked_rows_keep_unchanged_aa_and_count_losses(self):
        import tempfile
        identities = [("a", 0), ("b", 1), ("c", 2)]
        def block(pred, mse):
            return dict(rmse=np.array(mse), ssim=np.ones(3), displacement=np.ones(3),
                        **{k: np.array(pred) for k in self.cross.NAMES})
        case = "res8_autoattack"
        values = {("clean", "raw"): block([0, 0, 2], [0, 0, 0]),
                  (case, "raw"): block([1, 0, 1], [1, 0, 1]),
                  (case, "out"): block([0, 1, 1], [1, 1, 1])}
        with tempfile.TemporaryDirectory() as output:
            self.denom.summarize(identities, values, Path(output))
            rows = self.cross.tables.read_rows(Path(output)/"clean_paired.csv")
            row = next(r for r in rows if r["method"] == "out" and r["reader"] == "res")
            self.assertEqual((row["n"], row["actual_edit"], row["repaired_actual"]), ("3", "2", "1"))
            self.assertEqual(row["unchanged_input_gain"], "1")

    def test_eight_bit_rerender_preserves_shape_and_has_half_unit_bound(self):
        image = torch.rand(3, 1, 128, 128)
        z = self.fmt.export(image)
        self.assertEqual(z.shape, image.shape)
        torch.testing.assert_close(self.fmt.export(z), z, rtol=0, atol=0)
        self.assertLess(float((z-image).abs().amax()), .5001/255)
        torch.testing.assert_close(z*255, (z*255).round(), rtol=0, atol=0)
        with self.assertRaises(TypeError):
            self.fmt.export(image.byte())

    def test_source_average_preserves_pairing(self):
        y = np.array([0, 1, 2, 3])
        first = {k: y.copy() for k in self.cross.NAMES}
        first.update({k: np.ones(4) for k in self.cross.tables.PRIMARY})
        values = {(rt, "restored"): dict(first) for rt in self.cross.ROUTES}
        values["mob8_pgd", "restored"]["mob"] = y+1
        table = self.cross.combined(values, y)
        condition = {(r["source"], r["route"]): r for r in table}
        self.assertEqual(condition["same", "pgd"]["external"], 100.)
        self.assertEqual(condition["own", "pgd"]["external"], 75.)
        self.assertEqual(condition["own", "pgd"]["fresh"], 100.)

    def test_prefetch_and_small_tail_keep_all_method_rows(self):
        stream = importlib.import_module("stream_score")
        self.assertEqual(list(stream.prefetch(lambda n: n*3, range(9), depth=2)), list(range(0, 27, 3)))
        with self.assertRaises(ZeroDivisionError):
            list(stream.prefetch(lambda n: 1/n, [1, 0, 3]))
        with self.assertRaises(ValueError):
            list(stream.prefetch(lambda n: n, [], depth=0))
        pending, expected, actual = [], [], []
        names = ["left", "right"]
        ids = ["id"+str(i) for i in range(13)]
        y = torch.arange(13) % 10
        for start in range(0, 13, 10):
            sl = slice(start, start+10)
            batch = []
            for m, method in enumerate(names):
                stats = dict(res=(y[sl]+m) % 10, value=y[sl].float()*.12345678, rank=y[sl]+11)
                batch.append(self.fast.pack(stats))
                expected.extend(self.bench.to_records("pgd", method, ids[sl], y[sl], stats))
            pending.append((start, stats, torch.stack(batch)))
        stream.emit(pending, actual, "pgd", names, ids, y)
        self.assertEqual(pending, [])
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 26)

    def test_image_writer_preserves_pixels_and_surfaces_failures(self):
        from unittest.mock import patch
        import tempfile
        meta = dict(group="test", routes=["clean"], methods=["raw", "bounded"], batch=10, n=12)
        stream = importlib.import_module("stream_score")
        ids = [str(i) for i in range(12)]
        x = torch.rand(12, 1, 128, 128)*.75
        with tempfile.TemporaryDirectory() as output, patch.object(self.frozen, "ROOT", Path(output)):
            with self.frozen.ImageWriter(meta, depth=1) as writer:
                for j in (0, 10):
                    u = x[j:j+10]
                    writer.submit("clean", j, ids[j:j+10], dict(raw=u, bounded=u+.01), u, ["bounded"])
            for j in (0, 10):
                key, arr = stream.read_batch(meta, "clean", ids, j)
                self.assertEqual(j, key)
                torch.testing.assert_close(arr[1], x[j:j+10]+.01, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                stream.read_batch(meta, "clean", ids[::-1], 0)
            with self.assertRaises(ValueError):
                with self.frozen.ImageWriter(meta) as writer:
                    writer.submit("clean", 0, ids[:10], dict(raw=x[:10], bounded=x[:10]+.1), x[:10], ["bounded"])
            with self.assertRaises(ValueError):
                with self.frozen.ImageWriter(meta) as writer:
                    writer.submit("clean", 0, ids[:10], dict(raw=x[:10], bounded=x[:10]*torch.nan),
                                  x[:10], ["bounded"])

    def test_isolation_design_and_inactive_gradient_paths(self):
        module = importlib.import_module("isolate").attribution
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.semantic = nn.Linear(1, 512)
                self.condition = nn.Linear(512, 1)
                self.weight = nn.Parameter(torch.tensor(.1))
                self.scale, self.alpha = torch.tensor(.7), torch.ones(3)*.95
                self.count = 0

            def observe(self, x, field):
                self.count += 1
                return self.semantic((x+field).mean((2, 3)))

            def estimate(self, x, high, source):
                v = self.semantic(x.mean((2, 3)))
                z = x*self.weight
                if source != "none":
                    z = z+self.condition(v if source == "self" else high)[:, :, None, None]
                return z, v

            def backbone(self, x, t):
                return x*self.weight

        from unittest.mock import patch
        a = torch.rand(3, 1, 24, 24)
        batch = a[:2], a, torch.rand(2, 1024), torch.randn_like(a[:2]), torch.tensor([2]), torch.randn_like(a[2:])
        with patch.object(module.fidelity, "compare", side_effect=lambda r, z, t, **kwargs: z.square().mean()):
            for mode in importlib.import_module("isolate").MODES:
                config = module.settings(mode)
                net = Net()
                loss, stats = module.objective(net, {}, batch, config, amp=False)
                loss.backward()
                self.assertEqual(net.count, int(mode in ("early", "both")))
                self.assertEqual(net.semantic.weight.grad is None, mode == "image")
                self.assertEqual(net.condition.weight.grad is None, mode in ("read", "image"))
                self.assertEqual(float(stats[2]) == 0., mode in ("plain", "noscore"))
                if mode in ("early", "both"):
                    reference = module.fidelity.objective(net, {}, batch, config, amp=False)
                    torch.testing.assert_close(stats, reference[1], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            module.settings("unknown")

    def test_translation_keeps_target_order_and_field_differences_separate(self):
        position = importlib.import_module("shift_restore")
        summary = importlib.import_module("position_table")
        x = torch.rand(3, 1, 32, 32)
        z = x*.99
        for dy, dx in position.OFFSETS:
            shifted = z.roll((dy, dx), (-2, -1)).roll((-dy, -dx), (-2, -1))
            self.assertTrue(torch.equal(shifted, z))
            self.assertFalse(position.different(shifted, z, x, x)["change_rms"].any())
        ids = [("a", 0), ("b", 1)]
        values = {k: 0. for k in (*self.cross.tables.METRICS, *self.cross.NAMES, "field_rms",
                                  "relative_shift", "change_rms", "raw_error")}
        rows = [dict(route="clean", sample=s, label=y, method="low", dy=0, dx=0, **values) for s, y in ids]
        self.assertIn(("low", 0, 0), summary.read_rows(rows, ids, "clean", ["low"], [(0, 0)]))
        with self.assertRaises(ValueError):
            summary.read_rows(rows[::-1], ids, "clean", ["low"], [(0, 0)])
        with self.assertRaises(ValueError):
            summary.read_rows(rows, ids, "clean", ["low"], [(0, 0), (3, -5)])

    def test_external_repair_requires_the_same_reader_and_initially_correct_image(self):
        evidence = importlib.import_module("joint_evidence")
        readers = self.cross.OTHERS
        y = np.zeros(3)
        def block(loss):
            return dict(rmse=np.full(3, loss), ssim=np.full(3, 1-loss/10),
                        stable_rmse=np.full(3, loss), dark_rmse=np.full(3, loss), contrast_rmse=np.full(3, loss),
                        **{k: np.zeros(3) for k in readers}, **{k+"_cos": np.ones(3)-loss/10 for k in readers},
                        **{k+"_rank": np.ones(3) for k in readers})
        clean, raw, restored = block(0), block(7), block(5)
        for k in readers[:2]:
            raw[k][:] = 1
        clean[readers[0]][1] = 1
        restored[readers[0]+"_cos"][2] = .2
        restored[readers[1]+"_cos"][2] = .2
        ev = evidence.events(y, clean, raw, restored, readers)
        np.testing.assert_array_equal(ev["two_damage"], [True, False, True])
        np.testing.assert_array_equal(ev["repaired_once"], [True, True, False])
        np.testing.assert_array_equal(ev["repaired_twice"], [True, False, False])
        ev = evidence.own_events(y, clean, raw, restored, readers[0])
        np.testing.assert_array_equal(ev["repaired_five_closer"], [True, False, False])

    def test_prefetched_draws_match_the_original_training_sequence(self):
        from unittest.mock import patch
        isolation = importlib.import_module("isolate")
        images = torch.randn(6, 32, 1, 16, 16)
        targets = torch.randn(32, 1024)
        for recipe in ("mixed", "color"):
            cfg = dict(seed=2611, views=isolation.first.VIEWS[recipe])
            rng = torch.Generator(device="cpu")
            with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
                batches = list(isolation.batches(cfg, images, targets, "cpu", 20))
            self.assertEqual(len(batches), 20)
            for i, batch in enumerate(batches, 1):
                expected = isolation.first.draw(cfg, rng, i, images, targets, "cpu")
                torch.testing.assert_close(batch, expected, rtol=0, atol=0)

    def test_registered_grid_has_three_options_per_model(self):
        from unittest.mock import patch
        rows = []
        for m in self.plan.expected_runs():
            for opt in ("self", "self_mild", "self_medium"):
                for rt in ("pgd", "old", "clean"):
                    rows.append(dict(model=m, route=rt, native="self", method=opt, n=413,
                                     correct=410, fix_five=200, rmse=4., ssim=.98))
        raw = [dict(route=rt, method="raw", rmse=7., ssim=.96) for rt in ("pgd", "old")]
        entries = self.choose.candidates(rows, {r["route"]: r for r in raw})
        self.assertEqual(len(entries), 42)
        with patch.object(self.plan.tables, "read_rows", side_effect=[raw, rows[3:]]):
            with self.assertRaisesRegex(ValueError, "fourteen"):
                self.plan.selected("unregistered")

    def test_swapping_descriptor_never_translates_or_swaps_the_image(self):
        from types import SimpleNamespace
        swap = importlib.import_module("swap_instance")
        x = torch.linspace(.1, .6, 8*8*8).reshape(8, 1, 8, 8)
        y = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2])
        indices = swap.paired_fields(y)
        self.assertTrue((y[indices["within"]] == y).all())
        self.assertFalse((indices["within"] == torch.arange(8)).any())
        self.assertFalse((y[indices["between"]] == y).any())
        source = {"pair": torch.rand(8, 512), "low": torch.rand(8, 512)}
        options = {"pair": {"source": "pair"}, "low": {"source": "self"}}
        def edit(image, reference):
            return image+reference[:, 0, None, None, None]*.02
        model = SimpleNamespace(estimate=lambda a, b: (edit(a, b), None))
        runner = SimpleNamespace(low=lambda a, b: dict(image=edit(a, b)))
        results = swap.controls(model, runner, source, slice(5, 8), indices, x[5:], options, 0)
        self.assertEqual(list(results), swap.METHODS)
        for key in source:
            for branch, order in indices.items():
                target = edit(x[5:], source[key][order[5:]])
                torch.testing.assert_close(results[key+"_"+branch], target, atol=0, rtol=0)

    def test_snapshot_retains_old_optimizer_and_ema_after_update(self):
        import tempfile
        from types import SimpleNamespace
        repeat = importlib.import_module("repeat_training")
        net = nn.Linear(6, 2)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        net(torch.rand(5, 6)).sum().backward()
        opt.step()
        data = dict(step=500, opt=opt.state_dict(), model=net.state_dict(), ema=net.state_dict(),
                    trace=[dict(loss=.25, step=500)])
        target = repeat.snapshot(data)
        target_weight = net.weight.detach().clone()
        with tempfile.TemporaryDirectory() as output:
            file = Path(output)/"slot_1.pt"
            host = SimpleNamespace(s=repeat.s, STEPS=1000)
            key = ["test", "restart", 500]
            with repeat.buffered(host, "cpu") as writer:
                host.s.save(file, data, key)
                opt.step()
                data["trace"][0]["loss"] = 123.
            self.assertIs(host.s, repeat.s)
            loaded = repeat.s.load(file, key)
            torch.testing.assert_close(target, loaded, rtol=0, atol=0)
            torch.testing.assert_close(loaded["model"]["weight"], target_weight, rtol=0, atol=0)
            self.assertEqual(len(writer.rows), 1)
            self.assertTrue(hasattr(loaded["model"], "_metadata"))
            with self.assertRaises(RuntimeError):
                with repeat.buffered(host, "cpu"):
                    raise RuntimeError("interrupt")
            self.assertIs(host.s, repeat.s)
