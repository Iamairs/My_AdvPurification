"""Paired image formation, between-chip signal, and fixed-head geometry on the development cohort."""
import torch
from torch.nn import functional as F

import readouts
from readouts import obs, s, DOC
from advpur.research.diffpure import first_step_readout as op

WIDTHS = (1, 2, 4, 8, 16, 32)


def physical(ctx):
    """Test the known-noise identity on unclipped estimates, not after range projection."""
    data = ctx["dev"]
    ids, clean, e = data["ids"], data["raw"], ctx["field"]
    cfg = ctx["meta"][0]
    sigma = cfg["sigma"]
    n = sigma["100"]*e
    parts = [obs.batch(ctx["meta"], j, ids[j:j+obs.BATCH]) for j in range(0, len(ids), obs.BATCH)]
    rows, scales, pictures = [], [], {}
    for route, key in obs.ROUTES.items():
        x = data[key]
        img, pred = [torch.cat([part[route]["plus"][k] for part in parts]) for k in ("image", "eps")]
        y = x+n
        correction = sigma["180"]*pred
        est = y-correction
        torch.testing.assert_close(img, est.clamp(0, 1), atol=8e-7, rtol=0)
        pictures[route] = (img, correction)
        u, ref = pictures["clean"]
        # The change of noise prediction *between* paired inputs need not resemble its absolute value.
        torch.testing.assert_close(est-(clean+n-ref), (x-clean)-(correction-ref), atol=5e-7, rtol=0)
        values = dict(delta=op.pixel_rms(x-clean), linf=255*(x-clean).flatten(1).abs().amax(1),
                      actual=op.pixel_rms(n), predicted=op.pixel_rms(correction),
                      rms_y=op.pixel_rms(y-clean), clipped_y=op.pixel_rms(y.clamp(0, 1)-clean),
                      rms_u=op.pixel_rms(img-clean), preclip=op.pixel_rms(est-clean),
                      diff_pre=op.pixel_rms((x-clean)-(correction-ref)), diff_out=op.pixel_rms(img-u),
                      alignment=op.response_change(img-u, x-clean),
                      diff_prediction=op.pixel_rms(correction-ref),
                      predicted_cos=F.cosine_similarity(correction.flatten(1), n.flatten(1)),
                      remaining_noise_projection=op.response_change(img-clean, n),
                      y_saturation=((y < 0) | (y > 1)).float().flatten(1).mean(1),
                      u_saturation=((est < 0) | (est > 1)).float().flatten(1).mean(1))
        rows.append(dict(route=route, n=len(x), **{k: round(float(v.double().mean()), 8) for k, v in values.items()}))
        for width in WIDTHS:
            pool = lambda z: F.avg_pool2d(z, width)
            signal = pool(clean)
            rms = lambda t: round(float(op.pixel_rms(t).mean()), 7)
            scales.append(dict(route=route, width=width, n=len(x),
                               clean_contrast=rms(signal-signal.mean((2, 3), keepdim=True)),
                               injected=rms(pool(n)), theory=round(255*sigma["100"]/width, 7),
                               input_difference=rms(pool(x-clean)), first_difference=rms(pool(img-u)),
                               error=rms(pool(img-clean)), noisy_error=rms(pool(y-clean))))
    return rows, scales


def geometry(ctx, vectors):
    y = ctx["dev"]["y"]
    fc = ctx["fc"]
    h, ty = ctx["train"]["clean"], ctx["train"]["y"]
    basis = op.decision_basis(fc.weight)
    start = vectors["clean"]["raw", 0]
    center = torch.stack([h[ty == k].mean(0) for k in range(10)])[y]
    norm = torch.linalg.vector_norm
    teacher = dict(contrast_rank=basis.size(1), free=512-basis.size(1),
                   train_between=op.centered_fraction(h, ty),
                   val_between=op.centered_fraction(start, y),
                   train_clean_hits=int((fc(h).argmax(1) == ty).sum()),
                   train_mean_hits=int((fc(center).argmax(1) == y).sum()),
                   train_mean_reference_cosine=float(F.cosine_similarity(start, center).mean()),
                   val_retrieval_chance=len(y.unique())/len(y),
                   train_center_margin=float(op.margin(fc(center), y).mean()))
    # An oracle maps every development vector to its training class centroid. This is diagnostic only.
    torch.testing.assert_close(op.retrieval(center, start, y)["top1"].sum(), torch.tensor(10., dtype=torch.double))
    out = []
    for route, values in vectors.items():
        for key in ("raw", "gaussian_plus", "first_plus", "mlp_gaussian", "linear",
                    "mlp_full", "minus_full", "pair_full", "mlp_within", "mlp_center"):
            seed = 0 if (key, 0) in values else 2501
            q = values[key, seed]
            u = vectors["clean"][key, seed]
            bias = u-start
            delta = q-u
            total = q-start
            a, b = fc(u), fc(q)
            p, r = a.argmax(1), b.argmax(1)
            mean = lambda t: round(float(t.double().mean()), 7)
            sq = lambda t: mean(t.double().square().sum(1))
            coupled = 2*mean((bias.double()*delta.double()).sum(1))
            if abs(sq(bias)+sq(delta)+coupled-sq(total)) > 1e-3:
                raise ValueError("Error decomposition failed")
            adv_margin = op.margin(b, y)
            clean_margin = op.margin(a, y)
            # If no competing class can close the gap that the clean decision had, the argmax is unchanged.
            own = op.margin(a, p)
            displacement = b-a
            worst = displacement.amax(1)-displacement.gather(1, p[:, None]).flatten()
            fixed = own > worst
            if ((p != r) & fixed).any():
                raise ValueError("Violation of the pairwise score bound")
            out.append(dict(route=route, method=key, seed=seed, n=len(y), hits=int((r == y).sum()),
                            changed=int((p != r).sum()), fixed_bound=int(fixed.sum()),
                            kept_correct=int(((p == y) & (r == y)).sum()),
                            lost=int(((p == y) & (r != y)).sum()), gained=int(((p != y) & (r == y)).sum()),
                            margin=mean(adv_margin), lost_margin=mean(clean_margin-adv_margin),
                            gap_challenge=mean(worst), bias_sq=sq(bias), delta_sq=sq(delta),
                            cross=coupled, total_sq=sq(total),
                            drift=op.drift(q, u), contrast_drift=op.drift(q.double()@basis, u.double()@basis),
                            delta_contrast=mean(norm(delta.double()@basis, dim=1))))
    return teacher, out


def domains(ctx):
    train = ctx["train"]
    rows = []
    for view in ("raw", "gaussian_plus", "first_plus"):
        fit = train["observed"] if view == "first_plus" else ctx["control"][view.split("_")[0]]
        values = {r: readouts.probes.STUDY.emb.standardize(fit, v[view]) for r, v in ctx["stats"].items()}
        for name, sl in (("means", slice(0, 512)), ("std", slice(512, 1024)), ("both", slice(0, 1024))):
            for rt, response in values.items():
                z = response[:, sl]
                rows.append(dict(view=view, components=name, route=rt, n=len(z),
                                 drift=op.drift(z, values["clean"][:, sl]),
                                 between=op.centered_fraction(z, ctx["dev"]["y"])))
    return rows


@torch.no_grad()
def main():
    ctx = readouts.context()
    vectors = readouts.obtain(ctx)
    pixels, scales = physical(ctx)
    teacher, vectors_info = geometry(ctx, vectors)
    inputs = domains(ctx)
    for name, rows in (("pixels", pixels), ("scales", scales), ("geometry", vectors_info), ("domains", inputs)):
        s.write_rows(DOC/f"{name}.csv", rows)
    s.paths.write_once(DOC/"signals.json", dict(stage="development post hoc evaluation", teacher=teacher,
                       source=s.json_hash(s.read(DOC/"readouts.json")), code=s.signatures(__file__, op.__file__)))
    print(teacher, pixels[1], flush=True)


if __name__ == "__main__":
    main()
