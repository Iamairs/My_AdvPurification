"""Evaluate the frozen 20-level predictor at the identical paired states to control for noise scale."""
import time

import torch

import bridge_score as scoring
from bridge_score import gen, s, c, DEVICE, DEST

OUT = DEST/"timing"


@torch.no_grad()
def main():
    spec = s.setup(DEVICE)
    shared, model_info = s.model(spec, DEVICE)
    samples, src = c.val.data.paired(spec, "val")
    cfg, done = gen.metadata("A")
    meta = cfg["validation"]
    if (model_info != meta["model"] or src != meta["source"] or meta["samples"] != s.json_hash(samples["ids"])
            or meta["labels"] != s.json_hash(samples["y"].tolist())):
        raise ValueError("Invalid frozen model or development data")
    schedule = gen.path.Schedule(shared.purifier.process)
    predictor = gen.base_runner(shared)
    factors = []
    for k in gen.TICKS:
        t = schedule.grid[k]
        a, b = schedule.ab[t]
        factors.append(dict(step=k+1, timestep=t, sigma=b/a, x0_error_scale=255*b/(2*a),
                            residual_fraction=b/a/schedule.sigma))
    control = dict(stage="development post hoc frozen paired-state and free positive branch", base=s.json_hash(done),
                   n=len(samples["ids"]), factors=factors, batch=s.BS,
                   code=s.signatures(__file__, gen.__file__, gen.path.__file__, scoring.__file__))
    rows, start = [], time.monotonic()
    for j in range(0, len(samples["ids"]), s.BS):
        sl = slice(j, j+s.BS)
        ids, y = samples["ids"][sl], samples["y"][sl]
        pack = gen.load(cfg, done, j, ids, y)
        clean = samples["raw"][sl].to(DEVICE)
        for k in gen.TICKS:
            t = schedule.grid[k]
            z, eps, ref = (v.to(DEVICE) for v in pack["teacher"][k])
            time_ids = torch.full((len(ids),), t, dtype=torch.long, device=DEVICE)
            a, b = [z.new_full((len(ids), 1, 1, 1), value) for value in schedule.ab[t]]
            for rt, col in scoring.ROUTES.items():
                x = samples[col][sl].to(DEVICE)
                if not torch.equal(pack["images"][rt]["raw"], samples[col][sl]):
                    raise ValueError("Mismatched paired images")
                paired, target = gen.path.paired_targets("C", clean, x, a, b, schedule.sigma, (z, eps))
                raw = predictor(paired, time_ids)["eps"]
                _, estimate = schedule.advance(paired, raw, k)
                estimate = (estimate+1)*.5
                free = pack["taps"][rt][k].to(DEVICE)
                if rt == "clean":
                    torch.testing.assert_close(raw, eps, atol=0, rtol=0)
                    torch.testing.assert_close(estimate, ref, atol=0, rtol=0)
                spread = c.structure.spread
                values = dict(eps_loss=(raw-target).square().flatten(1).mean(1), paired_x0=spread(estimate-ref),
                              free_x0=spread(free-ref), free_clean=spread(free-clean),
                              ideal_input=spread(.5*(paired-z)/a))
                if k == 0:
                    torch.testing.assert_close(values["paired_x0"], values["free_x0"], rtol=1e-5, atol=5e-5)
                rows.extend(scoring.rows(ids, y, rt, "base", values, step=k+1))
        if j % 100 == 0 or len(ids) != s.BS:
            print("paired control", j+len(ids), round(time.monotonic()-start, 1), s.gpu_memory(DEVICE), flush=True)
    s.paths.write_once(OUT/"protocol.json", control)
    s.write_rows(OUT/"items.csv", rows)
    s.paths.write_once(OUT/"complete.json", dict(protocol=s.json_hash(control), table=s.sha(OUT/"items.csv")))


if __name__ == "__main__":
    main()
