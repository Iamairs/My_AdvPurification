"""Independently recompute the first-step floating-point outlier without CUDA graph replay."""
import torch

import bridge_generate as gen
from bridge_generate import c, s, DEST, DEVICE, train, path

SAMPLE = "val/BRDM2/HB19853.png"


@torch.no_grad()
def main():
    spec = s.setup(DEVICE)
    shared, model_info = s.model(spec, DEVICE)
    samples, src = c.val.data.paired(spec, "val")
    cfg, done = gen.metadata("E")
    meta = cfg["validation"]
    if (model_info != meta["model"] or src != meta["source"] or meta["samples"] != s.json_hash(samples["ids"])
            or meta["labels"] != s.json_hash(samples["y"].tolist())):
        raise ValueError("Mismatched inputs")
    model, _ = train.load_model(shared.purifier.model, s.read(DEST/"train/E/protocol.json"))
    schedule = path.Schedule(shared.purifier.process)
    field = c.val.data.noise(samples, "val", DEVICE)
    ref = gen.stage.fit.fields(samples["raw"], meta["seed"])
    if s.ct.fingerprint([field]) != meta["field"] or s.ct.fingerprint([ref]) != meta["reference"]:
        raise ValueError("Wrong noise field")
    i = samples["ids"].index(SAMPLE)
    j = (i//s.BS)*s.BS
    sl = slice(j, j+s.BS)
    ids, y = samples["ids"][sl], samples["y"][sl]
    base = gen.load(*gen.metadata("A"), j, ids, y)
    saved = gen.load(cfg, done, j, ids, y)
    z, eps, target = (v.to(DEVICE) for v in base["teacher"][0])
    clean, query = [samples[k][sl].to(DEVICE) for k in ("raw", "raw_old")]
    hint = model.condition(gen.cues.early(shared, query, ref[sl].to(DEVICE))[1])
    t = schedule.grid[0]
    time = torch.full((len(ids),), t, dtype=torch.long, device=DEVICE)
    a, b = [z.new_full((len(ids), 1, 1, 1), value) for value in schedule.ab[t]]
    r = field[sl].to(DEVICE)
    torch.testing.assert_close(schedule.start(clean, r), z, atol=0, rtol=0)
    paired, _ = path.paired_targets("C", clean, query, a, b, schedule.sigma, (z, eps))
    direct = schedule.start(query, r)

    def estimate(state):
        return .5*(schedule.advance(state, model(state, time, hint), 0)[1]+1)

    p, q = estimate(paired), estimate(direct)
    rms = c.structure.spread
    torch.testing.assert_close(q.cpu(), saved["taps"]["old"][0], rtol=0, atol=0)
    stat = torch.stack([rms(p-target), rms(q-target), rms(.5*(paired-direct))], dim=1)
    torch.testing.assert_close(stat.cpu(), saved["diagnostics"]["old"][0][:, [1, 2, 4]], rtol=0, atol=0)
    err = (stat[:, 0]-stat[:, 1]).abs()
    if err.argmax().item() != i-j or stat[:, 2].max() > 1e-5 or err.max() > 5e-4:
        raise ValueError("Unexpected reference or state discrepancy")
    output = dict(sample=SAMPLE, group="E", route="old", batch_start=j, source=s.sha(__file__),
                  digest=s.json_hash(done), eager_exact=True, error_delta=float(err[i-j]), input_rms=float(stat[i-j, 2]),
                  paired_rmse=float(stat[i-j, 0]), direct_rmse=float(stat[i-j, 1]), output_rms=float(rms(p-q)[i-j]))
    s.paths.write_once(DEST/"roundoff.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
