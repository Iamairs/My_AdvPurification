"""Generate all one-prior, externally guided images before any measurements by the four readers."""
import argparse
import time
import torch

import study as s
import frozen
import foundation as base
import collect_shared as collect
import extended
import panels
import prior_replay
from advpur.research.diffpure.shared_restore import replacement


class ExportPaths(base.Paths):
    """Include the arithmetic of the public methods even when a gain is exactly one."""

    def levels(self, x, estimates):
        if estimates is None:
            estimates = [base.cues.neutral(self.model, x, k) for k in (8, 16, 48)]
        low, *rest = estimates
        return low, (base.guided.low_start(x, low, 1.), *rest)

    def primary(self, x, record, *, estimates=None):
        _, levels = self.levels(x, estimates)
        out = super().primary(x, record, estimates=levels)
        # bias.resolve computes start + (result - start) * fraction at fraction=1.
        start = out["boost"]
        out["balanced"] = start + (out["balanced"] - start)
        return out

    def controls(self, x, record, other, *, estimates=None):
        low, levels = self.levels(x, estimates)
        out = super().controls(x, record, other, estimates=levels)
        out["low8"] = low
        return out


def shuffled(current, meta, ids):
    # This manipulation uses a fixed random derangement, independent of labels.
    permutation = replacement.permutation(torch.zeros(len(ids), dtype=torch.long), "random")
    out = {k: [] for k in meta["routes"]}
    for j in range(0, len(ids), s.BS):
        row = collect.batch(current, j)
        if row["ids"] != ids[j:j+s.BS]:
            raise ValueError("Reference order mismatch")
        for rt in meta["routes"]:
            values = row["records"][rt]
            out[rt].append((values["vplus"]+values["vminus"])*.5)
    return {k: torch.cat(parts)[permutation] for k, parts in out.items()}, permutation


@torch.no_grad()
def main(group, device):
    spec = s.setup(device)
    model = ExportPaths(spec, device)
    current = collect.metadata("test")
    other = extended.config(current)
    control = group == "controls"
    routes = s.TEST if control else panels.VIEWS
    methods = base.CONTROLS if control else base.MAIN
    info, data, field = frozen.initialize(group, spec, methods, routes, base.metadata(),
                                          s.signatures(__file__, replacement.__file__, prior_replay.__file__,
                                                       prior_replay.replay.__file__,
                                                       prior_replay.graph_step.__file__), device)
    runner = prior_replay.Generation(model, control, device)
    if control:
        mapping, perm = shuffled(current, info, data["ids"])
        s.paths.write_once(frozen.DEST/group/"permutation.json",
                           dict(sha256=s.json_hash(perm.tolist()), seed=260917, labels_used=False))
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            if all(s.valid(*frozen.file(info, rt, j)) for rt in routes):
                continue
            row = collect.batch(current, j) if control else extended.all_records(current, other, j)
            if row["ids"] != data["ids"][sl] or not torch.equal(row["y"], data["y"][sl]):
                raise ValueError("Wrong pairing")
            for rt in routes:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                saved = row["records"][rt]
                images = runner(x, saved, mapping[rt][sl].to(device) if control else None)
                if j == 0:
                    eps = field[sl].to(device)
                    for k, z in images.items():
                        if (not control and k != "raw") or (control and k in ("short_box", "direct")):
                            torch.testing.assert_close(z, model.deployed(k)(x, eps), atol=0, rtol=0,
                                                       msg=lambda err: f"{rt} {k}: {err}")
                bounded = [k for k in ("spatial", "agree", "balanced", "boost", "short_box", "balanced_shuffle")
                           if k in images]
                writer.submit(rt, j, row["ids"], images, x, bounded)
            if j % 200 == 0 or j+10 >= len(data["ids"]):
                print(group, j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    frozen.finish(info, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("group", choices=("foundation", "controls"))
    args = p.parse_args()
    main(args.group, args.device)
