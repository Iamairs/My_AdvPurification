"""Validate new reader scheduling on a development panel, with no test method predictions."""
import argparse
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

import study as s
import benchmark
import diagnostics as val
import fast_measure
import frozen
import panels
import reference_masks
import replay
import representation as rep
import stream_score
from advpur.research.diffpure.shared_restore import structure


def baseline(worker, meta, route):
    rows = []
    for j in range(0, len(worker.ids), s.BS):
        sl = slice(j, j+s.BS)
        images = frozen.batch(meta, route, j)
        if images["ids"] != worker.ids[sl]:
            raise ValueError("Invalid source order")
        clean = worker.data["views"]["clean"][sl].to(worker.device)
        x = worker.data["views"][route][sl].to(worker.device)
        area = worker.support[sl]
        masks = area, structure.masks(clean, area)
        index = torch.arange(j, j+len(x), device=worker.device)
        y, mask = rep.matches(worker.labels, index)
        cpu = torch.stack(list(images["pixels"].values()))
        if not torch.isfinite(cpu).all() or cpu.min() < 0 or cpu.max() > 1:
            raise ValueError("Invalid pixels")
        scores = {}
        for name, z in zip(images["pixels"], cpu.to(worker.device)):
            scores[name] = dict(**worker.fidelity(z, clean, x, *masks),
                                linf=(z-x).abs().flatten(1).amax(1)*255, **worker.predict(z, y, index, mask))
        stacked = torch.stack([fast_measure.pack(stats) for stats in scores.values()]).cpu()
        for (name, stats), matrix in zip(scores.items(), stacked):
            rows.extend(benchmark.to_records(route, name, worker.ids[sl], worker.y[sl], stats, matrix))
    return rows, benchmark.validate_replay(worker.data, rows, worker.reference)


@torch.no_grad()
def check(device):
    spec = s.setup(device)
    data, _ = val.data.paired(spec, "val")
    ids, y = data["ids"], data["y"]
    clean, observed = data["raw"], data["raw_current"]
    masks = reference_masks.get(spec, "val", ids)
    packet = dict(ids=ids, y=y, views=dict(clean=clean, pgd=observed))
    def bank(d):
        models = {n: panels.network(spec, n, d) for n in rep.NAMES}
        return {name: torch.cat([rep.readout(net, x.to(d))[1] for x in clean.split(s.BS)])
                for name, net in models.items()}
    with patch.object(panels, "pack", return_value=packet), patch.object(reference_masks, "get", return_value=masks), \
            patch.object(rep, "gallery", side_effect=bank), patch.object(benchmark, "original_predictions",
                                                                     return_value=({}, {})):
        worker = stream_score.Readers(spec, device)
    rows = []
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder, patch.object(frozen, "ROOT", Path(folder)):
        for methods in (["observed"], ["observed", "midpoint", "truth"]):
            meta = dict(group="validation"+str(len(methods)), n=len(y), routes=["pgd"], methods=methods, batch=s.BS)
            with frozen.ImageWriter(meta) as writer:
                for j in range(0, len(y), s.BS):
                    sl = slice(j, j+s.BS)
                    x, c = observed[sl], clean[sl]
                    images = dict(observed=x, midpoint=(x+c)*.5, truth=c)
                    writer.submit("pgd", j, ids[sl], {k: images[k] for k in methods}, x, [])
            procedures = {"baseline": lambda: baseline(worker, meta, "pgd"),
                          "stream": lambda: worker.route(meta, "pgd")}
            reference = procedures["baseline"]()
            if procedures["stream"]() != reference or len(reference[0]) != len(ids)*len(methods):
                raise ValueError("Streaming and standard measures disagree")
            for trial in range(4):
                order = list(procedures)[::1 if trial % 2 == 0 else -1]
                for name in order:
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    result = procedures[name]()
                    torch.cuda.synchronize()
                    duration = time.monotonic()-start
                    if result != reference:
                        raise ValueError("Diverging reader output")
                    rows.append(dict(methods=len(methods), mode=name, repeat=trial, entries=len(result[0]),
                                     seconds=round(duration, 5), images_per_second=round(len(result[0])/duration, 3)))
            for name in procedures:
                print(len(methods), name, statistics.median(v["images_per_second"] for v in rows
                      if v["mode"] == name and v["methods"] == len(methods)), flush=True)
    folder = s.DOC/"performance"
    s.write_rows(folder/"stream.csv", rows)
    s.capture.atomic_json(folder/"stream.json", dict(n=len(ids), scope="val", exact=True,
        batch=s.BS, repeats=4, warmup=1, reader_count=len(rep.NAMES), hash=s.sha(folder/"stream.csv"),
        code=s.signatures(__file__, stream_score.__file__, benchmark.__file__, frozen.__file__,
                          rep.__file__, fast_measure.__file__, replay.__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    check(p.parse_args().device)
