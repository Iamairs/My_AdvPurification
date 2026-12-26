"""Score immutable archives with one GPU process, bounded host prefetch and route-level recovery."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time

import torch

import study as s
import benchmark
import fast_measure
import frozen
import panels
import reference_masks
import replay
import representation as rep
from advpur.research.diffpure.shared_restore import structure


def prefetch(function, items, depth=6):
    """Only decode and verify CPU archives in the worker. Always return in input order."""
    if depth < 1:
        raise ValueError("Invalid prefetch depth")
    jobs = deque()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for item in items:
            jobs.append(pool.submit(function, item))
            if len(jobs) >= depth:
                yield jobs.popleft().result()
        while jobs:
            yield jobs.popleft().result()


def read_batch(meta, route, ids, j):
    images = frozen.batch(meta, route, j)
    if images["ids"] != ids[j:j+s.BS] or list(images["pixels"]) != meta["methods"]:
        raise ValueError("Mismatched paired archive")
    arr = torch.stack(list(images["pixels"].values()))
    if (arr.dtype != torch.float32 or arr.shape != (len(meta["methods"]), len(images["ids"]), 1, 128, 128)
            or not torch.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1):
        raise ValueError("Bad restored image")
    return j, arr


def emit(pending, rows, route, methods, ids, y):
    if not pending:
        return
    # One device synchronization per chunk. Keep both batch size and the original row order.
    result = torch.cat([matrix for _, _, matrix in pending], dim=-1).cpu()
    offset = 0
    for j, stats, matrix in pending:
        size = matrix.size(-1)
        for k, method in enumerate(methods):
            rows.extend(benchmark.to_records(route, method, ids[j:j+size], y[j:j+size],
                                             stats, result[k, :, offset:offset+size]))
        offset += size
    pending.clear()


class Readers:
    def __init__(self, spec, device):
        self.spec, self.device = spec, device
        self.data = panels.pack()
        self.ids, self.y = self.data["ids"], self.data["y"]
        self.banks = rep.gallery(device)
        self.nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
        self.predict = replay.ExactReplay(lambda *args: rep.evaluate(self.nets, self.banks, *args), s.BS)
        self.fidelity = fast_measure.FixedMeasures(device)
        self.reference = benchmark.original_predictions()
        self.clean = self.data["views"]["clean"].to(device)
        self.support = reference_masks.get(spec, "test", self.ids).to(device)
        self.labels = self.y.to(device)
        self.fixed = {}
        for j in range(0, len(self.ids), s.BS):
            sl = slice(j, j+s.BS)
            index = torch.arange(j, j+len(self.ids[sl]), device=device)
            masks = self.support[sl], structure.masks(self.clean[sl], self.support[sl])
            self.fixed[j] = index, rep.matches(self.labels, index), masks
        self.verified = set()

    def score(self, j, images, observed):
        sl = slice(j, j+s.BS)
        index, (y, mask), masks = self.fixed[j]
        clean, x = self.clean[sl], observed[sl]
        values = []
        for z in images:
            metrics = self.fidelity(z, clean, x, *masks)
            scores = self.predict(z, y, index, mask)
            stats = dict(**metrics, linf=(z-x).abs().flatten(1).amax(1)*255, **scores)
            if len(z) not in self.verified:
                direct = benchmark.measure(self.nets, self.banks, z, self.labels, index, clean, x, masks)
                torch.testing.assert_close(stats, direct, atol=0, rtol=0)
                self.verified.add(len(z))
            values.append(fast_measure.pack(stats))
        return j, stats, torch.stack(values)

    def route(self, meta, rt):
        pending, rows = [], []
        inputs = self.data["views"][rt].to(self.device)
        read = lambda j: read_batch(meta, rt, self.ids, j)
        for j, batch in prefetch(read, range(0, len(self.ids), s.BS)):
            images = batch.pin_memory().to(self.device, non_blocking=True)
            pending.append(self.score(j, images, inputs))
            if len(pending) >= 8:
                emit(pending, rows, rt, meta["methods"], self.ids, self.y)
        emit(pending, rows, rt, meta["methods"], self.ids, self.y)
        if len(rows) != len(self.ids)*len(meta["methods"]):
            raise ValueError("Wrong result count")
        return rows, benchmark.validate_replay(self.data, rows, self.reference)

    def group(self, group):
        meta = frozen.metadata(group)
        if (len(self.ids) != 2425 or meta["ids"] != s.json_hash(self.ids)
                or meta["panel"] != s.json_hash(s.read(panels.DEST/"protocol.json"))):
            raise ValueError("Unpaired source metadata")
        protocol = benchmark.config(self.spec, meta)
        protocol.update(stream=s.sha(__file__), archive=frozen.digest(meta), batch=s.BS)
        dest = benchmark.DEST/group
        s.paths.write_once(dest/"protocol.json", protocol)
        hashes, replayed = {}, {}
        start = time.monotonic()
        for rt in meta["routes"]:
            file = dest/(rt+".csv")
            part = benchmark.ROOT/group/(rt+".json")
            if part.exists() and file.exists():
                done = s.read(part)
                if (done["sha256"] != s.sha(file) or done["protocol"] != s.json_hash(protocol)
                        or done["route"] != rt or done["n"] != len(self.ids)*len(meta["methods"])):
                    raise ValueError("Changed partial table")
            else:
                rows, previous = self.route(meta, rt)
                s.write_rows(file, rows)
                done = dict(protocol=s.json_hash(protocol), sha256=s.sha(file), route=rt,
                            n=len(rows), replayed=previous)
                s.paths.write_once(part, done)
                del rows
            hashes[rt], replayed[rt] = done["sha256"], done["replayed"]
            print(group, rt, done["n"], round(time.monotonic()-start, 1),
                  s.gpu_memory(self.device), flush=True)
        s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(protocol), replayed=replayed,
                            n=len(self.ids), methods=meta["methods"], routes=meta["routes"], hashes=hashes))


@torch.no_grad()
def main(args):
    spec = s.setup(args.device)
    plan = s.read(s.paths.ROOT/args.plan)
    groups = args.groups or plan["groups"]
    if not set(groups).issubset(plan["groups"]) or len(set(groups)) != len(groups):
        raise ValueError("Use only distinct preregistered groups")
    if plan["panel"] != s.json_hash(s.read(panels.DEST/"protocol.json")):
        raise ValueError("Different input archives")
    scorer = Readers(spec, args.device)
    for group in groups:
        scorer.group(group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    p.add_argument("--groups", nargs="+")
    main(p.parse_args())
