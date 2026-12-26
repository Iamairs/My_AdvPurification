"""Use the original trainer with a single bounded writer for restart slots on independent seeds."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time

import torch

import study as s
import train_joint as first
import train_fidelity
import train_signal
import freeze


def snapshot(obj):
    """Own mutable tensors and records before the optimizer can change any of them."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True, non_blocking=obj.is_cuda)
    if isinstance(obj, dict):
        state = type(obj)((k, snapshot(v)) for k, v in obj.items())
        if hasattr(obj, "_metadata"):
            state._metadata = copy.deepcopy(obj._metadata)
        return state
    if isinstance(obj, list):
        return [snapshot(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(snapshot(v) for v in obj)
    return copy.deepcopy(obj)


class Slots:
    """Only restart slots are delayed. EMA and its checksums remain synchronous."""
    def __init__(self, base, device, last, pool):
        self.base, self.device, self.last, self.pool = base, device, last, pool
        self.pending = None
        self.rows = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def finish(self):
        if self.pending is not None:
            self.rows.append(self.pending.result())
            self.pending = None

    def write(self, path, frozen, key, elapsed):
        start = time.monotonic()
        self.base.save(path, frozen, key)
        saved = time.monotonic()-start
        state = self.base.load(path, key)
        torch.testing.assert_close(state, frozen, atol=0, rtol=0)
        return dict(step=frozen["step"], slot=path.name, seconds_copy=round(elapsed, 6),
                    seconds_write=round(saved, 6), seconds_verify=round(time.monotonic()-start-saved, 6),
                    bytes=path.stat().st_size, sha256=self.base.sha(path))

    def save(self, path, obj, key):
        if not path.name.startswith("slot_"):
            return self.base.save(path, obj, key)
        if "opt" not in obj or "ema" not in obj or key[-1] != obj["step"]:
            raise ValueError("Unexpected restart object")
        self.finish()
        start = time.monotonic()
        copy_cpu = snapshot(obj)
        if self.device != "cpu":
            torch.cuda.current_stream(self.device).synchronize()
        self.pending = self.pool.submit(self.write, path, copy_cpu, key, time.monotonic()-start)
        if obj["step"] == self.last:
            self.finish()


@contextmanager
def buffered(trainer, device):
    # The trainer's local study binding is the only name changed, during this
    # single-threaded call. The writer operates only on the owned CPU snapshot.
    original = trainer.s
    with ThreadPoolExecutor(max_workers=1) as pool:
        storage = Slots(original, device, trainer.STEPS, pool)
        trainer.s = storage
        try:
            yield storage
        finally:
            trainer.s = original
            storage.finish()


def run(args):
    device, seed = args.device, args.seed
    config = s.read(s.paths.ROOT/args.plan)
    if config != freeze.primary(config["source"]):
        raise ValueError("Use the registered selection")
    stage, mode, _, _, _ = config["choices"]["primary"]["model"].split("_")
    network = first.name("feature", seed=seed)
    settings = s.setup(device)
    meta = first.data.metadata("train")
    dest = s.DOC/"performance"/network
    if not (first.DEST/network/"complete.json").exists():
        training = first.arrays(settings, meta)
        with buffered(first, device) as slots:
            first.train(settings, meta, first.config(meta, "feature", "mixed", seed), training, device)
        if slots.rows:
            s.write_rows(dest/"slots.csv", slots.rows)
        del training
        torch.cuda.empty_cache()
    _, record = first.load_net(settings, network, "cpu")
    engine = train_signal if stage == "signal" else train_fidelity
    torch.cuda.set_per_process_memory_fraction(.34, device)
    data = train_signal.training(settings, meta, device)
    run = engine.name(mode, seed+20, seed)
    if not (engine.DEST/run/"complete.json").exists():
        cfg = engine.config(meta, mode, data[-1], seed+20, seed)
        if stage == "signal":
            with buffered(engine, device) as writing:
                engine.fit(settings, cfg, data, device)
            if writing.rows:
                s.write_rows(dest/"continued.csv", writing.rows)
        else:
            engine.fit(settings, cfg, data, device)
    _, final = engine.load_net(settings, run, "cpu")
    if record["parameters"] != final["initial"]:
        raise ValueError("Unequal parent and child")
    s.paths.write_once(dest/"complete.json", dict(first=record["parameters"], second=final["parameters"],
                     plan=s.json_hash(config), seed=seed, continuation=seed+20, code=s.sha(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    p.add_argument("seed", type=int, choices=[2691, 2751])
    run(p.parse_args())
