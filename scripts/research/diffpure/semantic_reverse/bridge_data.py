"""Cache fixed paired training paths and observations. No validation or test image is a target."""
import argparse
import time

import torch

import cohort as c
from cohort import s, DEVICE
from advpur.research.diffpure.semantic_reverse import paired_path as path
from advpur.research.diffpure.shared_restore import cues

DEST, ROOT = c.DOC/"pilot", c.ROOT/"pilot"
N, BS, SEED = 512, 8, 27141
T = 20
DRAWS = 2


def shard(j, protocol):
    return ROOT/"teacher"/f"{j:04d}.pt", [s.json_hash(protocol), j]


def config(spec, model_id, samples, source, index):
    ids = [samples["ids"][i] for i in index.tolist()]
    if (len(set(ids)) != N or any(not v.startswith("train/") for v in ids)
            or set(ids) & set(s.read(s.paths.OUT/"cache/val/protocol.json")["ids"])):
        raise ValueError("Invalid training split")
    return dict(model=model_id, split="train", train=spec["splits"]["train"], source=source,
                kind="paired-developer-pilot", selected=s.json_hash(ids), selection=index.tolist(),
                clean=s.ct.fingerprint([samples["raw"][index]]), pgd=s.ct.fingerprint([samples["raw_current"][index]]),
                grid=path.times(T), fields=DRAWS, seed=SEED, n=N, batch=BS, signs=[1, -1], precision="float32",
                torch=str(torch.__version__), parent=s.PARENT, reference=[100, 180],
                code=s.signatures(__file__, c.__file__, c.val.data.__file__, cues.__file__,
                                  path.__file__, s.shared.__file__, s.diffusion.__file__, s.ablation.__file__))


def inputs(spec, model_id):
    samples, digest = c.val.data.paired(spec, "train")
    index = torch.randperm(len(samples["ids"]), generator=torch.Generator().manual_seed(SEED))[:N]
    meta = config(spec, model_id, samples, digest, index)
    return torch.stack([samples[k][index] for k in ("raw", "raw_current")]), meta


def fields(j, draw, shape):
    rng = torch.Generator().manual_seed(SEED*10000+j*DRAWS+draw)
    return torch.randn(shape, generator=rng), torch.randn(shape, generator=rng)


def verify(spec, model_id, full=True):
    data, meta = inputs(spec, model_id)
    if s.read(DEST/"teacher.json") != meta:
        raise ValueError("Different training controls")
    done = s.read(DEST/"teacher_complete.json")
    if done["protocol"] != s.json_hash(meta) or len(done["shards"]) != N//BS:
        raise ValueError("Incomplete clean trajectories")
    if not full:
        return meta, done
    # Keep the teacher's float32 states in RAM. The GPU receives only the current minibatch.
    states = torch.empty(N, DRAWS, 2, T, 2, 128, 128)
    reference = torch.empty(2, N, DRAWS, 512)
    noise = torch.empty(N, DRAWS, 1, 128, 128)
    for j in range(0, N, BS):
        sl = slice(j, j+BS)
        f, key = shard(j, meta)
        row = s.load(f, key)
        if done["shards"][j//BS] != s.read(f.with_suffix(".json"))["sha256"]:
            raise ValueError("Different path cache")
        states[sl] = row["states"]
        reference[:, sl] = row["reference"]
        noise[sl] = row["noise"]
    return meta, done, data, states, reference, noise


@torch.no_grad()
def main(smoke):
    start = time.monotonic()
    spec = s.setup(DEVICE)
    model, identity = s.model(spec, DEVICE)
    data, meta = inputs(spec, identity)
    pur = model.purifier
    schedule = path.Schedule(pur.process, T)
    if not smoke:
        s.paths.write_once(DEST/"teacher.json", meta)
    hashes, checks = [], []
    for j in range(0, N, BS):
        filename, key = shard(j, meta)
        if smoke or not s.valid(filename, key):
            clean, pgd = data[:, j:j+BS].to(DEVICE)
            saved = torch.empty(BS, DRAWS, 2, T, 2, 128, 128, device=DEVICE)
            vectors = torch.empty(2, BS, DRAWS, 512, device=DEVICE)
            noises = []
            for h in range(DRAWS):
                noise, ref = fields(j, h, clean.shape)
                noises.append(noise)
                noise, ref = noise.to(DEVICE), ref.to(DEVICE)
                for source, x in enumerate((clean, pgd)):
                    vectors[source, :, h] = cues.early(model, x, ref)[1]
                for pos, sign in enumerate((1, -1)):
                    def store(k, z, eps, prediction):
                        saved[:, h, pos, k] = torch.cat((z, eps), 1)
                    final = schedule.run(lambda z, t, k: pur.noise_model(z, t), clean, sign*noise, store)
                    if j == 0 or j+BS == N:
                        from advpur.research.diffpure.semantic_reverse.conditional import reverse
                        direct = reverse(pur, clean, sign*noise, T)
                        torch.testing.assert_close(final, direct, atol=0, rtol=0)
            if not torch.isfinite(saved).all() or not torch.isfinite(vectors).all():
                raise ValueError("Nonfinite teacher path")
            if smoke:
                print("smoke: 4 paths aligned", saved.shape, vectors.shape, schedule.sigma,
                      s.gpu_memory(DEVICE), flush=True)
                return
            s.save(filename, dict(states=saved.cpu(), reference=vectors.cpu(), noise=torch.stack(noises, 1),
                                  exact_replay=j == 0 or j+BS == N), key)
        hashes.append(s.read(filename.with_suffix(".json"))["sha256"])
        if j == 0 or j+BS == N:
            if not s.load(filename, key)["exact_replay"]:
                raise ValueError("Missing replay")
            checks.append(j)
        if j % 64 == 0 or j+BS == N:
            print("teacher", j+BS, N, round(time.monotonic()-start, 1), s.gpu_memory(DEVICE), flush=True)
    s.paths.write_once(DEST/"teacher_complete.json",
                       dict(protocol=s.json_hash(meta), replay=checks, shards=hashes, sigma=schedule.sigma))
    print("teacher complete", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args().smoke)
