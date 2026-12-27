"""All predictors receive the exact same grayscale tensor. No updates to these networks."""
from __future__ import annotations

import csv
import gzip
import io
import os

import torch

import experiment as ex
from experiment import s, DEVICE, BATCH, semantic, TEMP, DOC
import representation as rep
import fast_measure
from advpur.research.diffpure.shared_restore import structure

QUALITY = ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")
METRICS = (*QUALITY, "displacement", "bright_iou", "edge_cos")
METHODS = {"plain": ("none", None, .6), "fit": ("feature", None, .6),
           "fit15": ("feature", None, 1.5), "b1": ("feature", None, .6), "b2": ("feature", None, .6),
           **{name+suffix: ("semantic", name, strength) for name in ("zero", "q50", "q90")
              for suffix, strength in (("", .6), ("_15", 1.5))}}


def save_table(file, rows):
    """Write UTF-8 compressed CSV with a reproducible header."""
    file.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    temp = file.with_suffix(f".{os.getpid()}.tmp")
    temp.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), compresslevel=5, mtime=0))
    temp.replace(file)


def load_table(file):
    with gzip.open(file, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Endpoints:
    """Fixed-input replay is never used in the public differentiable path."""
    def __init__(self, classifier):
        self.classifier = classifier
        self.runners = {}

    def __call__(self, name, image, v, tables):
        style, key, strength = METHODS[name]
        if style == "none":
            return image
        tau = tables[key][-1].to(DEVICE) if key else image.new_zeros(10)
        pair = style, strength
        if pair not in self.runners:
            def edit(z, vector, limit):
                return {"z": semantic.endpoint(self.classifier, z, vector, style, limit, strength)}
            self.runners[pair] = ex.replay.ExactReplay(edit, BATCH)
        return self.runners[pair](image, v, tau)["z"]


class Assess:
    def __init__(self, spec, classifier, names):
        self.nets = {}
        self.hashes = {}
        for name in names:
            if name == "other":
                net, digest = ex.diagnostics.previous(spec, DEVICE)
            else:
                net = classifier if name == "res" else ex.panels.network(spec, name, DEVICE)
                digest = ex.panels.checkpoint(spec, name)[1]["sha256"]
            self.nets[name] = net.eval().requires_grad_(False)
            self.hashes[name] = digest
        self.classifier = classifier
        self.measure = fast_measure.FixedMeasures(DEVICE)
        self.replay = ex.replay.ExactReplay(self.read_all, BATCH)
        self.edit = Endpoints(classifier)

    def read_all(self, image):
        result = {}
        for reader, net in self.nets.items():
            logits, vector = rep.readout(net, image)
            result[reader] = logits
            result[reader+"_vector"] = vector
        return result

    @torch.no_grad()
    def prepare(self, pack):
        self.clean = []
        for image, area in zip(pack["views"]["clean"].split(BATCH), pack["support"].split(BATCH), strict=True):
            image, area = image.to(DEVICE), area.to(DEVICE)
            self.clean.append((image, area, structure.masks(image, area), self.replay(image)))

    @torch.no_grad()
    def measure_one(self, image, base, query, y, vector, index):
        clean, support, dark, truth = self.clean[index]
        quality = self.measure(image, clean, query, support, dark)
        out = {k: quality[k] for k in METRICS}
        out["edit"] = structure.spread(image-base)
        responses = self.replay(image)
        target = self.classifier.backbone.fc(vector)
        out["ref"] = target.argmax(1)
        out["score_gap"] = semantic.difference(responses["res"], target).abs().amax(1)
        for reader in self.nets:
            logits = responses[reader]
            out[reader] = logits.argmax(1)
            out[reader+"_orig"] = truth[reader].argmax(1)
            out[reader+"_cos"] = (responses[reader+"_vector"]*truth[reader+"_vector"]).sum(1)
            if reader in ("res", "other"):
                alt = logits.scatter(1, y[:, None], -torch.inf)
                out[reader+"_gap"] = logits.gather(1, y[:, None])[:, 0]-alt.amax(1)
        return out

    @torch.no_grad()
    def score(self, pack, split, route, tag, base, refs, tables, variants, extras, *, smoke=False):
        folder = DOC/"measurements"/tag/split/route
        if len(set(variants)) != len(variants) or any(v in extras for v in variants):
            raise ValueError("Duplicated variant")
        outputs = list(variants)+list(extras)
        meta = dict(tag=tag, split=split, route=route, source=pack["parent"], n=len(base),
                    samples=s.json_hash(pack["ids"]), labels=s.json_hash(pack["y"].tolist()),
                    area=s.ct.fingerprint([pack["support"]]), readers=self.hashes,
                    refs={k: s.ct.fingerprint([v]) for k, v in refs.items()},
                    thresholds={k: s.ct.fingerprint([t]) for k, t in tables.items()},
                    base=s.ct.fingerprint([base]), extra={k: s.ct.fingerprint([v]) for k, v in extras.items()},
                    variants=outputs, settings={k: list(METHODS[k]) for k in variants},
                    code=s.signatures(__file__, semantic.__file__, structure.__file__, rep.__file__,
                                      fast_measure.__file__, s.layer_guidance.__file__))
        datafile = folder/"items.csv.gz"
        done = folder/"complete.json"
        if not smoke:
            s.paths.write_once(folder/"protocol.json", meta)
            if done.exists():
                recorded = s.read(done)
                if recorded["config"] != s.json_hash(meta) or recorded["sha256"] != s.sha(datafile):
                    raise ValueError("Incompatible analysis archive")
                return
        chunks = {key: [] for key in outputs}
        rows = []
        ref_alias = {"b1": "b1", "b2": "b2"}
        for ix, j in enumerate(range(0, len(base), BATCH)):
            sl = slice(j, j+BATCH)
            image = base[sl].to(DEVICE)
            query = pack["views"][route][sl].to(DEVICE)
            y = pack["y"][sl].to(DEVICE)
            reference = {k: v[sl].to(DEVICE) for k, v in refs.items()}
            stats = []
            for name in outputs:
                vector = reference[ref_alias.get(name, "v")]
                z = extras[name][sl].to(DEVICE) if name in extras else self.edit(name, image, vector, tables)
                values = self.measure_one(z, image, query, y, vector, ix)
                stats.append(fast_measure.pack(values))
                chunks[name].append(z)
            matrix = torch.stack(stats).cpu()
            for name, block in zip(outputs, matrix, strict=True):
                cols = fast_measure.columns(values, block)
                for i, sid in enumerate(pack["ids"][sl]):
                    rows.append(dict(sample=sid, label=int(pack["y"][j+i]), method=name,
                                     **{k: v[i] for k, v in cols.items()}))
            if (ix+1)%10 == 0 or j+BATCH >= len(base):
                for name in outputs:
                    chunks[name] = [z.cpu() for z in chunks[name]]
            if j % 500 == 0 or j+BATCH >= len(base):
                print("score", tag, route, len(outputs), min(j+BATCH, len(base)), s.gpu_memory(DEVICE), flush=True)
        for name in outputs:
            values = torch.cat(chunks[name])
            if not torch.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError("Out-of-range restored image")
            chunks[name] = values
        if len(rows) != len(base)*len(outputs):
            raise ValueError("Incomplete scores")
        if smoke:
            return chunks
        save_table(datafile, rows)
        cache = TEMP/"endpoints"/tag/split/(route+".pt")
        # Save float images separately from Git for subsequent examples and identity checks.
        s.save(cache, chunks, [s.json_hash(meta)])
        s.paths.write_once(done, dict(config=s.json_hash(meta), sha256=s.sha(datafile),
                                      cache=s.sha(cache), outputs={k: s.ct.fingerprint([v]) for k, v in chunks.items()},
                                      peak_mib=s.gpu_memory(DEVICE)))


@torch.no_grad()
def path_diagnostics(generator, pack, route, clean_run, run):
    """Independent analysis after sampling. Only these diagnostics read paired targets."""
    from sample_bridge import TAPS
    board = generator.schedule
    rows = []
    for j in range(0, len(pack["ids"]), BATCH):
        sl = slice(j, j+BATCH)
        clean, obs = [pack["views"][k][sl].to(DEVICE) for k in ("clean", route)]
        field = pack["field"][sl].to(DEVICE)
        delta = obs-clean
        for k in TAPS:
            state = run[f"positive{k}"][sl].to(DEVICE)
            z0 = clean_run[f"positive{k}"][sl].to(DEVICE)
            pred = run[f"estimate{k}"][sl].to(DEVICE)
            target = clean_run[f"estimate{k}"][sl].to(DEVICE)
            a, b = board.ab[board.grid[k]]
            ideal, _ = ex.path.forward_pair(board, clean, obs, field, k)
            proj = lambda z: (z*delta).flatten(1).mean(1)/delta.flatten(1).square().mean(1).clamp_min(1e-14)
            relative = (state-z0)/(2*a)
            positive = (state-ideal)/(2*a)
            w = ((b/a)/board.sigma)**2
            values = dict(state_gap=structure.spread(positive), relative_gap=structure.spread(relative-w*delta),
                          pair_gap=structure.spread(relative), projection=proj(relative), ideal_ratio=pred.new_full((len(pred),), w),
                          x0_error=structure.spread(pred-clean), clean_error=structure.spread(target-clean),
                          x0_gap=structure.spread(pred-target), x0_projection=proj(pred-target))
            cols = fast_measure.columns(values, fast_measure.pack(values))
            for i, sid in enumerate(pack["ids"][sl]):
                rows.append(dict(sample=sid, label=int(pack["y"][j+i]), step=k+1, level=board.grid[k]+1,
                                 **{key: v[i] for key, v in cols.items()}))
    save_table(DOC/"paths"/generator.tag/(route+".csv.gz"), rows)
