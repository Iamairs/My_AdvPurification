"""Reproduce the two shared 1x1 probes without reading test or paired validation features."""
import torch

import spatial_probe as probe
import spatial_readout as readout
import study as s


KEYS = ("low_joint", "high_joint")
ROOT = s.ROOT/"spatial_decoder"
DEST = s.DOC/"spatial_decoder"


def identity(spec):
    registered = s.read(probe.DEST/"readout/protocol.json")
    features = s.read(probe.DEST/"complete.json")
    export = s.read(s.DOC/"standalone"/"primary.json")
    cfg = probe.protocol(export, spec)
    if (features["protocol"] != s.json_hash(cfg) or registered["archive"] != features
            or s.read(probe.DEST/"protocol.json") != cfg or registered["ridge"] != readout.RIDGE
            or registered["code"] != s.signatures(readout.__file__)
            or registered["fit"] != "clean_train_only" or registered["relu"] is not True
            or any(list(readout.MODES[k]) != registered["modes"][k] for k in KEYS)):
        raise ValueError("Check probe features, training data and fit")
    return dict(train=s.read(probe.DEST/"train_raw.json"), archive=s.json_hash(registered),
                models={k: registered["models"][k] for k in KEYS}, code=s.signatures(__file__))


def file(meta):
    return ROOT/"linear.pt", [s.json_hash(meta), "ridge"]


def load(spec):
    meta = identity(spec)
    record = s.read(DEST/"fit.json")
    if record != meta:
        raise ValueError("The fixed linear fit differs from the original protocol")
    weights = s.load(*file(meta))
    if (list(weights) != list(KEYS) or any(s.ct.fingerprint(weights[k]) != meta["models"][k] for k in KEYS)
            or not all(torch.isfinite(v).all() for pair in weights.values() for v in pair)):
        raise ValueError("Unmatched ridge weights")
    return tuple(weights[k] for k in KEYS)


def fit():
    spec = s.setup("cpu")
    torch.set_num_threads(4)
    meta = identity(spec)
    cfg = s.read(probe.DEST/"protocol.json")
    ids, _, targets, training = readout.load(spec, cfg, "train", "raw")
    if len(set(ids)) != 2334 or s.json_hash(ids) != meta["train"]["ids"]:
        raise ValueError("Unexpected linear fit sample set")
    pair = {}
    for key in KEYS:
        pair[key] = readout.train(readout.inputs(training, readout.MODES[key]), targets)
        checksum = s.ct.fingerprint(pair[key])
        if checksum != meta["models"][key]:
            raise ValueError("Clean linear probe did not reproduce")
        print(key, checksum, flush=True)
    if not s.valid(*file(meta)):
        path, marker = file(meta)
        s.save(path, pair, marker)
    s.paths.write_once(DEST/"fit.json", meta)
    torch.testing.assert_close(load(spec), tuple(pair.values()), rtol=0, atol=0)


if __name__ == "__main__":
    fit()
