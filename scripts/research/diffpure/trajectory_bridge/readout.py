"""Read frozen observations and fit only a 1024-to-512 regression on clean training chips."""
from __future__ import annotations

import copy
import time

import torch

import experiment as ex
from experiment import s, ROOT, DOC, DEVICE, BATCH, TEMP
from advpur.research.diffpure.reference_mechanism.conditioned import OrdinaryReadout

STUDY = s.dual.fit.study


@torch.no_grad()
def statistics(shared, x, field):
    u = s.ablation.estimate(shared.purifier.process, shared.purifier.noise_model, x, field, 100, 180)
    return s.tr.responses(shared.classifier, u)[0]


def fit(shared, spec, tag, digest, training):
    """Same optimizer, target, seed and preprocessing as the original 2501 reader."""
    data, manifest = training
    clean = data["raw"]
    field = ex.data.noise(data, "train", DEVICE)
    cfg = dict(data=manifest, checkpoint=digest, level=[100, 180], field=s.ct.fingerprint([field]),
               epochs=STUDY.EPOCHS, seed=2501, batch=BATCH, torch=str(torch.__version__),
               code=s.signatures(__file__, STUDY.__file__, s.ablation.__file__, s.tr.__file__,
                                 STUDY.emb.__file__, s.conditioned.__file__))
    key = [s.json_hash(cfg)]
    dest = DOC/"readers"/tag
    f = ROOT/"readers"/(tag+".pt")
    s.paths.write_once(dest/"protocol.json", cfg)
    if not s.valid(f, key):
        start = time.monotonic()
        observed, targets = [], []
        with torch.no_grad():
            for x, z in zip(clean.split(BATCH), field.split(BATCH), strict=True):
                x = x.to(DEVICE)
                observed.append(s.dual.reg.flat(statistics(shared, x, z.to(DEVICE)), "4").cpu())
                targets.append(s.tr.responses(shared.classifier, x)[1].cpu())
        obs, y = torch.cat(observed), torch.cat(targets)
        if obs.shape != (2334, 1024) or y.shape != (2334, 512):
            raise ValueError("Invalid training observation dimensions")
        mean, sd = obs.mean(0), obs.std(0, unbiased=False).clamp_min(1e-5)
        center = y.mean(0)
        scale = (y-center).square().mean().sqrt()
        a = (obs-mean)/sd
        with torch.enable_grad():
            net, trace = STUDY.train(a, a, (y-center)/scale, cfg["seed"], "mlp")
        reader = OrdinaryReadout(net.encoder, net.head, mean, sd, center, scale)
        if trace[-1]["epoch"] != 60 or not all(torch.isfinite(z).all() for z in reader.state_dict().values()):
            raise ValueError("Invalid fitted MLP")
        s.save(f, dict(reader=reader.state_dict(), trace=trace, observed=s.ct.fingerprint([obs]),
                       target=s.ct.fingerprint([y])), key)
        print("fitted clean reader", tag, round(time.monotonic()-start, 1), flush=True)
    pack = s.load(f, key)
    fresh = copy.deepcopy(shared.reader)
    fresh.load_state_dict(pack["reader"], strict=True)
    s.write_rows(dest/"trace.csv", pack["trace"])
    s.paths.write_once(dest/"complete.json", dict(protocol=key[0], sha256=s.sha(f), observed=pack["observed"],
                       target=pack["target"], reader=s.ct.fingerprint(fresh.state_dict().values())))
    return fresh.eval().requires_grad_(False)


def get(shared, tag, digest):
    folder = DOC/"readers"/tag
    info = s.read(folder/"protocol.json")
    done = s.read(folder/"complete.json")
    filename = ROOT/"readers"/(tag+".pt")
    if info["checkpoint"] != digest or done["protocol"] != s.json_hash(info) or done["sha256"] != s.sha(filename):
        raise ValueError("MLP and denoiser do not match")
    reader = copy.deepcopy(shared.reader)
    reader.load_state_dict(s.load(filename, [done["protocol"]])["reader"], strict=True)
    if s.ct.fingerprint(reader.state_dict().values()) != done["reader"]:
        raise ValueError("MLP buffer mismatch")
    return reader.eval().requires_grad_(False)


@torch.no_grad()
def observe(shared, pack, name, split, route, digest, older=None, *, historical=False, save=True):
    """Two signs share the U-Net; B2 and B3 use exactly the same observations."""
    x = pack["views"][route]
    field = pack["field"] if historical else ex.reference_field(pack, split)
    protocol = dict(weights=digest, name=name, samples=s.json_hash(pack["ids"]), split=split, route=route,
                    field=s.ct.fingerprint([field]), x=s.ct.fingerprint([x]), historical=historical,
                    reader=s.ct.fingerprint(shared.reader.state_dict().values()), batch=BATCH,
                    original=s.ct.fingerprint(older.state_dict().values()) if older is not None else None,
                    code=s.signatures(__file__, s.tr.__file__, s.shared.__file__, s.ablation.__file__))
    tag = "historical" if historical else name
    f = TEMP/"references"/tag/split/(route+".pt")
    key = [s.json_hash(protocol)]
    if not save or not s.valid(f, key):
        out, prev = [], []
        for j, (images, noise) in enumerate(zip(x.split(BATCH), field.split(BATCH), strict=True)):
            images, noise = images.to(DEVICE), noise.to(DEVICE)
            signs = [statistics(shared, images, e) for e in (noise, -noise)]
            vector = .5*sum(shared.reader(v) for v in signs)
            if j == 0:
                direct = .5*(shared.reference(images, noise)+shared.reference(images, -noise))
                torch.testing.assert_close(vector, direct, atol=0, rtol=0)
            out.append(vector.cpu())
            if older is not None:
                prev.append((.5*sum(older(v) for v in signs)).cpu())
        payload = dict(v=torch.cat(out), b2=torch.cat(prev) if prev else None)
        if not save:
            return payload
        if not torch.isfinite(payload["v"]).all() or len(payload["v"]) != len(x):
            raise ValueError("Invalid first-step estimate")
        s.save(f, payload, key)
    result = s.load(f, key)
    s.paths.write_once(DOC/"references"/tag/split/(route+".json"),
                       dict(**protocol, vector=s.ct.fingerprint([result["v"]]), sha256=s.sha(f)))
    return result
