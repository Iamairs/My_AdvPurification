"""Prespecified frozen-prior benchmarks. Only the canonical U-Net, current guide and heads are loaded."""
import study as s
import fit_local as fit
from advpur.research.diffpure.shared_restore import bias, calibration as ca, cues, fusion, guided, local

# Selected from 413 development observations. Same low and high readings for all controls.
GUARD = dict(size=5, gain=3., dc=3., detail=2., protect=1.)
HEADS = ("input", "low", "all")
MAIN = ("raw", "ddim", "pair", "short", "input_cnn", "low_cnn", "spatial", "agree", "boost", "balanced")
CONTROLS = ("low8", "direct", "short_box", "short_shuffle", "local_shuffle", "low_agree", "balanced_shuffle",
            "linear_gain", "gain_only", "no_agreement")


def metadata():
    return dict(model="shared", base=s.read(s.DOC/"shared_test.json")["model"],
                settings=GUARD, heads={k: s.read(fit.DEST/(fit.tag("mixed", k, fit.SEED)+"_complete.json"))
                                      for k in HEADS},
                code=s.signatures(__file__, fit.__file__, bias.__file__, ca.__file__, cues.__file__,
                                  fusion.__file__, guided.__file__, local.__file__))


class Paths:
    def __init__(self, spec, device):
        self.model, self.identity = s.model(spec, device)
        self.heads = {k: fit.restored(fit.tag("mixed", k, fit.SEED), device, self.identity)[0] for k in HEADS}
        if self.identity != metadata()["base"]:
            raise ValueError("Unexpected shared model")

    def primary(self, x, record, *, estimates=None):
        low = cues.neutral(self.model, x, 8) if estimates is None else estimates[0]
        u, v = cues.from_cache(record, x.device)
        parsed = cues.fields(self.model, x, observed=(u, v), lows=None if estimates is None else estimates[1:])
        z = self.heads["all"](x, parsed)
        boosted = bias.expand(x, z, **GUARD)
        net = self.model.classifier
        return dict(raw=x, ddim=record["ddim"].to(x.device), pair=record["pair2"].to(x.device),
                    short=guided.corrected(net, x, low, v),
                    input_cnn=self.heads["input"](x, parsed), low_cnn=self.heads["low"](x, parsed),
                    spatial=z, agree=ca.iterate(net, x, z, v), boost=boosted,
                    balanced=ca.iterate(net, x, boosted, v))

    def controls(self, x, record, other, *, estimates=None):
        net = self.model.classifier
        low = cues.neutral(self.model, x, 8) if estimates is None else estimates[0]
        u, v = cues.from_cache(record, x.device)
        mids = [cues.neutral(self.model, x, k) for k in (16, 48)] if estimates is None else estimates[1:]
        f = cues.fields(self.model, x, observed=(u, v), lows=mids)
        swapped = cues.fields(self.model, x, observed=(u, other), lows=mids)
        z = self.heads["all"](x, f)
        b = self.heads["all"](x, swapped)
        shallow = self.heads["low"](x, f)
        return dict(low8=low, direct=guided.corrected(net, x, x, v),
                    short_box=guided.corrected(net, x, low, v, bounded=True),
                    short_shuffle=guided.corrected(net, x, low, other), local_shuffle=b,
                    low_agree=ca.iterate(net, x, shallow, v),
                    balanced_shuffle=ca.iterate(net, x, bias.expand(x, b, **GUARD), other),
                    linear_gain=ca.iterate(net, x, guided.box(x, x+2.5*(z-x)), v),
                    gain_only=ca.iterate(net, x, bias.expand(x, z, size=5, gain=3., dc=3., detail=2.), v),
                    no_agreement=ca.iterate(net, x, z, v, rule="constant"))

    def deployed(self, name):
        m, head = self.model, self.heads["all"]
        if name == "pair":
            return m
        if name == "ddim":
            return m.generate
        if name in ("spatial", "input_cnn", "low_cnn"):
            selected = "all" if name == "spatial" else name.split("_")[0]
            return local.LocalRestore(m, self.heads[selected])
        if name == "short" or name == "short_box":
            return guided.ShortRestore(m, bounded=name == "short_box")
        if name == "direct":
            return guided.ShortRestore(m, level=0)
        if name == "agree":
            return ca.CalibratedRestore(m, head)
        if name in ("boost", "balanced"):
            return bias.BoundedBias(m, head, params=GUARD, steps=6 if name == "balanced" else 0)
        raise ValueError(name)

    def abbreviated(self, x, eps):
        obs = cues.early(self.model, x, eps)
        f = cues.fields(self.model, x, observed=obs)
        z = self.heads["all"](x, f)
        v = obs[1]
        net = self.model.classifier
        return dict(spatial=z, agree=ca.iterate(net, x, z, v),
                    balanced=ca.iterate(net, x, bias.expand(x, z, **GUARD), v),
                    short=guided.corrected(net, x, cues.neutral(self.model, x, 8), v)), net.backbone.fc(v)
