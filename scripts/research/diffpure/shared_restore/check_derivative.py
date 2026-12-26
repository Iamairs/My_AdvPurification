"""Forward/reverse directional derivative check on the CPU export, with a fixed Gaussian field."""
import argparse
import torch

import study as s
import local_observations
from advpur.research.diffpure.shared_restore import single


def check(net, x, field, source, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(x.shape, generator=rng)
    v /= v.norm()
    read = torch.randn(x.shape, generator=rng)
    def forward(data):
        return net.predict(data, field, source=source)
    prediction, directions = torch.func.jvp(forward, (x,), (v,))
    point = x.detach().requires_grad_()
    output = forward(point)
    torch.testing.assert_close(tuple(prediction), tuple(output), rtol=0, atol=0)
    rows = []
    for key, a, b in zip(output._fields, output, directions):
        u = read if key == "image" else torch.randn(a.shape, generator=rng)
        gradient = torch.autograd.grad((a*u).sum(), point, retain_graph=key != "logits")[0]
        if not (torch.isfinite(gradient).all() and gradient.norm() > 0):
            raise ValueError("Invalid input derivative")
        fwd = (u.double()*b.double()).sum()
        rev = (gradient.double()*v.double()).sum()
        torch.testing.assert_close(fwd, rev, rtol=5e-4, atol=1e-4)
        rows.append(dict(source=source, seed=seed, target=key, forward=float(fwd),
                         reverse=float(rev), difference=float(abs(fwd-rev)), norm=float(gradient.norm())))
    return rows


def main(plan):
    s.setup("cpu")
    info = s.read(s.DOC/"standalone"/(plan["tag"]+".json"))
    if info["plan"] != s.json_hash(plan):
        raise ValueError("Incompatible model")
    net, _ = single.restore_model(info["file"], sha256=info["sha256"])
    data = local_observations.batch(local_observations.metadata("val"), 0)
    points = data["samples"]["pgd"]["x"][:3].clamp(.05, .95)
    fields = torch.randn(points.shape, generator=torch.Generator().manual_seed(26885))
    dest = s.DOC/"cost"/plan["tag"]
    details = dict(plan=info["plan"], file=info["sha256"], torch=str(torch.__version__),
                   device="cpu", seed=26885, ids=data["ids"][:3], code=s.signatures(__file__, single.__file__),
                   atol=1e-4, rtol=5e-4)
    rows = []
    for source in ("pair", "single", "self"):
        for i in range(len(points)):
            result = check(net, points[i:i+1], fields[i:i+1], source, 6529+i)
            rows.extend(dict(sample=details["ids"][i], **r) for r in result)
            print(source, i, [r["difference"] for r in result], flush=True)
    s.paths.write_once(dest/"adjoint.json", details)
    s.write_rows(dest/"adjoint.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan")
    main(s.read(s.paths.ROOT/p.parse_args().plan))
