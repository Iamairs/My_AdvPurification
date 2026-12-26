"""Exercise fast paths with validation inputs only, before reading test outcomes."""
import gc
import sys

import torch

import study as s
import diagnostics as val
import train_joint as train
import generate_joint
import prior_replay
import foundation
import replay
import explain
import panels
import representation as rep


@torch.no_grad()
def check(device):
    spec = s.setup(device)
    meta = val.metadata()
    samples, src = val.data.paired(spec, "val")
    field = val.data.noise(samples, "val", device)
    stats = {}

    def record(name, runner):
        if runner.checks != 2:
            raise ValueError("Both graph checks required")
        stats[name] = dict(checks=runner.checks, calls=runner.calls)
        print(name, stats[name], s.gpu_memory(device), flush=True)

    def inputs():
        for j in (0, 10, 410):
            pack = val.batch(meta, j)
            d = pack["routes"]["pgd"]
            yield d["x"].to(device), field[j:j+s.BS].to(device), d

    def restoration():
        net, _ = train.load_net(spec, train.name("feature"), device)
        options = {k: dict(source=k) for k in ("pair", "off", "self", "single", "shuffle")}
        runner = generate_joint.Generator(net, options, device)
        for x, eps, d in inputs():
            images, _ = runner(x, eps, (x.roll(1, 0), eps.roll(1, 0)))
            for key, img in images.items():
                if key != "shuffle":
                    torch.testing.assert_close(img, generate_joint.deployed(net, options[key])(x, eps),
                                               rtol=0, atol=0)
        for k in ("high", "low", "off", "current"):
            record("integrated_"+k, getattr(runner, k))

    def shared(control):
        paths = foundation.Paths(spec, device)
        runner = prior_replay.Generation(paths, control, device)
        for x, eps, d in inputs():
            row = dict(plus=d["u"], minus=d["u"], vplus=d["v"], vminus=d["v"], ddim=d["ddim"], pair2=d["pair"])
            runner(x, row, d["v"].roll(2, 0).to(device))
        record("controls" if control else "foundation", runner.generate)

    def readers():
        nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
        x = samples["raw"][:32].to(device)
        y = torch.arange(len(x), device=device) % 4
        banks = {k: rep.readout(net, x)[1] for k, net in nets.items()}
        runner = replay.ExactReplay(lambda *args: rep.evaluate(nets, banks, *args), s.BS)
        other = replay.ExactReplay(lambda img, label: explain.predict(nets, img, label), s.BS)
        for i in (0, 10, 20, 30):
            image = x[i:i+s.BS]
            index = torch.arange(i, i+len(image), device=device)
            label, mask = rep.matches(y, index)
            out = runner(image, label, index, mask)
            torch.testing.assert_close(out, rep.metrics(nets, banks, image, y, index), atol=0, rtol=0)
            other(image, label)
        record("score", runner)
        record("intervene", other)

    for func in (restoration, lambda: shared(False), lambda: shared(True), readers):
        gc.collect()
        torch.cuda.empty_cache()
        func()
    code = s.signatures(__file__, prior_replay.__file__, generate_joint.__file__, replay.__file__,
                        rep.__file__, explain.__file__, foundation.__file__)
    s.paths.write_once(s.DOC/"performance/replay_extended.json",
                       dict(scope="validation_smoke", protocol=s.json_hash(meta), stats=stats, code=code))


if __name__ == "__main__":
    check(sys.argv[1])
