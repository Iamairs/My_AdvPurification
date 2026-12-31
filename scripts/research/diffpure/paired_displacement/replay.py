"""Check archived labels against replay. Keep the same FP32 reader/batch across all defenses."""

from score import (
    readers,
    load,
    ds,
    torch,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    seed_everything,
    atomic_json,
)
from summarize import read, DOC


@torch.no_grad()
def replay(case, device):
    info, get = load(case, 180)
    cfg = ds.resources.configuration()
    test, archive, _ = ds.mp.cohort(cfg)
    idx = [archive.index[k] for k in info["ids"]]
    part = ds.resources.Chips(
        torch.from_numpy(archive.clean[idx]), torch.tensor(info["labels"]), info["ids"], test.fingerprint
    )
    assert len(info["inputs"]["excluded"]) == (1000 if case == "mstar2" else 800)
    protocol, results = read(DOC / "results" / f"{case}_180.json.gz")
    assert protocol == info
    nets = readers("mstar", info, device)
    checks = {}
    for i, route in enumerate(info["routes"][1:], 1):
        r, attack = route.split("/")
        x, scores, _ = ds.mp.fetch(archive, part, r, attack, info["inputs"]["readers"][r])
        assert torch.equal(x, get(i)["x"])
        net = nets[r]
        raw = torch.cat([net(a.to(device)).cpu() for a in x.split(40)])
        pred = raw.argmax(1)
        assert pred.tolist() == results[route]["views"]["raw"]["pred"][r]
        bad = (scores != pred).nonzero().flatten()
        diff = []
        for j in bad.tolist():
            diff.append(
                dict(
                    index=j,
                    truth=int(part.labels[j]),
                    old=int(scores[j]),
                    new=int(pred[j]),
                    gap=float(raw[j, pred[j]] - raw[j, scores[j]]),
                )
            )
        checks[route] = dict(
            n=len(x),
            mismatch=len(diff),
            details=diff,
            old_correct=int((part.labels == scores).sum()),
            new_correct=int((part.labels == pred).sum()),
        )
        print(case, route, len(diff), max((v["gap"] for v in diff), default=0), flush=True)
    return checks


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        atomic_json(
            DOC / "replay.json", {case: replay(case, ds.cp.only_device()) for case in ("mstar", "mstar2")}
        )
