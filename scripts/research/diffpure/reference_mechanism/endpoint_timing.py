"""Measure the additional cost of returning an image on the same inputs and hardware."""
import os
import statistics
import sys
import time

import torch

from common import DOC, begin, json_hash, paths, read, sha, write_rows
from export_reference import inference
from advpur.research.diffpure.reference_mechanism import feedback, fixed_correction

CALLS = dict(direct=1, antithetic=2, input=1, ddim=20, guided=21, endpoint=21, pair_endpoint=22)


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .12)
    model = inference(spec, "mlp_4_2501", device)
    pur, net = model.purifier, model.classifier
    dataset = paths.split(spec, "val")
    previous = read(DOC/"timing.json")
    destination = DOC/"pair_endpoints"
    meta = dict(reader=json_hash(read(DOC/"export_mlp_4_2501.json")), code=sha(fixed_correction.__file__),
                script=sha(__file__), nfe=CALLS, warmup=2, repeats=2*len(CALLS), device=device,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                deterministic=True, batch_sizes=[1, 10], seed=98190, split=spec["splits"]["val"])
    if any(meta[k] != previous[k] for k in ("reader", "gpu", "seed", "batch_sizes", "split")):
        raise ValueError("Benchmark setup changed")
    paths.write_once(destination/"timing.json", meta)
    runs, summary = [], []
    for bs in meta["batch_sizes"]:
        x = torch.stack([dataset[i][0] for i in range(bs)]).to(device)
        noise = torch.randn(x.shape, generator=torch.Generator(device=device).manual_seed(meta["seed"]), device=device)

        def evaluate(method):
            if method == "direct":
                return model(x, noise)
            if method == "antithetic":
                return (model(x, noise)+model(x, -noise))*.5
            if method == "ddim":
                z = ((pur._reverse(feedback.initial(pur, x, noise))+1)*.5).clamp(0, 1)
            elif method == "guided":
                z = model.purify(x, noise, "B3")
            elif method in ("input", "endpoint", "pair_endpoint"):
                z = fixed_correction.correct_image(model, x, noise, source=method.removeprefix("pair_"),
                                                   second_noise=-noise if method == "pair_endpoint" else None)
            else:
                raise ValueError(method)
            return net(z)

        baseline = {}
        for method, expected in CALLS.items():
            events = []
            hook = pur.model.register_forward_hook(lambda *args: events.append(1))
            try:
                baseline[method] = evaluate(method)
                if len(events) != expected or not torch.isfinite(baseline[method]).all():
                    raise ValueError("Unexpected calls or score")
            finally:
                hook.remove()
            torch.testing.assert_close(evaluate(method), baseline[method], atol=0, rtol=0)
        methods = list(CALLS)
        for i in range(meta["repeats"]):
            first = i % len(methods)
            for method in methods[first:]+methods[:first]:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                output = evaluate(method)
                torch.cuda.synchronize(device)
                elapsed = (time.perf_counter()-start)*1000
                peak = torch.cuda.max_memory_allocated(device)/2**20
                torch.testing.assert_close(output, baseline[method], atol=0, rtol=0)
                runs.append(dict(batch=bs, method=method, repeat=i, nfe=CALLS[method],
                                 batch_ms=elapsed, per_image_ms=elapsed/bs, allocated_mib=peak))
        for method in methods:
            records = [r for r in runs if r["method"] == method and r["batch"] == bs]
            q1, median, q3 = statistics.quantiles([r["batch_ms"] for r in records], method="inclusive")
            summary.append(dict(batch=bs, method=method, repeats=len(records), nfe=CALLS[method],
                                median_ms=median, lower_quartile_ms=q1, upper_quartile_ms=q3,
                                median_per_image_ms=median/bs, max_allocated_mib=max(r["allocated_mib"] for r in records)))
            print(bs, method, round(median/bs, 2), "ms/image", flush=True)
    write_rows(destination/"timing.csv", summary)
    write_rows(destination/"timing_runs.csv", runs)


if __name__ == "__main__":
    main(sys.argv[1])
