"""Interleaved end-to-end inference measurements with shared noise. No disk I/O in timed region."""
import os
import statistics
import sys
import time

import torch

from common import DOC, begin, json_hash, paths, read, sha, write_rows
from export_reference import inference
from advpur.research.diffpure.reference_mechanism import feedback, conditioned

CALLS = dict(direct=1, antithetic=2, ddim=20, guided=21)
REPEATS = 12


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .12)
    model = inference(spec, "mlp_4_2501", device)
    pur, net = model.purifier, model.classifier
    dataset = paths.split(spec, "val")
    meta = dict(reader=json_hash(read(DOC/"export_mlp_4_2501.json")), code=sha(conditioned.__file__),
                script=sha(__file__), nfe=CALLS, warmup=2, repeats=REPEATS, device=device,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                deterministic=True, batch_sizes=[1, 10], seed=98190, split=spec["splits"]["val"])
    paths.write_once(DOC/"timing.json", meta)
    runs, summary = [], []
    for bs in meta["batch_sizes"]:
        x = torch.stack([dataset[i][0] for i in range(bs)]).to(device)
        noise = torch.randn(x.shape, generator=torch.Generator(device=device).manual_seed(meta["seed"]), device=device)
        def run(method):
            if method == "direct":
                return model(x, noise)
            if method == "antithetic":
                return (model(x, noise)+model(x, -noise))*.5
            if method == "ddim":
                z = ((pur._reverse(feedback.initial(pur, x, noise))+1)*.5).clamp(0, 1)
            elif method == "guided":
                z = model.purify(x, noise, "B3")
            else:
                raise ValueError(method)
            return net(z)
        baseline = {}
        for method, expected in CALLS.items():
            events = []
            hook = pur.model.register_forward_hook(lambda *args: events.append(1))
            try:
                baseline[method] = run(method)
                if len(events) != expected or not torch.isfinite(baseline[method]).all():
                    raise ValueError("Invalid inference execution")
            finally:
                hook.remove()
            torch.testing.assert_close(run(method), baseline[method], atol=0, rtol=0)
        methods = list(CALLS)
        for i in range(REPEATS):
            start_index = i % len(methods)
            for method in methods[start_index:]+methods[:start_index]:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                output = run(method)
                torch.cuda.synchronize(device)
                wall = (time.perf_counter()-start)*1000
                peak = torch.cuda.max_memory_allocated(device)/2**20
                torch.testing.assert_close(output, baseline[method], atol=0, rtol=0)
                runs.append(dict(batch=bs, method=method, repeat=i, nfe=CALLS[method],
                                 batch_ms=wall, per_image_ms=wall/bs, allocated_mib=peak))
        for method in methods:
            records = [r for r in runs if r["method"] == method and r["batch"] == bs]
            elapsed = [r["batch_ms"] for r in records]
            first, median, last = statistics.quantiles(elapsed, method="inclusive")
            row = dict(batch=bs, method=method, repeats=len(elapsed), nfe=CALLS[method],
                       median_ms=median, lower_quartile_ms=first, upper_quartile_ms=last,
                       median_per_image_ms=median/bs, max_allocated_mib=max(r["allocated_mib"] for r in records))
            print(row, flush=True)
            summary.append(row)
    write_rows(DOC/"timing.csv", summary)
    write_rows(DOC/"timing_runs.csv", runs)


if __name__ == "__main__":
    main(sys.argv[1])
