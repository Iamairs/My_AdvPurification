"""Replay the static forward and backward without changing data, optimizer or EMA update order."""
from contextlib import contextmanager
import math
import time

import torch

from advpur.common.models.upstream import guided_package


@contextmanager
def cached_embedding(model, device):
    """The pinned legacy implementation copies CPU frequencies inside each call.

    Construct them once using the identical CPU expression. The replacement is
    scoped to warm-up and graph capture in this single-threaded training process.
    """
    module = guided_package()[0]
    saved = module.timestep_embedding
    width = model.backbone.model_channels
    half = width//2
    freq = torch.exp(-math.log(10000)*torch.arange(half, dtype=torch.float32)/half).to(device)
    def embedding(timesteps, dim, max_period=10000):
        if dim != width or max_period != 10000 or width % 2:
            raise ValueError("Unexpected timestep shape")
        angles = timesteps[:, None].float()*freq[None]
        return torch.cat([angles.cos(), angles.sin()], dim=1)
    times = torch.arange(1000, device=device)
    torch.testing.assert_close(saved(times, width), embedding(times, width), rtol=0, atol=0)
    try:
        module.timestep_embedding = embedding
        yield freq
    finally:
        module.timestep_embedding = saved


class Gradients:
    """Capture only the deterministic training objective and its gradients.

    Inputs are refreshed in place at every update. The graph records autograd
    with gradients set to None and owns the resulting gradient buffers. The
    optimizer, data sampling and EMA always stay outside of graph capture.
    """
    def __init__(self, objective, model, teacher, pack, weights, device, check):
        self.model = model
        self.parameters = tuple(model.parameters())
        self.inputs = tuple(v.clone() for v in pack)
        self.device = device
        self.objective, self.teacher, self.weights = objective, teacher, weights
        self.graph = torch.cuda.CUDAGraph()
        self.expected = [self._reference(batch) for batch in (pack, check)]
        self._capture()

    def _reference(self, batch):
        self.model.zero_grad(set_to_none=True)
        loss, stats = self.objective(self.model, self.teacher, batch, self.weights, amp=True)
        loss.backward()
        # A second live CUDA autograd graph would almost double the peak.
        return stats.cpu(), [None if p.grad is None else p.grad.detach().cpu() for p in self.parameters]

    def _backward(self):
        self.model.zero_grad(set_to_none=True)
        loss, stats = self.objective(self.model, self.teacher, self.inputs, self.weights, amp=True)
        loss.backward()
        return stats

    def _capture(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), cached_embedding(self.model, self.device) as freqs:
            self.freqs = freqs
            for _ in range(3):
                self._backward()
            self.model.zero_grad(set_to_none=True)
            stream.synchronize()
            torch.cuda.empty_cache()
            with torch.cuda.graph(self.graph, stream=stream):
                self.statistics = self._backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.buffers = tuple(p.grad for p in self.parameters)

    def backward(self, batch):
        for src, dst in zip(batch, self.inputs):
            if src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError("Unexpected dynamic shape or dtype")
            dst.copy_(src, non_blocking=True)
        self.graph.replay()
        return self.statistics

    def validate(self, batch):
        """Compare every parameter gradient, including unused heads, on another batch."""
        baseline, expected = self.expected.pop(0)
        replayed = self.backward(batch)
        torch.testing.assert_close(baseline, replayed.cpu(), rtol=0, atol=0)
        diffs = []
        for v, w in zip(expected, self.buffers):
            if (v is None) != (w is None):
                raise ValueError("Different gradient dependencies")
            if v is not None:
                diffs.append((v-w.detach().cpu()).abs().amax())
        maximum = float(torch.stack(diffs).amax())
        if maximum or not math.isfinite(maximum):
            raise ValueError(f"Different parameter gradients, maximum error={maximum}")
        return dict(tensors=len(diffs), max_abs=maximum)

    def profile(self, batch, repeats=12):
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(repeats):
            self.backward(batch)
        torch.cuda.synchronize()
        return round(1000*(time.monotonic()-started)/repeats, 4)
