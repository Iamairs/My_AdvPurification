"""Accelerate deterministic evaluation, without changing floating point operations or batch size."""
from contextlib import nullcontext

import torch


class ExactReplay:
    """Capture a tensor-only evaluation function and require exact output on two invocations.

    Images to be attacked or differentiated must call the original module. This
    helper only speeds up fixed inputs in the evaluation loop.
    The original callable owns any weights or global tensors read by the graph.
    """

    def __init__(self, func, batch=10, context=nullcontext):
        self.func = func
        self.batch = batch
        self.context = context
        self.graph = None
        self.checks = 0
        self.calls = 0

    def _capture(self, args):
        self.inputs = tuple(v.clone(memory_format=torch.contiguous_format) for v in args)
        stream = torch.cuda.Stream(device=args[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), self.context() as owner:
            self.owner = owner
            for _ in range(3):
                self.func(*self.inputs)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self.func(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, *args):
        if torch.is_grad_enabled():
            raise ValueError("Use the differentiable module outside no_grad evaluation")
        if not args[0].is_cuda or not self.batch or len(args[0]) != self.batch:
            return self.func(*args)
        if self.graph is None:
            self._capture(args)
        if len(args) != len(self.inputs):
            raise ValueError("Unexpected number of inputs")
        for value, slot in zip(args, self.inputs):
            if value.shape != slot.shape or value.device != slot.device or value.dtype != slot.dtype:
                raise ValueError("Incompatible graph input")
            slot.copy_(value)
        self.graph.replay()
        if self.checks < 2:
            actual = self.func(*args)
            torch.testing.assert_close(self.outputs, actual, atol=0, rtol=0)
            self.checks += 1
        self.calls += 1
        return {k: v.clone() for k, v in self.outputs.items()}
