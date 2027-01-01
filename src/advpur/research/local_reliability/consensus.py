"""DDIM 前段共用同一干净估计，后段走正号轨迹。只用一个随机场。"""
from __future__ import annotations

from . import adaptive, sampler as s


def predict(chain, board, state, index, delta):
    t = board.grid[index]
    a, b = board.ab[t]
    gain = ((b/a)/board.sigma)**.5
    eps = chain.epsilon(state, t)-(2*a/b)*delta*gain
    inv, ratio = board.inv[t]
    return (inv*state-ratio*eps).clamp(-1., 1.)


def advance(board, state, index, clean):
    if index == len(board.grid)-1:
        return clean
    a, b = board.ab[board.grid[index]]
    ap, bp = board.ab[board.grid[index+1]]
    return ap*clean+bp*((state-a*clean)/b)


def finish(board, chain, state, delta, start):
    for i in range(start, len(board.grid)):
        estimate = predict(chain, board, state, i, delta)
        state = advance(board, state, i, estimate)
    return (.5+.5*state).clamp(0, 1)


def branches(chain, y, z, cuts, *, level=120, probe=None):
    """cut 为开始只计算正号的时标，-1 表示保留双路至最后一步。共享前段避免重复计算。"""
    board = s.Schedule(chain.process, level)
    cuts = set(cuts)
    if not cuts or cuts.difference([*board.grid, -1]):
        raise ValueError("分离时标不在当前时间表")
    probe = adaptive.observe(chain, y, z, 1) if probe is None else probe
    positive, negative = probe.correction, probe.even-probe.odd
    left, right = board.start(y, z), board.start(y, -z)
    out = {}
    for i, t in enumerate(board.grid):
        if t in cuts:
            out[t] = finish(board, chain, left, positive, i)
            if t == min(cuts):
                break
        common = .5*(predict(chain, board, left, i, positive)+predict(chain, board, right, i, negative))
        left, right = advance(board, left, i, common), advance(board, right, i, common)
    if -1 in cuts:
        out[-1] = (.5+.5*left).clamp(0, 1)
    return out


def paired_outputs(chain, y, z, probe=None, level=120):
    obs = adaptive.observe(chain, y, z, 1) if probe is None else probe
    board = s.Schedule(chain.process, level)
    pos = finish(board, chain, board.start(y, z), obs.correction, 0)
    neg = finish(board, chain, board.start(y, -z), obs.even-obs.odd, 0)
    return pos, neg
