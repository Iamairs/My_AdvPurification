"""区分从当前反向轨迹得到的细节和从同一原图直接加噪得到的细节。"""
from __future__ import annotations

from . import adaptive, consensus, moment_restore as m, sampler as s, texture_direction as d


def intermediate(chain, y, z, low, times):
    """返回走完两路 20 个 DDIM 时刻的末图和指定时刻的正负干净估计均值。"""
    schedule = s.Schedule(chain.process, 120)
    if not set(times).issubset(schedule.grid):
        raise ValueError("需要 120 档的合法 DDIM 时标")
    plus, minus = schedule.start(y, z), schedule.start(y, -z)
    anchors = low.correction, low.even-low.odd
    saved = {}
    for i,t in enumerate(schedule.grid):
        p = consensus.predict(chain, schedule, plus, i, anchors[0])
        q = consensus.predict(chain, schedule, minus, i, anchors[1])
        if t in times:
            saved[t] = .5+.25*(p+q)
        plus, minus = consensus.advance(schedule, plus, i, p), consensus.advance(schedule, minus, i, q)
    return (.5+.5*plus).clamp(0, 1), (.5+.5*minus).clamp(0, 1), saved


def restart(chain, y, z, low, t):
    """仅重新构造时标 t 的状态，使用与中间干净估计相同的参考和增益。"""
    schedule = s.Schedule(chain.process, 120)
    i = list(schedule.grid).index(t)
    a,b = schedule.ab[t]
    pos = consensus.predict(chain, schedule, a*(2*y-1)+b*z, i, low.correction)
    neg = consensus.predict(chain, schedule, a*(2*y-1)-b*z, i, low.even-low.odd)
    return .5+.25*(pos+neg)


def purify(chain, y, z, *, step, source, variance):
    if source not in ("path","restart","direct") or variance not in ("terminal","probe1"):
        raise ValueError("未知方向或方差来源")
    low = adaptive.observe(chain, y, z, 1)
    pos, neg, snapshots = intermediate(chain, y, z, low, [step])
    v = m.measure(pos, neg)
    ref = snapshots[step]
    if source == "restart":
        ref = restart(chain, y, z, low, step)
    elif source == "direct":
        ref = (y+adaptive.observe(chain, y, z, step).even).clamp(0, 1)
    var = v.var+v.lost if variance == "terminal" else m.moments((y+low.even).clamp(0, 1), 5)[1]
    return d.project(ref, v.mu, var)
