"""Tight, integer-checked reexamination of near-ties in a shared window bank."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linprog

from .templates import SCALE, GUARD
from .window_verify import close_pair

Q = 2**32


def bounds(raw, epsilon=8):
    """Cover both exact PNG and stored binary32 centers, in 1/Q gray units."""
    value = np.asarray(raw, dtype=np.float64)
    gray = np.rint(value*255)
    if (not np.isfinite(value).all() or value.ndim != 1 or value.min()<0 or value.max()>1
            or not np.array_equal(value, gray.astype(np.float32)/255)
            or not np.array_equal(value*Q, np.rint(value*Q)) or not 0<=epsilon<=255):
        raise ValueError("Expected a binary32 decoding of a gray chip")
    a, b = gray.astype(np.int64)*Q, (value*Q).astype(np.int64)*255
    small, large = np.minimum(a,b), np.maximum(a,b)
    wide = (np.maximum(0,small-epsilon*Q),np.minimum(255*Q,large+epsilon*Q))
    shared = (np.maximum(0,large-epsilon*Q),np.minimum(255*Q,small+epsilon*Q))
    return wide,shared


def refine(own, rival, wide, shared, start, limit=64):
    """LP proposes a solution only. Check a primal point or a dual mixture exactly."""
    lo,hi = wide
    a,b = shared
    if (own.dtype!=np.int64 or rival.dtype!=np.int64 or own.ndim!=2 or
            own.shape[1:]!=rival.shape or not 0<=start<len(own)
            or any(v.dtype!=np.int64 or v.shape!=rival.shape for v in (a,b,lo,hi))
            or lo.min()<0 or hi.max()>255*Q or not ((lo<=a)&(a<=b)&(b<=hi)).all()):
        raise ValueError("Invalid box or competition")
    l1 = max(int(np.abs(own).sum(1).max()),int(np.abs(rival).sum()))
    if len(rival)>10000 or 2*l1*255*Q>=2**63:
        raise ArithmeticError("Unsafe accumulation")
    # Conservative floating score error in exact numerator units.
    g = (len(rival)+2)*2**-52
    tol = math.ceil(2*l1*255*Q*g/(1-g))
    active = [int(start)]
    for _ in range(limit):
        diff = own[active]-rival
        # min over the common box of max_i (w_i - w_rival) . x
        objective = np.r_[np.zeros(len(lo)),1.]
        res = linprog(objective, A_ub=np.column_stack((diff,-np.ones(len(diff)))),
                      b_ub=np.zeros(len(diff)),bounds=[*zip(a/Q,b/Q),(None,None)],method="highs")
        if not res.success:
            break
        dual = np.maximum(-res.ineqlin.marginals,0)
        if not np.isfinite(dual).all() or dual.sum()<=0:
            break
        weights = np.rint(dual/dual.sum()*Q).astype(np.int64)
        weights[weights.argmax()] += Q-int(weights.sum())
        if weights.min()<0 or weights.sum()!=Q:
            raise ArithmeticError("Invalid rational dual")
        direction = weights @ diff
        # Arbitrary-precision accumulation, as the product is scaled by Q².
        gap = sum(int(d)*int(x) for d,x in zip(direction,np.where(direction>=0,lo,hi)))
        if gap>tol*Q:
            return "robust",gap/(Q**2*255*SCALE),len(active)
        point = np.clip(np.rint(res.x[:-1]*Q).astype(np.int64),a,b)
        raw = own @ point
        i = int(raw.argmax())
        attained = int(raw[i])-int(rival @ point)
        if attained < -tol:
            return "error",attained/(Q*255*SCALE),len(active)
        if i in active:
            break
        active.append(i)
    return "open",None,len(active)


def audit(raw, label, bank, labels, dist):
    wide,shared = bounds(raw)
    x = np.rint(raw.astype(np.float64)*255).astype(np.int64)
    score = bank @ x
    ids = np.flatnonzero(labels==label)
    win = ids[score[ids].argmax()]
    if score[win]!=score.max():
        raise ValueError("Cannot refine a clean error")
    threshold = math.ceil(GUARD*255*SCALE)
    lower = score[win]-score-8*dist[win].astype(np.int64)
    rivals = np.flatnonzero((labels!=label)&(lower<=threshold))
    own = bank[ids]
    lo,hi = np.maximum(x-8,0),np.minimum(x+8,255)
    records = []
    for i in rivals:
        start = (score[ids]-score[i]-8*dist[ids,i].astype(np.int64)).argmax()
        result,_,_ = close_pair(own,bank[i],start,lo,hi,threshold)
        if result=="error":
            raise ValueError("An unresolved case contained a previously recognized error")
        if result=="open":
            status,gap,n = refine(own,bank[i],wide,shared,start)
            records.append(dict(opponent=int(i),status=status,gap=gap,active=n))
    if not records:
        raise ValueError("No near-tie could be reproduced")
    outcomes = {v["status"] for v in records}
    return ("error" if "error" in outcomes else "open" if "open" in outcomes else "robust"),records
