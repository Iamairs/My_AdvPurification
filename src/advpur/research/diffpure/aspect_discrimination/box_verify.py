"""Independent integer check of a max-linear template rule on a clipped display box.

A rival can be excluded by any convex combination of true-class templates whose
score is strictly larger everywhere. A concrete error requires *one* admissible
image on which that rival beats every true-class template. Float LP results only
propose mixtures; integer arithmetic decides which statement was established.
"""
from __future__ import annotations

import numpy as np

MIX = 2**18


def simplex(weights):
    """Round a proposed mixture to nonnegative integers summing to MIX."""
    values = np.maximum(np.asarray(weights,dtype=float),0.)
    if not np.isfinite(values).all() or not values.sum()>0:
        raise ValueError("Invalid mixture")
    x = values*(MIX/values.sum())
    ret = np.floor(x).astype(np.int64)
    ret[np.argsort(ret-x,kind="stable")[:MIX-int(ret.sum())]] += 1
    if (ret<0).any() or int(ret.sum())!=MIX:
        raise ArithmeticError("Invalid rational simplex")
    return ret


def integer_scores(chips,weights):
    """Independent CPU integer products and L1 distances, without floating BLAS."""
    if (chips.dtype!=np.int64 or weights.dtype!=np.int64 or chips.ndim!=2 or weights.ndim!=3
            or chips.shape[1]!=weights.shape[2] or chips.min()<0 or chips.max()>255
            or weights.shape[2]>10000 or np.abs(weights).max()>65536):
        raise ValueError("Invalid integer input")
    flat = weights.reshape(-1,weights.shape[-1])
    scores = np.einsum("id,jd->ij",chips,flat,dtype=np.int64,optimize=False)
    d = np.empty((len(flat),len(flat)),dtype=np.int64)
    for j,w in enumerate(flat):
        d[j] = np.abs(flat-w).sum(1)
    return scores,d


def pair_rows(scores,dist,y,bins,radius):
    mask = np.arange(scores.shape[1])//bins!=y
    margins = scores[:,~mask,None]-scores[:,None,mask]-radius*dist[~mask][:,mask]
    return margins.max(1),np.flatnonzero(mask)


def solve_rival(diff,lo,hi,guard,max_iter=90):
    """Return robust / error / open and a checked integer witness for one rival.

    Inputs to this routine are bounded by integer_scores. Convex combinations
    are scaled by MIX. All values used for decisions fit in signed 64 bits.
    """
    if (diff.dtype!=np.int64 or lo.dtype!=np.int64 or hi.dtype!=np.int64 or diff.ndim!=2
            or lo.shape!=hi.shape or lo.shape!=(diff.shape[1],) or not (hi>=lo).all()
            or lo.min()<0 or hi.max()>255 or diff.shape[1]>10000 or np.abs(diff).max()>131072
            or not 0<=guard<=100000000):
        raise ValueError("Invalid box")
    vertices = np.where(diff>=0,lo,hi)
    values = diff @ vertices.T
    lower = values.diagonal()
    i = int(lower.argmax())
    if lower[i]>guard:
        w = np.zeros(len(diff),dtype=np.int64)
        w[i] = MIX
        return "robust",0,w
    j = int(values.max(0).argmin())
    if values[:,j].max() < -guard:
        return "error",0,vertices[j]*MIX
    # Restrict the finite game to the current vertices; each LP selects a mixture.
    from scipy.optimize import linprog
    cols = [vertices[i],vertices[j]]
    for it in range(1,max_iter+1):
        V = np.stack(cols)
        payoffs = (diff @ V.T).astype(float)/1e6
        n,m = payoffs.shape
        sol = linprog(np.r_[np.zeros(n),-1.],
                      A_ub=np.column_stack((-payoffs.T,np.ones(m))),b_ub=np.zeros(m),
                      A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],
                      bounds=[(0,None)]*n+[(None,None)],method="highs")
        if not sol.success:
            break
        weight = simplex(sol.x[:-1])
        direction = weight @ diff
        vertex = np.where(direction>=0,lo,hi)
        if direction @ vertex>guard*MIX:
            return "robust",it,weight
        mix = simplex(-sol.ineqlin.marginals)
        point = mix @ V
        if (diff @ point).max() < -guard*MIX:
            return "error",it,point
        if any(np.array_equal(vertex,v) for v in cols):
            break
        cols.append(vertex)
    return "open",it,None


def verify_one(x,weights,y,rivals,lower,radius,guard):
    """Classify a chip conservatively. Never count an unresolved optimization as robust."""
    lo,hi = np.maximum(0,x-radius),np.minimum(255,x+radius)
    flat = weights.reshape(-1,len(x))
    own = weights[y]
    score = flat @ x
    if score.argmax()//len(own)!=y:
        return "clean_error",0,0,-1,x*MIX
    count,iters,unresolved = 0,0,False
    for i in lower.argsort():
        if lower[i]>guard:
            break
        j = int(rivals[i])
        if j//len(own)==y:
            raise ValueError("Same-class rival")
        diff = own-flat[j]
        status,n,proof = solve_rival(diff,lo,hi,guard)
        count += 1
        iters += n
        if status=="error":
            if ((proof<lo*MIX).any() or (proof>hi*MIX).any()
                    or (own @ proof).max()+guard*MIX >= flat[j] @ proof):
                raise ValueError("Invalid witness")
            return status,count,iters,j,proof
        if status=="robust":
            v = proof @ diff
            if (proof<0).any() or proof.sum()!=MIX or np.minimum(v*lo,v*hi).sum()<=guard*MIX:
                raise ValueError("Invalid lower certificate")
        else:
            unresolved = True
    return "open" if unresolved else "robust",count,iters,-1,None
