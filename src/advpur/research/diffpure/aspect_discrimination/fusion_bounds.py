"""Bound a max-linear classifier plus any probability vector weighted by 0.1."""
from __future__ import annotations

import math
import numpy as np

from . import box_verify as box
from .templates import GUARD, SCALE

AMPLITUDE = .1
OFFSET = SCALE//2
FIXED = 51
THRESHOLD = math.ceil(GUARD*255*SCALE)


def compare(x, own, rivals, lower, direction, epsilon=8):
    """Decide whether every rival stays below the true score plus direction*0.1.

    An extra coordinate is fixed at 51 grey levels. Its coefficient ±1/2 contributes
    exactly ±0.1 and introduces no extra freedom for the perturbation.
    """
    if (direction not in (-1,1) or x.dtype!=np.int64 or x.ndim!=1
            or x.min()<0 or x.max()>255 or not 0<=epsilon<=255
            or own.ndim!=2 or rivals.ndim!=2 or own.shape[1]!=len(x) or rivals.shape[1]!=len(x)
            or own.dtype!=np.int64 or rivals.dtype!=np.int64 or len(lower)!=len(rivals)
            or lower.dtype!=np.int64 or OFFSET*FIXED!=AMPLITUDE*255*SCALE):
        raise ValueError("Invalid shifted box")
    lo = np.r_[np.maximum(0,x-epsilon),FIXED]
    hi = np.r_[np.minimum(255,x+epsilon),FIXED]
    unresolved = False
    for j in np.argsort(lower):
        if int(lower[j])+direction*FIXED*OFFSET>THRESHOLD:
            break
        diff = np.column_stack((own-rivals[j],np.full(len(own),direction*OFFSET,dtype=np.int64)))
        status,_,proof = box.solve_rival(diff,lo,hi,THRESHOLD)
        if status=="error":
            if (proof<lo*box.MIX).any() or (proof>hi*box.MIX).any() or (diff @ proof).max()>=-THRESHOLD*box.MIX:
                raise ValueError("Invalid upper bound witness")
            return status,proof[:-1],int(j)
        if status=="robust":
            v = proof @ diff
            if proof.min()<0 or proof.sum()!=box.MIX or np.minimum(v*lo,v*hi).sum()<=THRESHOLD*box.MIX:
                raise ValueError("Invalid lower bound witness")
        else:
            unresolved = True
    return ("open" if unresolved else "robust"),None,None
