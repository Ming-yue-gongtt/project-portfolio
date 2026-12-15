"""An exact open-interval chart and certified finite rendering of its decaying tail."""
from __future__ import annotations
import math
import sympy as sp


def certify_log_spiral(exprs,symbol,span,opened):
    """Return a proof only for t cos(c log t+d), t sin(c log t+d), z=0."""
    if len(exprs)!=3 or exprs[2]!=0 or span[0]!=0 or not opened or opened[0] is not True:
        return None
    high=float(span[1])
    if not math.isfinite(high) or high<=0:
        return None
    x,y=[sp.cancel(exp/symbol) for exp in exprs[:2]]
    cosines=x.atoms(sp.cos);sines=y.atoms(sp.sin)
    if len(cosines)!=1 or len(sines)!=1:return None
    cos,=cosines;sin,=sines
    phase=cos.args[0]
    if sin.args[0]!=phase:return None
    amp=[sp.cancel(x/cos),sp.cancel(y/sin)]
    if any(a.free_symbols or a.is_real is not True or a.is_zero is not False for a in amp):
        return None
    log=sp.log(symbol);coef=phase.expand().coeff(log)
    shift=sp.simplify(phase-coef*log)
    if coef.free_symbols or shift.free_symbols or coef.is_real is not True or shift.is_real is not True or coef.is_zero is not False:
        return None
    A=[abs(float(a)) for a in amp];rate=abs(float(coef))
    if not all(math.isfinite(v) and v>0 for v in [*A,rate]):return None
    return A[0]*high,A[1]*high,rate,high
