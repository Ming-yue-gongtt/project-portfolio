"""Proved rectangular graph domains, independent of a viewer's crop box.

Recognition here is algebraic: two finite coordinate intervals form the base,
and every remaining inequality is a lower or upper bound on one coordinate.
Competing bounds must have a proved ordering. No sampled sign test is used to
decide which mathematical region a graph represents.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class GraphDomain:
    height_axis: int
    base_axes: tuple[int, int]
    base_ranges: tuple[tuple[float, float], tuple[float, float]]
    base_exact_ranges: tuple[tuple[sp.Expr, sp.Expr], tuple[sp.Expr, sp.Expr]]
    base_constraint_indices: tuple[tuple[int, int], tuple[int, int]]
    lower: sp.Expr
    upper: sp.Expr
    lower_index: int
    upper_index: int
    mathematical_bounds: tuple[float, ...]
    base_mapping: tuple[sp.Expr,sp.Expr] | None = None
    collapsed_outer_rims: tuple[int,...] = ()
    isolated_pinch: tuple[sp.Expr,sp.Expr] | None = None


def _exact_floats(expr):
    # Treat each supplied floating constant as its exact stored binary value;
    # polynomial certificates then contain no tolerance-based sign decisions.
    return expr.xreplace({value: sp.Rational(value) for value in expr.atoms(sp.Float)})


def _bernstein_sign(expression, symbols, ranges):
    """Return (nonnegative, positive_interior) using exact coefficients.

    Nonnegative Bernstein coefficients enclose the polynomial on the closed
    unit square. Every basis function is strictly positive in its interior,
    so one positive coefficient also proves strictly positive thickness there.
    In particular, an interior pinch is never accepted as a regular solid.
    """
    u, v = sp.symbols('_graph_u _graph_v', real=True)
    replacements = {s: _exact_floats(lo)+( _exact_floats(hi)-_exact_floats(lo))*t
                    for s, (lo, hi), t in zip(symbols, ranges, (u, v))}
    try:
        polynomial = sp.Poly(_exact_floats(expression).subs(replacements), u, v)
    except (sp.PolynomialError, TypeError, ValueError):
        return False, False
    degrees = polynomial.degree_list()
    if any(degree is sp.S.NegativeInfinity for degree in degrees):
        return True, False
    n, m = map(int, degrees)
    if n > 12 or m > 12 or (n+1)*(m+1) > 100:
        return False, False
    coefficients = polynomial.as_dict()
    positive = False
    for k in range(n+1):
        for l in range(m+1):
            value = sp.Add(*(coefficient*sp.Rational(math.comb(k, i), math.comb(n, i))*
                            sp.Rational(math.comb(l, j), math.comb(m, j))
                            for (i, j), coefficient in coefficients.items() if i <= k and j <= l))
            value = sp.simplify(value)
            if value.is_nonnegative is not True:
                return False, False
            positive |= value.is_positive is True
    return True, positive


def _ordered(expression, symbols, exact_ranges, *, strict_interior=False):
    expression = sp.factor(expression)
    if expression.is_nonnegative is True and not expression.free_symbols:
        return expression.is_positive is True if strict_interior else True
    nonnegative, positive = _bernstein_sign(expression, symbols, exact_ranges)
    if nonnegative:
        return positive if strict_interior else True
    # Products/powers often have transparent certificates even when their
    # expanded polynomial has mixed Bernstein coefficients.
    if expression.is_Mul:
        return all(_ordered(arg, symbols, exact_ranges, strict_interior=strict_interior)
                   for arg in expression.args)
    if expression.is_Add:
        return (all(_ordered(arg, symbols, exact_ranges) for arg in expression.args) and
                (not strict_interior or any(_ordered(arg, symbols, exact_ranges, strict_interior=True)
                                           for arg in expression.args)))
    if expression.is_Pow and expression.exp.is_positive is True:
        return _ordered(expression.base, symbols, exact_ranges, strict_interior=strict_interior)
    if expression.func == sp.Abs:
        return (_ordered(expression.args[0], symbols, exact_ranges, strict_interior=strict_interior) or
                _ordered(-expression.args[0], symbols, exact_ranges, strict_interior=strict_interior))
    # A strictly positive interval is sufficient for arbitrary continuous
    # functions. Outward intervals are shared with the bounds proof module.
    try:
        from .view_bounds import enclosed_interval
        ranges = {symbol: (enclosed_interval(lo, {})[0], enclosed_interval(hi, {})[1])
                  for symbol, (lo, hi) in zip(symbols, exact_ranges)}
        interval = enclosed_interval(expression, ranges)
        return interval[0] > 0
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def _isolated_positive_quadratic_zero(expression,symbols,ranges):
    """Certify exact nonnegative thickness with just one interior contact."""
    exact=_exact_floats(sp.expand(expression))
    try:
        if not exact.is_polynomial(*symbols) or sp.Poly(exact,*symbols).total_degree()!=2:
            return None
        h=sp.hessian(exact,symbols)
        if h[0,0].is_positive is not True or h.det().is_positive is not True:
            return None
        zero=dict.fromkeys(symbols,0)
        gradient=sp.Matrix([sp.diff(exact,v).subs(zero) for v in symbols])
        contact=tuple(-h.inv()*gradient)
        if sp.simplify(exact.subs(dict(zip(symbols,contact)),simultaneous=True))!=0:
            return None
        if not all((v-lo).is_positive is True and (hi-v).is_positive is True
                   for v,(lo,hi) in zip(contact,ranges)):
            return None
        return contact
    except (ValueError,TypeError,ArithmeticError,sp.PolynomialError):
        return None


def describe_graph_domain(inequalities):
    """Return a supported, proved graph domain or None without changing input.

    Inequality expressions follow the engine contract ``expression <= 0``.
    Unsupported dependent base domains, switching bounds, discontinuities,
    unbounded domains and unproved or pinched thickness retain the general
    implicit fallback instead of silently changing the represented region.
    """
    from .geometry_engine import _XYZ
    from .view_bounds import enclosed_interval

    for height_axis in (2, 1, 0):
        height = _XYZ[height_axis]
        axes = tuple(i for i in range(3) if i != height_axis)
        symbols = tuple(_XYZ[i] for i in axes)
        coordinate = {s: {'lower': [], 'upper': []} for s in symbols}
        lower, upper = [], []
        supported = True
        for index, (expression, _) in enumerate(inequalities):
            if height in expression.free_symbols:
                coefficient = sp.diff(expression, height)
                if coefficient.free_symbols or coefficient.is_real is False or coefficient == 0:
                    supported = False
                    break
                try:
                    number = float(coefficient)
                    if not math.isfinite(number) or number == 0:
                        supported = False
                        break
                except (TypeError, ValueError, OverflowError):
                    supported = False
                    break
                residual = sp.expand(expression-coefficient*height)
                if height in residual.free_symbols or residual.free_symbols-set(symbols):
                    supported = False
                    break
                graph = sp.factor(-residual/coefficient)
                (upper if number > 0 else lower).append((graph, index))
            else:
                active = expression.free_symbols
                if len(active) != 1 or not active <= set(symbols):
                    supported = False
                    break
                variable = next(iter(active))
                coefficient = sp.diff(expression, variable)
                residual = sp.expand(expression-coefficient*variable)
                if coefficient.free_symbols or residual.free_symbols or coefficient == 0:
                    supported = False
                    break
                try:
                    number = float(coefficient)
                    bound = sp.simplify(-residual/coefficient)
                    if not math.isfinite(number) or not math.isfinite(float(bound)):
                        supported = False
                        break
                except (TypeError, ValueError, OverflowError):
                    supported = False
                    break
                coordinate[variable]['upper' if number > 0 else 'lower'].append((bound, index))
        if not supported or not lower or not upper:
            continue
        exact_ranges, base_indices = [], []
        for variable in symbols:
            options = coordinate[variable]
            if not options['lower'] or not options['upper']:
                supported = False
                break
            lows = [candidate for candidate in options['lower'] if all(
                sp.simplify(candidate[0]-other[0]).is_nonnegative is True for other in options['lower'])]
            highs = [candidate for candidate in options['upper'] if all(
                sp.simplify(other[0]-candidate[0]).is_nonnegative is True for other in options['upper'])]
            if not lows or not highs:
                supported = False
                break
            lo, hi = lows[0], highs[0]
            if sp.simplify(hi[0]-lo[0]).is_positive is not True:
                supported = False
                break
            exact_ranges.append((lo[0], hi[0]))
            base_indices.append((lo[1], hi[1]))
        if not supported:
            continue
        lows = [candidate for candidate in lower
                if all(_ordered(candidate[0]-other[0], symbols, exact_ranges) for other in lower)]
        highs = [candidate for candidate in upper
                 if all(_ordered(other[0]-candidate[0], symbols, exact_ranges) for other in upper)]
        if not lows or not highs:
            continue
        low, low_index = lows[0]
        high, high_index = highs[0]
        pinch=None
        if not _ordered(high-low, symbols, exact_ranges, strict_interior=True):
            pinch=_isolated_positive_quadratic_zero(high-low,symbols,exact_ranges)
            if pinch is None:continue
        ranges = {s: (float(lo), float(hi)) for s, (lo, hi) in zip(symbols, exact_ranges)}
        enclosures = {s: (enclosed_interval(lo, {})[0], enclosed_interval(hi, {})[1])
                      for s, (lo, hi) in zip(symbols, exact_ranges)}
        # Independently prove both graphs continuous and finite, even when
        # their difference has canceled a common singular term.
        low_interval, high_interval = enclosed_interval(low, enclosures), enclosed_interval(high, enclosures)
        if not np.isfinite([*low_interval, *high_interval]).all():
            continue
        bounds = [0.]*6
        for axis, interval in zip(axes, enclosures.values()):
            bounds[2*axis:2*axis+2] = interval
        bounds[2*height_axis:2*height_axis+2] = (low_interval[0], high_interval[1])
        if max(map(abs, bounds)) > 1e12 or bounds[2*height_axis+1] <= bounds[2*height_axis]:
            continue
        return GraphDomain(height_axis, axes, tuple(ranges.values()), tuple(exact_ranges),
                           tuple(base_indices), low, high, low_index, high_index, tuple(bounds), isolated_pinch=pinch)
    return None


def describe_wedge_graph(inequalities):
    """Prove a graph above a triangle/trapezoid with affine base boundaries."""
    from .geometry_engine import _XYZ
    from .view_bounds import enclosed_interval

    unit=((sp.S.Zero,sp.S.One),)*2
    for h in (2,1,0):
        height=_XYZ[h]
        for outer in (i for i in range(3) if i!=h):
            inner=3-h-outer
            a,b=_XYZ[outer],_XYZ[inner]
            outer_bounds,inner_bounds,height_bounds=({}, {}, {})
            valid=True
            for index,(expression,_) in enumerate(inequalities):
                axis, group=(height,height_bounds) if height in expression.free_symbols else (
                    (b,inner_bounds) if b in expression.free_symbols else (a,outer_bounds))
                coefficient=sp.diff(expression,axis)
                sign=coefficient.is_positive
                if coefficient.free_symbols or (sign is not True and coefficient.is_negative is not True):
                    valid=False;break
                if sign in group:
                    valid=False;break
                bound=sp.expand(-(expression-coefficient*axis)/coefficient)
                allowed=({a,b} if axis==height else ({a} if axis==b else set()))
                if bound.free_symbols-allowed or not bound.is_polynomial(*_XYZ):
                    valid=False;break
                if axis==b and sp.Poly(bound,a).total_degree()>1:
                    valid=False;break
                group[sign]=(bound,index)
            if not valid or len(inner_bounds)!=2 or len(height_bounds)!=2 or not outer_bounds:
                continue
            left,left_id=inner_bounds[False]
            right,right_id=inner_bounds[True]
            span=sp.expand(right-left)
            slope=sp.diff(span,a)
            limits=dict(outer_bounds)
            if slope.is_positive is True or slope.is_negative is True:
                meets=sp.cancel(a-span/slope)
                needed=slope.is_negative is True
                current=limits.get(needed)
                if current is None or ((current[0]-meets) * (1 if needed else -1)).is_positive is True:
                    limits[needed]=(meets,-1)
            if len(limits)!=2:
                continue
            a0,left_outer_id=limits[False]
            a1,right_outer_id=limits[True]
            if (a1-a0).is_positive is not True:
                continue
            widths=tuple(sp.simplify(span.subs(a,v)) for v in (a0,a1))
            if any(value.is_nonnegative is not True for value in widths) or not any(
                value.is_positive is True for value in widths):
                continue
            x=sp.expand(a0+(a1-a0)*a)
            y=sp.expand(left.subs(a,x)+span.subs(a,x)*b)
            mapping={a:x,b:y}
            bottom,bottom_id=height_bounds[False]
            top,top_id=height_bounds[True]
            lo=sp.expand(bottom.subs(mapping,simultaneous=True))
            hi=sp.expand(top.subs(mapping,simultaneous=True))
            valid,positive=_bernstein_sign(hi-lo,(a,b),unit)
            if not (valid and positive):
                continue
            ranges={a:(0.,1.),b:(0.,1.)}
            try:
                xlo,xhi=enclosed_interval(x,ranges)
                ylo,yhi=enclosed_interval(y,ranges)
                zlo,zhi=enclosed_interval(lo,ranges)[0],enclosed_interval(hi,ranges)[1]
            except (TypeError,ValueError,OverflowError):
                continue
            vals=np.array((xlo,xhi,ylo,yhi,zlo,zhi))
            if not np.isfinite(vals).all() or max(map(abs,vals))>1e12 or zhi<=zlo:
                continue
            bounds=[0.]*6
            for j,pair in zip((outer,inner,h),vals.reshape(3,2)):
                bounds[2*j:2*j+2]=pair
            return GraphDomain(h,(outer,inner),tuple(ranges.values()),unit,
                               ((left_outer_id,right_outer_id),(left_id,right_id)),
                               lo,hi,bottom_id,top_id,tuple(bounds), (x,y),
                               tuple(i for i,width in enumerate(widths) if width==0))
    return None
