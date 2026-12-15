"""Conservative bounds of the mathematical object, independent of the view.

Every non-None result encloses the complete supported domain. Incomplete
constraints and unsupported proofs return None; a display box is never used
as evidence that an object is bounded. The caller may add visual padding.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from .geometry_engine import (_XYZ, _expr, _inequalities, _linear_data,
                              _ellipsoid_domain, _axial_quadric_data, _interval)
from .spec import GeometryError


def enclosed_interval(expression, ranges):
    """Outward-rounded real enclosure, including intermediate operations.

    This is for *proofs* of extent, rather than a sampled estimate. Unknown
    functions, a possible pole, or an expression which may be complex give the
    whole real line. A caller must not turn that outcome into a finite bound.
    ``mpmath`` is already a runtime dependency of SymPy; its interval context
    rounds both ends at every operation and is independent of the scalar
    context's precision. No global precision settings are changed here.
    """
    from mpmath import iv
    from mpmath.libmp import round_ceiling, round_floor, to_float

    whole = iv.mpf([-np.inf, np.inf])
    memo = {}

    def evaluate(expr):
        if expr in memo:
            return memo[expr]
        if expr.is_Integer:
            value = iv.mpf(int(expr))
        elif expr.is_Rational or expr.is_Float:
            # Rational(Float) preserves its stored binary value, unlike str(),
            # which can round the decimal representation toward the interior.
            rational = sp.Rational(expr)
            value = iv.mpf(int(rational.p)) / int(rational.q)
        elif expr == sp.pi:
            value = iv.pi
        elif expr == sp.E:
            value = iv.e
        elif expr.is_Symbol:
            value = iv.mpf(ranges.get(expr, (-np.inf, np.inf)))
        else:
            values = [evaluate(arg) for arg in expr.args]
            if expr.is_Add:
                value = iv.mpf(0)
                for child in values:
                    value += child
            elif expr.is_Mul:
                value = iv.mpf(1)
                for child in values:
                    value *= child
            elif expr.is_Pow:
                value = values[0] ** values[1]
            elif expr.func == sp.Abs:
                value = abs(values[0])
            elif expr.func in (sp.Min, sp.Max):
                endpoints = [child._mpi_ for child in values]
                select = min if expr.func == sp.Min else max
                lower = select(to_float(pair[0], rnd=round_floor) for pair in endpoints)
                upper = select(to_float(pair[1], rnd=round_ceiling) for pair in endpoints)
                value = iv.mpf([lower, upper])
            elif expr.func in (sp.sin, sp.cos, sp.tan, sp.exp, sp.log):
                value = getattr(iv, expr.func.__name__)(values[0])
            elif expr.func == sp.atan:
                value = iv.atan2(values[0], iv.mpf(1))
            elif expr.func == sp.sinh:
                value = (iv.exp(values[0]) - iv.exp(-values[0])) / 2
            elif expr.func == sp.cosh:
                value = (iv.exp(values[0]) + iv.exp(-values[0])) / 2
            elif expr.func == sp.tanh:
                value = (iv.exp(2 * values[0]) - 1) / (iv.exp(2 * values[0]) + 1)
            else:
                value = whole
        # A fractional power/log of an interval crossing the real domain can
        # produce an interval complex number. It cannot prove a real extent.
        if not hasattr(value, '_mpi_'):
            value = whole
        memo[expr] = value
        return value

    try:
        value = evaluate(expression)
        # Directed conversion also covers subnormal endpoints and overflow;
        # converting to nearest then expanding every endpoint would turn an
        # exact zero into a negative number and lose valid sqrt-domain proofs.
        lo = to_float(value._mpi_[0], rnd=round_floor)
        hi = to_float(value._mpi_[1], rnd=round_ceiling)
        if np.isnan([lo, hi]).any() or lo > hi:
            return (-np.inf, np.inf)
        return lo, hi
    except (ArithmeticError, TypeError, ValueError, OverflowError):
        return (-np.inf, np.inf)


def _even_power_enclosure(inequalities):
    """Conservative projection from sums of positive shifted even powers."""
    from mpmath import iv
    limits={v:(-np.inf,np.inf) for v in _XYZ}
    for expr,_ in inequalities:
        try:
            poly=sp.Poly(expr,*_XYZ)
            if poly.total_degree()<4 or poly.total_degree()>16:
                continue
            if any(sum(p!=0 for p in powers)>1 for powers,_ in poly.terms()):
                continue
            offset=poly.coeff_monomial(1)
            template=[]
            axis=sp.Dummy('w',real=True)
            for i,v in enumerate(_XYZ):
                terms=sum(c*v**exponents[i] for exponents,c in poly.terms()
                          if exponents[i] and all(not p for j,p in enumerate(exponents) if j!=i))
                if not terms:
                    continue
                single=sp.Poly(terms,v)
                n=single.degree()
                a=single.LC()
                if n<2 or n%2 or a.is_positive is not True:
                    break
                center=-single.nth(n-1)/(n*a)
                translated=sp.Poly(sp.expand(single.as_expr().subs(v,axis+center)),axis)
                if any(sp.simplify(translated.nth(k))!=0 for k in range(1,n)):
                    break
                offset+=translated.nth(0)
                template.append((v,n,a,center))
            else:
                if not template or offset.is_negative is not True:
                    continue
                for v,n,a,center in template:
                    radius=(-offset/a)**sp.Rational(1,n)
                    low=enclosed_interval(center-radius,{})[0]
                    high=enclosed_interval(center+radius,{})[1]
                    l,h=limits[v]
                    if np.isfinite([low,high]).all():
                        limits[v]=(max(low,l),min(high,h))
        except (sp.PolynomialError,ValueError,TypeError,ArithmeticError):
            continue
    return limits


def coordinate_constraint_bounds(inequalities):
    """Prove coordinate extents from affine-coordinate inequality propagation.

    For ``a(other)*x + b(other) <= 0``, a strictly positive coefficient proves
    ``x <= max(-b/a)`` and a negative coefficient proves the corresponding
    lower bound. Each evaluation uses only previously proved coordinate
    intervals. Thus dependent limits can be resolved in any input order,
    while missing bounds, sign changes and cycles without an initial bound
    cannot acquire fictitious finite extents. Extra constraints only shrink
    the object and may safely be ignored by this enclosure proof.
    """
    ranges = _even_power_enclosure(inequalities)
    rules = []
    for expression, _ in inequalities:
        for symbol in _XYZ:
            coefficient = sp.diff(expression, symbol)
            if coefficient == 0 or symbol in coefficient.free_symbols:
                continue
            # Since the derivative is independent of this coordinate, its
            # zero-coordinate value is the affine remainder. Preserve the
            # other variables' factors: expanding (x-10)*(y-20) before interval
            # arithmetic would lose both translated intervals' tightness.
            remainder = expression.subs(symbol, 0)
            if symbol in remainder.free_symbols:
                continue
            rules.append((symbol, coefficient, remainder))
    # A finite number of necessary-bound contractions remains conservative;
    # a fixed-point proof or convergence guess is deliberately unnecessary.
    for _ in range(max(3, 2 * len(rules))):
        changed = False
        for symbol, coefficient, remainder in rules:
            a, b = enclosed_interval(coefficient, ranges)
            if not (a > 0 or b < 0):
                continue
            low, high = enclosed_interval(-remainder / coefficient, ranges)
            old_low, old_high = ranges[symbol]
            if a > 0:
                new_low, new_high = old_low, min(old_high, high)
            else:
                new_low, new_high = max(old_low, low), old_high
            if new_low > new_high:
                return None
            if new_low != old_low or new_high != old_high:
                ranges[symbol] = (new_low, new_high)
                changed = True
        if not changed:
            break
    return _pairs([ranges[s][0] for s in _XYZ], [ranges[s][1] for s in _XYZ])


def _axis_interval(center,axis,inequalities,radial_support=None):
    lo,hi=-np.inf,np.inf
    for expression,_ in inequalities:
        data=_linear_data(expression)
        if data is None:continue
        a,c=data;scale=float(np.linalg.norm(a))
        if scale<1e-14:continue
        slope=float(a@axis)
        if radial_support is None:
            if np.linalg.norm(a-slope*axis)>scale*1e-12:continue
            support=0.
        else:support=radial_support(a)
        if abs(slope)<scale*1e-12:continue
        # At height h, min(a.p+c)=slope*h+constant-support.
        # This necessary inequality gives a conservative projection interval.
        end=-(float(a@center+c)-support)/slope
        if slope>0:hi=min(hi,end)
        else:lo=max(lo,end)
    return lo,hi


def _paraboloid_interval(data,inequalities):
    lo,hi=0.,np.inf
    for e,_ in inequalities:
        linear=_linear_data(e)
        if linear is None:continue
        a,c=linear;slope=float(a@data['axis']);constant=float(a@data['center']+c)
        beta=float(np.sqrt(data['rate']*((a@data['e1'])**2/data['eigen'][0]+
                                        (a@data['e2'])**2/data['eigen'][1])))
        if slope>1e-14:
            discriminant=beta*beta-4*slope*constant
            if discriminant<0:return None
            root=(beta+np.sqrt(discriminant))/(2*slope)
            if root<0:return None
            hi=min(hi,root*root)
            lower=(beta-np.sqrt(discriminant))/(2*slope)
            if lower>0:lo=max(lo,lower*lower)
        elif slope<-1e-14 and constant>0:
            root=2*constant/(beta+np.sqrt(beta*beta-4*slope*constant))
            lo=max(lo,root*root)
        elif abs(slope)<=1e-14:
            if beta>1e-14 and constant>0:lo=max(lo,(constant/beta)**2)
            elif beta<=1e-14 and constant>0:return None
    return (lo,hi) if hi>=lo else None


def _cone_interval(data,inequalities):
    intervals=[]
    for sign in (1.,-1.):
        lo,hi=0.,np.inf
        for e,_ in inequalities:
            linear=_linear_data(e)
            if linear is None:continue
            a,c=linear
            support=np.sqrt(data['rate']*((a@data['e1'])**2/data['eigen'][0]+
                                          (a@data['e2'])**2/data['eigen'][1]))
            coefficient=sign*float(a@data['axis'])-support
            constant=float(a@data['center']+c)
            if coefficient>1e-14:hi=min(hi,-constant/coefficient)
            elif coefficient<-1e-14:lo=max(lo,-constant/coefficient)
            elif constant>0:hi=-1.;break
        if hi>=lo:
            intervals.append((lo,hi) if sign>0 else (-hi,-lo))
    if not intervals:return None
    return min(a for a,b in intervals),max(b for a,b in intervals)


def _pairs(lo,hi):
    lo=np.asarray(lo,dtype=float);hi=np.asarray(hi,dtype=float)
    if not np.isfinite([lo,hi]).all() or np.any(hi<lo):return None
    if np.max(np.abs([lo,hi]))>1e12:return None
    return tuple(float(v) for pair in zip(lo,hi) for v in pair)


def _sqrt_affine(expression):
    """Read ``sqrt(Q) - L <= 0`` as the equivalent pair ``Q <= L**2, 0 <= L``.

    Returns ``(quadratic, linear)`` or None when the shape is different.  The
    square root must be a bare ``sqrt(Q)`` term, so a scaled or nested radical
    is left to the unsupported path instead of an unsound rewrite.
    """
    square_root = None
    remaining = []
    for term in sp.Add.make_args(sp.expand(expression)):
        if term.is_Pow and term.exp == sp.Rational(1, 2):
            if square_root is not None:
                return None
            square_root = term
        else:
            remaining.append(term)
    if square_root is None:
        return None
    radicand, linear = square_root.args[0], -sp.Add(*remaining)
    try:
        if sp.Poly(radicand, *_XYZ).total_degree() != 2:
            return None
        if sp.Poly(linear, *_XYZ).total_degree() != 1:
            return None
    except sp.PolynomialError:
        return None
    return sp.expand(radicand-linear**2), linear


def _sqrt_cone_constraints(inequalities):
    """Expose a square-root cone as the polynomial constraints the proofs use.

    ``sqrt(Q) <= L`` is equivalent to ``Q <= L**2`` together with ``L >= 0``
    over the real domain of the original expression, so the enlarged pair can
    only widen a conservative enclosure, never shrink it.  The engine itself
    keeps rendering the original square-root expression.
    """
    result = []
    for expression, operator in inequalities:
        rewrite = _sqrt_affine(expression)
        if rewrite is None:
            result.append((expression, operator))
        else:
            quadratic, linear = rewrite
            result.append((quadratic, '<='))
            result.append((-linear, '<='))
    return result


def fit_geometry_bounds(spec):
    """Return a proved conservative (xmin,xmax,...) bound, or None.

    Supported proofs: finite parametric interval arithmetic; bounded linear
    halfspaces; affine-coordinate dependent limits; ellipsoid enclosure;
    elliptic cylinder/paraboloid/cone whose
    plane constraints give finite analytic projection intervals, in any spatial
    orientation. Sloping planes use the exact elliptic section support, rather
    than treating their axis intercept as a bound. Extra constraints only shrink
    these enclosures. This is a geometric extent, without padding.
    """
    try:
        # parse_problem proves the underlying solid extents before
        # changing its kind to a shell. Reuse that proof; otherwise an
        # all-planar shell misses the solid LP and inherits the last view.
        if spec.kind=='surface' and 'boundary_of_solid' in spec.metadata:
            bounds=tuple(float(v) for v in spec.metadata['boundary_of_solid'])
            if len(bounds)==6 and np.isfinite(bounds).all() and all(hi>lo for lo,hi in zip(bounds[::2],bounds[1::2])):
                return _pairs(bounds[::2],bounds[1::2])
            return None
        if 'union_bounds' in spec.metadata:
            bounds=tuple(float(v) for v in spec.metadata['union_bounds'])
            return _pairs(bounds[::2],bounds[1::2])
        inequalities=_sqrt_cone_constraints(_inequalities(spec))
        if spec.parametric:
            if not spec.parameter_ranges:return None
            ranges={sp.Symbol(k,real=True):tuple(v) for k,v in spec.parameter_ranges.items()}
            if any(not np.isfinite(v).all() or v[1]<v[0] for v in ranges.values()):return None
            if len(ranges)==1:
                from .compact_spiral import certify_log_spiral
                var,limits=next(iter(ranges.items()))
                exprs=[_expr(spec.parametric[str(s)],spec.parameters) for s in _XYZ]
                flags=spec.metadata.get("parameter_interval_open",{}).get(str(var))
                if spiral:=certify_log_spiral(exprs,var,limits,flags):
                    dx,dy,*_=spiral
                    return _pairs((-dx,-dy,0),(dx,dy,0))
            spans=[_interval(_expr(spec.parametric[str(s)],spec.parameters),ranges) for s in _XYZ]
            return _pairs([p[0] for p in spans],[p[1] for p in spans])
        # Only zero equations are invariant under a sign change. Flipping an
        # inequality would turn an exterior region into an interior enclosure.
        expression_sources=[(_expr(e,spec.parameters),True) for e in spec.equations]
        expression_sources.extend((e,False) for e,_ in inequalities)
        # A full ellipsoid bounds either its zero surface or its <= interior.
        for e,is_equation in expression_sources:
            domain=_ellipsoid_domain(e)
            if domain is None and is_equation:domain=_ellipsoid_domain(-e)
            if domain is not None:return tuple(float(v) for v in domain)
        if spec.kind=='solid' and inequalities and all(_linear_data(e) is not None for e,_ in inequalities):
            from scipy.optimize import linprog
            data=[_linear_data(e) for e,_ in inequalities]
            a=np.array([a for a,c in data]);b=-np.array([c for a,c in data]);values=[]
            for axis in range(3):
                objective=np.eye(3)[axis]
                low=linprog(objective,A_ub=a,b_ub=b,bounds=[(None,None)]*3,method='highs')
                high=linprog(-objective,A_ub=a,b_ub=b,bounds=[(None,None)]*3,method='highs')
                if not low.success or not high.success:return None
                values.append((low.fun,-high.fun))
            return _pairs([p[0] for p in values],[p[1] for p in values])
        if spec.kind == 'solid' and inequalities:
            coordinate_bounds = coordinate_constraint_bounds(inequalities)
            if coordinate_bounds is not None:
                return coordinate_bounds
        nonlinear=[(e,is_equation) for e,is_equation in expression_sources if _linear_data(e) is None]
        # Any single certified enclosing quadric plus the applicable planes
        # bounds the intersection, even if another quadric removes a hole.
        for expression,is_equation in nonlinear:
            try:
                extent=_quadratic_extent(expression,is_equation,inequalities)
            except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError,sp.PolynomialError,GeometryError):
                continue
            if extent is not None:return extent
        return None
    except (ValueError,TypeError,KeyError,ArithmeticError,np.linalg.LinAlgError,sp.PolynomialError,GeometryError):
        return None


def _quadratic_extent(expression,is_equation,inequalities):
    data=_axial_quadric_data(expression)
    if data is None and is_equation:data=_axial_quadric_data(-expression)
    if data is not None:
        center,axis=data['center'],data['axis']
        if data['kind']=='paraboloid':
            interval=_paraboloid_interval(data,inequalities)
            if interval is None:return None
            lo,hi=interval
            if not np.isfinite(hi) or hi<lo:return None
            radius2=data['rate']*hi
        else:
            interval=_cone_interval(data,inequalities)
            if interval is None:return None
            lo,hi=interval
            if not np.isfinite([lo,hi]).all() or hi<lo:return None
            radius2=data['rate']*max(abs(lo),abs(hi))**2
        radial=np.sqrt(radius2*(data['e1']**2/data['eigen'][0]+data['e2']**2/data['eigen'][1]))
        ends=np.vstack([center+lo*axis,center+hi*axis])
        return _pairs(ends.min(0)-radial,ends.max(0)+radial)
    # Elliptic cylinder: positive semidefinite rank two and no axial term.
    if sp.Poly(expression,*_XYZ).total_degree()!=2:return None
    q=np.array([[float(sp.diff(expression,a,b)/2) for b in _XYZ] for a in _XYZ])
    eigen,vectors=np.linalg.eigh(q);eps=max(np.max(np.abs(eigen)),1)*1e-10
    if abs(eigen[0])>eps or eigen[1]<=eps:return None
    axis=vectors[:,0]
    b=np.array([float(sp.diff(expression,s).subs(dict.fromkeys(_XYZ,0))) for s in _XYZ])
    if abs(b@axis)>eps:return None
    center=-sum((b@vectors[:,i])/(2*eigen[i])*vectors[:,i] for i in (1,2))
    value=float(expression.subs(dict(zip(_XYZ,center))))
    if value>=0:return None
    support=lambda a:np.sqrt(-value*((a@vectors[:,1])**2/eigen[1]+(a@vectors[:,2])**2/eigen[2]))
    lo,hi=_axis_interval(center,axis,inequalities,support)
    if not np.isfinite([lo,hi]).all() or hi<lo:return None
    radial=np.sqrt(-value*(vectors[:,1]**2/eigen[1]+vectors[:,2]**2/eigen[2]))
    ends=np.vstack([center+lo*axis,center+hi*axis])
    return _pairs(ends.min(0)-radial,ends.max(0)+radial)
