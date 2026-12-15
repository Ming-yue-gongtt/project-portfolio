"""Explicit, offline coordinate/union formulas; no guessed geometry or code eval."""
from __future__ import annotations

import re

import sympy as sp

from .spec import GeometryError, GeometrySpec
from .math_parser import XYZ, _expression, _split, _bounds, normalize_math, parse_math

R, H, RHO, THETA, PHI = sp.symbols("r h rho theta phi", real=True)
X, Y, Z = XYZ
_COMPARISON = re.compile(r"(<=|>=|!=|=|<|>)")
_TURN = 2 * sp.pi


def _infix(a, operator, b):
    return f"({a}) {operator} ({b})"


def _safe_sign(a):
    if a.is_nonnegative is True:
        return 1
    if a.is_negative is True:
        return -1
    return 0


def _radial_comparison(a, operator, b, radius, square):
    """Square only comparisons of two known nonnegative quantities."""
    if b == radius and a != radius:
        a, b = b, a
        operator = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}[operator]
    if a != radius or radius in b.free_symbols or _safe_sign(b) != 1:
        return None
    if b == 0 and operator == ">=":
        return ""
    return _infix(square, operator, b**2)


def _angle_limits(name, clauses, *, polar=False):
    if not clauses:
        return (sp.S.Zero, sp.pi if polar else _TURN)
    constraints = [c for c in clauses if c not in (True, sp.true)]
    if any(c in (False, sp.false) for c in constraints):
        raise GeometryError(f"{name} 的角度区间为空。")
    try:
        interval = sp.reduce_inequalities(constraints, name).as_set()
    except (ValueError, TypeError, NotImplementedError) as exc:
        raise GeometryError(f"{name} 的角度请使用两个明确的常量端点。") from exc
    if not isinstance(interval, sp.Interval) or not (interval.start.is_finite and interval.end.is_finite):
        raise GeometryError(f"{name} 必须给出一段非空有限角区间，例如 0<={name}<=pi/2。")
    lo, hi = interval.start, interval.end
    length = sp.simplify(hi-lo)
    if polar and (lo < 0 or hi > sp.pi):
        raise GeometryError("球坐标极角 phi 从 +z 轴量起，只能在 0 到 pi 之间。")
    if not polar and (abs(float(lo)) > 10000 or abs(float(hi)) > 10000 or (length-_TURN).is_positive):
        raise GeometryError("方位角跨度不能超过 2*pi，端点请用合理范围内的弧度。")
    return (lo, hi)


def _sector(lo, hi, p, q):
    """Angle is measured from p toward q; split reflex sectors using min."""
    length = sp.simplify(hi-lo)
    if sp.simplify(length-_TURN) == 0:
        return []
    a = sp.expand(sp.sin(lo)*p-sp.cos(lo)*q)
    b = sp.expand(sp.cos(hi)*q-sp.sin(hi)*p)
    if (length-sp.pi).is_positive:
        return [_infix(sp.Min(a,b), "<=", 0)]
    return [_infix(a, "<=", 0), _infix(b, "<=", 0)]


def transverse_frame(point, direction):
    """An exact right-handed frame, with a documented phase-zero direction."""
    vector = sp.Matrix(direction)
    axis = vector / sp.sqrt(vector.dot(vector))
    named = [sp.Matrix((1,0,0)),sp.Matrix((0,1,0)),sp.Matrix((0,0,1))]
    # Coordinate axes use cyclic (x,y), (y,z), (z,x) transverse bases.
    if sum(d != 0 for d in direction) == 1:
        seed = named[(next(i for i,d in enumerate(direction) if d != 0)+1)%3]
    else:
        seed = min(named,key=lambda basis: abs(float(axis.dot(basis))))
    first = seed-axis*axis.dot(seed)
    first /= sp.sqrt(first.dot(first))
    second = axis.cross(first)
    relative=sp.Matrix(XYZ)-sp.Matrix(point)
    height=sp.expand(axis.dot(relative))
    # Cross-product norm is an exact sum of squares, even on oblique axes.
    cross=relative.cross(vector)
    radial_sq=sum(t*t for t in cross)/vector.dot(vector)
    return height,radial_sq,sp.expand(first.dot(relative)),sp.expand(second.dot(relative))


def translate_coordinates(body, *, radial=R, radial_sq=None, height=None, phase=None, spherical=False, parameters=None):
    if spherical:
        body=_coordinate_aliases(body,spherical=True)
        radial_sq = X*X+Y*Y+Z*Z
        phases = (X,Y)
        allowed = {RHO,THETA,PHI}
    else:
        assert radial_sq is not None and phase is not None and height is not None
        phases = phase
        allowed = {R,THETA,height[0]}
    parameter_symbols={sp.Symbol(name,real=True) for name in (parameters or {})
                       if isinstance(name,str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,30}",name)}
    parameter_symbols-=allowed|set(XYZ)
    subs={radial:sp.sqrt(radial_sq)}
    if not spherical:
        subs[height[0]]=height[1]
    angle,polar,rows,guards,denoms=[],[],[],[],[]
    if len(_split(body))>48:
        raise GeometryError("坐标约束过多，请简化表达式。")
    for clause in _split(body):
        pieces=_COMPARISON.split(clause)
        if len(pieces)<3 or len(pieces)%2!=1 or "!=" in pieces:
            raise GeometryError("坐标公式需要明确的等式或不等式。")
        values=[_expression(pieces[i],denoms,guards) for i in range(0,len(pieces),2)]
        for i,operator in enumerate(pieces[1::2]):
            a,b=values[i:i+2]
            symbols=a.free_symbols|b.free_symbols
            # A common spherical integral has a translated sphere for its
            # radial upper bound: rho <= k*cos(phi) is rho^2 <= k*z.
            # Multiply by rho only for this cap form; arbitrary angle-dependent
            # ranges are not silently approximated. The origin is its closure.
            if spherical and PHI in symbols and radial in symbols:
                a1, op1, b1 = a, operator, b
                if b1==radial and a1!=radial:
                    a1,b1=b1,a1
                    op1={">":"<",">=":"<=","<":">","<=":">=","=":"="}[op1]
                trig=sp.cos(PHI)
                coefficient=b1.coeff(trig)
                if (a1==radial and op1 in ("<","<=") and coefficient!=0
                        and coefficient.free_symbols <= parameter_symbols
                        and b1==coefficient*trig):
                    rows.append(_infix(radial_sq,op1,coefficient*Z))
                    continue
            if symbols-allowed-parameter_symbols:
                names="、".join(sorted(map(str,symbols-allowed-parameter_symbols)))
                raise GeometryError(f"此坐标系下存在未支持的变量：{names}。")
            if THETA in symbols or PHI in symbols:
                variable=THETA if THETA in symbols else PHI
                if symbols!={variable} or operator=="=":
                    raise GeometryError("角度只支持与其它坐标无关的常量区间，不支持角度等式。")
                if a!=variable and b!=variable:
                    raise GeometryError("角度区间请直接写成 0<=theta<=pi/2 这样的上下限。")
                target=angle if variable==THETA else polar
                target.append({"<":sp.Lt,"<=":sp.Le,">":sp.Gt,">=":sp.Ge}[operator](a,b))
                continue
            squared=_radial_comparison(a,operator,b,radial,radial_sq)
            if squared is not None:
                if squared: rows.append(squared)
            else:
                rows.append(_infix(a.xreplace(subs),operator,b.xreplace(subs)))
    guards.extend((-d*d,"<") for d in denoms)
    for expression,operator in guards:
        if expression.free_symbols-allowed-parameter_symbols:
            raise GeometryError("坐标公式的原始定义域包含未支持的变量。")
        if expression.free_symbols & {THETA,PHI}:
            raise GeometryError("角度表达式不能引入变量分母或额外函数定义域。")
        if expression.is_negative if operator=="<" else expression.is_nonpositive:
            continue
        rows.append(_infix(expression.xreplace(subs),operator,0))
    if not rows:
        raise GeometryError("缺少径向或轴向公式；只给角度不能确定所需几何对象。")
    lo,hi=_angle_limits(THETA,angle)
    rows.extend(_sector(lo,hi,*phases))
    if spherical:
        a,b=_angle_limits(PHI,polar,polar=True)
        if a!=0: rows.append(_infix(Z-sp.cos(a)*sp.sqrt(radial_sq),"<=",0))
        if b!=sp.pi: rows.append(_infix(sp.cos(b)*sp.sqrt(radial_sq)-Z,"<=",0))
    return ";".join(rows), (str(lo),str(hi))


def _coordinate_aliases(text, *, spherical=False):
    text=text.replace("θ","theta").replace("ϑ","theta").replace("φ","phi").replace("ϕ","phi").replace("ρ","rho")
    text=re.sub(r"\\(theta|phi|varphi|rho)\b",lambda m:"phi" if m[1]=="varphi" else m[1],text)
    return re.sub(r"\br\b","rho",text) if spherical else text


def _integral_math_token(value):
    # TeX permits ordinary trigonometric operators next to single-symbol
    # arguments. Insert explicit application before generic TeX cleanup can
    # concatenate a\cos\phi into a single parameter name.
    arg=r"(?:\\(?:theta|varphi|phi|rho|pi)(?![A-Za-z])|[xyzrθϑφϕρπ])"
    token=rf"\\(sin|cos|tan)(?![A-Za-z])\s*(?:\{{\s*({arg})\s*\}}|\(\s*({arg})\s*\)|({arg}))(?![A-Za-z])"
    return re.sub(token,lambda m:f" {m[1]}({next(v for v in m.groups()[1:] if v is not None)})",value)


def parse_iterated_integral(text, parameters=None, display_bounds=None):
    """Recover the region from the three definite bounds, not the integrand."""
    from .math_parser import _brace
    raw=text.strip()
    header=re.match(r"^(三重积分|直角坐标|柱坐标|球坐标)(?:公式)?\s*[:：]\s*",raw)
    coordinate=header[1] if header and header[1] in ("柱坐标","球坐标") else None
    if header:raw=raw[header.end():]
    wrappers=(("\\[","\\]"),("\\(","\\)"),("$$","$$"),("$","$"))
    for left,right in wrappers:
        if raw.startswith(left) and raw.endswith(right) and len(raw)>len(left)+len(right):
            raw=raw[len(left):-len(right)].strip()
            break
    raw=re.sub(r"^\\displaystyle\s*","",raw)
    if not re.match(r"^\\int(?=\s|_|\^|\\limits)",raw):
        return None
    if len(raw)>16000:
        raise GeometryError("积分表达式过长，请先简化。")
    raw=raw.replace(r"\limits","")
    # Normalize differential styling without rewriting arbitrary integrands.
    raw=raw.replace(r"\mathrm{d}","d").replace(r"\operatorname{d}","d")
    raw=re.sub(r"\\(?:,|;|!|:| |quad\b|qquad\b)"," ",raw)
    int_here=r"\s*\\int(?=\s|_|\^)"
    if coordinate=="柱坐标":
        names=("theta","r","z")
    elif coordinate=="球坐标":
        names=("theta","phi","rho")
    else:
        names=("x","y","z")
    aliases="theta|varphi|phi|rho|θ|ϑ|φ|ϕ|ρ|[xyzr]" if coordinate else "[xyz]"
    diff=rf"d\s*(?:\\)?({aliases})"
    temp=[]
    at=0
    while len(temp)<4:
        match=re.match(int_here,raw[at:])
        if not match:break
        at+=match.end()
        pair={}
        for _ in range(2):
            leading=re.match(r"\s*([_^])\s*",raw[at:])
            if not leading or leading[1] in pair:
                raise GeometryError("迭代积分的每层必须有清楚的上下限，如 \\int_{0}^{1}。")
            at+=leading.end()
            if raw[at:at+1]=="{":
                value,at=_brace(raw,at)
            else:
                token=re.match(r"(?:\\(?:pi|theta|phi|varphi|rho)(?![A-Za-z])|[0-9a-zπθφρ])",raw[at:])
                if not token or re.match(r"[A-Za-z0-9.πθφρ]",raw[at+token.end():]):
                    raise GeometryError("多字符积分限请放入花括号，例如 \\int_{0}^{10}。")
                value=token[0]
                at+=token.end()
            pair[leading[1]]=_coordinate_aliases(normalize_math(_integral_math_token(value)),spherical=coordinate=="球坐标")
        before_inner=re.match(rf"\s*{diff}(?={int_here})",raw[at:])
        if before_inner:
            at+=before_inner.end()
        temp.append((pair["_"],pair["^"],before_inner[1] if before_inner else None))
    if len(temp)!=3:
        raise GeometryError("这里需要三层带有限上下限的积分才能确定三维体域；二重积分还需要另给高度或曲面。")
    rest=raw[at:]
    if r"\int" in rest or r"\iint" in rest or r"\iiint" in rest:
        raise GeometryError("检测到嵌入或额外的积分，不能可靠区分积分次序。")
    needed=sum(prefix is None for _,_,prefix in temp)
    if needed<1:
        raise GeometryError("积分缺少内层微分。")
    match=re.search(r"(?<![A-Za-z_])"+r"\s*".join([diff]*needed)+r"\s*$",rest)
    message="积分须明确写出三个不同的微分，变量与坐标系一致。"
    if not match:
        raise GeometryError(message)
    ending=iter(reversed(match.groups()))
    order=[_coordinate_aliases(name.replace("varphi","phi"),spherical=coordinate=="球坐标")
           for name in (prefix if prefix is not None else next(ending) for _,_,prefix in temp)]
    if set(order)!=set(names):
        raise GeometryError(message)
    part=[]
    for i,(var,(lo,hi,_)) in enumerate(zip(order,temp)):
        for endpoint in (lo,hi):
            expression=_expression(endpoint)
            if ({str(s) for s in expression.free_symbols} & set(names)) - set(order[:i]):
                raise GeometryError(f"{var} 的上下限只能依赖外层积分变量，不能依赖自己或内层变量。")
        part.append(f"({lo}) <= {var} <= ({hi})")
    constraints=";".join(part)
    spec=(parse_extended_formula(coordinate+":"+constraints,parameters,display_bounds) if coordinate
          else parse_math(constraints,parameters,display_bounds))
    if spec.kind!="solid":
        raise GeometryError("这些积分上下限没有形成可生成的三维体域。")
    spec.title="迭代积分区域"
    spec.original=text
    spec.metadata.update({"interpretation_mode":"iterated_integral_bounds","integration_order":order,
                          "integrand_ignored":bool(rest[:match.start()].strip()),"automatic_kind":spec.kind})
    spec.explanation="从外到内按 "+"、".join(order)+" 读取积分上下限；被积函数不参与边界。\n"+spec.explanation
    spec.warnings.append("若上下限颠倒或区域为空，不会把带符号积分误画成有体积的区域。")
    return spec


def _box_certificate(expressions):
    """Prove the branch is exactly a closed axis-parallel box."""
    lower={};upper={}
    for expr in expressions:
        if len(expr.free_symbols)!=1: return None
        axis=next(iter(expr.free_symbols))
        if axis not in XYZ: return None
        scale=sp.diff(expr,axis)
        if scale.free_symbols or scale.is_zero is not False: return None
        endpoint=sp.expand(axis-expr/scale)
        if endpoint.free_symbols or endpoint.is_real is not True: return None
        if scale.is_positive is True: upper[axis]=sp.Min(endpoint,upper.get(axis,endpoint))
        elif scale.is_negative is True: lower[axis]=sp.Max(endpoint,lower.get(axis,endpoint))
        else: return None
    if set(lower)!=set(XYZ) or set(upper)!=set(XYZ):return None
    return tuple((lower[s],upper[s]) for s in XYZ)


def _combine_boxes(boxes):
    """Merge only exact box unions; do not weld edge-/point-only contacts."""
    if not all(box is not None for box in boxes):return None
    def contains(a,b):
        return all((l2-l1).is_nonnegative is True and (h1-h2).is_nonnegative is True
                   for (l1,h1),(l2,h2) in zip(a,b))
    def intersection(a,b):
        return [sp.simplify(sp.Min(hi, hj)-sp.Max(lo, lj))
                for (lo,hi),(lj,hj) in zip(a,b)]
    def merge(a,b):
        if contains(a,b):return a
        if contains(b,a):return b
        differing=[i for i,(q,r) in enumerate(zip(a,b)) if q!=r]
        if len(differing)!=1:return None
        axis=differing[0]
        if intersection(a,b)[axis].is_nonnegative is not True:return None
        return tuple((sp.Min(a[i][0],b[i][0]),sp.Max(a[i][1],b[i][1]))
                      if i==axis else a[i] for i in range(len(a)))
    while len(boxes)>1:
        replacement=None
        for i in range(len(boxes)):
            for j in range(i+1,len(boxes)):
                combined=merge(boxes[i],boxes[j])
                if combined is not None:
                    replacement=(i,j,combined)
                    break
            if replacement is not None:break
        if replacement is None:break
        i,j,combined=replacement
        boxes=[box for k,box in enumerate(boxes) if k not in (i,j)]+[combined]
    if len(boxes)==2:
        gaps=intersection(*boxes)
        if all(gap.is_nonnegative is True for gap in gaps) and sum(gap.is_zero is True for gap in gaps)>=2:
            raise GeometryError("\u4e24\u4e2a\u5b9e\u4f53\u53ea\u5728\u8fb9\u6216\u70b9\u76f8\u63a5\uff0c\u4e0d\u80fd\u4f5c\u4e3a\u4e00\u4e2a\u8fb9\u754c\u6d41\u5f62\u7684\u5b9e\u4f53\uff1b\u8bf7\u5206\u522b\u7ed8\u5236\u3002")
    return boxes[0] if len(boxes)==1 else None


def parse_extended_formula(text, parameters=None, display_bounds=None):
    integral=parse_iterated_integral(text,parameters,display_bounds)
    if integral is not None:
        return integral
    trimmed=text.strip()
    prefix=re.match(r"^(柱坐标|球坐标)(?:公式)?\s*[:：]",trimmed)
    has_set_operator=bool(re.search(r"\|\||∪|\s+差集\s+",trimmed))
    if prefix and not has_set_operator:
        body=normalize_math(trimmed[prefix.end():])
        body=body.replace("θ","theta").replace("ϑ","theta").replace("φ","phi").replace("ϕ","phi").replace("ρ","rho")
        body=re.sub(r"\\(theta|phi|varphi|rho)\b",lambda m:"phi" if m[1]=="varphi" else m[1],body)
        spherical=prefix[1]=="球坐标"
        if spherical:
            translated,angle=translate_coordinates(body,radial=RHO,spherical=True,parameters=parameters)
        else:
            translated,angle=translate_coordinates(body,radial_sq=X*X+Y*Y,height=(Z,Z),phase=(X,Y),parameters=parameters)
        spec=parse_math(translated,parameters,display_bounds)
        spec.original=text
        spec.metadata.update({"interpretation_mode":"coordinate_formula","coordinate_system":prefix[1],
                              "angle_radians":angle,"automatic_kind":spec.kind})
        spec.warnings.append("角度使用弧度；方位角从 +x 朝 +y，球坐标极角从 +z 量起。")
        return spec
    if not has_set_operator:
        return None
    # Explicit top-level branches only. Semicolons within each branch mean AND.
    difference=bool(re.search(r"\s+差集\s+",trimmed))
    if difference and re.search(r"\|\||∪",trimmed):
        raise GeometryError("请先分别处理并集和差集；暂不猜测混合运算的优先级。")
    branches=re.split(r"\s+差集\s+" if difference else r"\|\||∪",trimmed)
    if difference and len(branches)!=2:
        raise GeometryError("差集格式为：区域 A 差集 区域 B。")
    if not 2<=len(branches)<=6 or any(not b.strip() for b in branches):
        raise GeometryError("请给出 2 至 6 个非空区域，使用 || 或 ∪ 分隔。")
    from .geometry_engine import _inequalities
    from .view_bounds import fit_geometry_bounds
    fields,extents,boxes=[],[],[]
    for branch in branches:
        part=parse_extended_formula(branch.strip(),parameters,display_bounds)
        if part is None:part=parse_math(branch.strip(),parameters,display_bounds)
        if part.kind!="solid" or any(" < " in s for s in part.inequalities):
            raise GeometryError("并集的各部分应为明确的三维闭区域，请用 <= 或 >= 表示。")
        parts=[e for e,_ in _inequalities(part)]
        if len(parts)>12:
            raise GeometryError("并集的单个区域约束过多，请简化。")
        fields.append(sp.Max(*parts))
        boxes.append(None if part.parameters else _box_certificate(parts))
        extents.append(fit_geometry_bounds(part))
    if not difference:
        box=_combine_boxes(boxes)
        if box is not None:
            bounds=";".join(f"({lo}) <= {axis} <= ({hi})" for axis,(lo,hi) in zip(XYZ,box))
            spec=parse_math(bounds,parameters,display_bounds)
            spec.original=text
            spec.metadata.update({"interpretation_mode":"region_union","union_branch_count":len(branches),
                                  "exact_box_union":True})
            spec.explanation="相邻或相交的轴对齐长方体恰好合并为一个长方体，拼接的内部面不显示。"+"\n"+spec.explanation
            return spec
    if difference:
        equivalent=fields[0]==fields[1]
        if not equivalent and all(f.is_polynomial(*XYZ) for f in fields):
            ratio=sp.cancel(fields[0]/fields[1])
            equivalent=not ratio.free_symbols and ratio.is_positive is True
        if equivalent:
            raise GeometryError("差集为空：两个输入定义相同区域。")
    field=sp.Max(fields[0],-fields[1]) if difference else sp.Min(*fields)
    formula=f"({field}) <= 0"
    spec=GeometrySpec("solid",title="区域差集" if difference else "区域并集",original=text,normalized=trimmed,
                      inequalities=[formula],display_bounds=_bounds(display_bounds),
                      parameters={k:float(v) for k,v in (parameters or {}).items()},
                      explanation=("保留 A 位于 B 外部的部分，并显示真实挖空内壁；网格画的是差集的闭包。" if difference else
                                   "每个分支内的约束须同时成立；属于任一分支的点都属于并集。网格不保留分支之间的内部面。"))
    spec.metadata.update({"interpretation_mode":"region_union","auto_bounds":display_bounds is None,
                          "union_branch_count":len(branches),"geometry_dimension":3})
    if (difference and extents[0] is not None) or (not difference and all(extents)):
        spec.metadata["union_bounds"]=list(extents[0]) if difference else [(min if i%2==0 else max)(v[i] for v in extents) for i in range(6)]
        spec.bounded=True
    spec.warnings.append("集合运算的边界采用数值网格；细小间隔、相切或重合接缝需要核对。")
    return spec
