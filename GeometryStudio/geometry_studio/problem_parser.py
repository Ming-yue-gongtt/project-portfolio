"""Conservative interpretation of explicit geometry problem statements.

This is a finite, audited grammar, not an unrestricted Chinese word-problem
solver.  Recognition stays verbatim; every inferred region carries evidence.
Unclear statements raise GeometryError instead of picking a candidate.
"""
from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp

from .math_parser import XYZ, _explain, _expression, normalize_math, parse_math
from .spec import GeometryError, GeometrySpec, MissingParameterValues

NORMAL_SUFFIX = re.compile(r"(?:[;；]|\r?\n)\s*法向\s*[:：]\s*([xyz])\s*([+-])\s*$")
RADIAL_NORMAL_SUFFIX = re.compile(r"(?:[;；]|\r?\n)\s*法向\s*[:：]\s*(外|内)\s*$")
BOUNDARY_PREFIX = re.compile(r"^\s*边界曲面\s*[:：]\s*")
_COORDS = dict(zip('xyz', XYZ))
_FORMULA_BLOCK = re.compile(r'[A-Za-z0-9_+\-*/().=<>\t ]+')
_SOLID_INTENT = re.compile(r'(?:围成|围住|封闭|构成)[的了所\s]*(?:立体|实体|区域|空间)')
_SOLUTION = re.compile(r'(?:^|\n|[。.!！,，;；])\s*(?:解答?|证明|答案)\s*[:：]', re.M)
_PROSE = (
    '旋转曲面', '所围成', '围成', '围住', '封闭', '旋转', '转动', '曲线', '直线', '母线', '曲面',
    '坐标平面', '坐标轴', '平面', '立体', '实体', '区域', '空间', '一周', '一圈',
    '形成', '生成', '构成', '而成', '之间', '截取', '截得', '范围', '限定', '限制',
    '其中', '方程', '如下所示', '如下', '给出', '满足', '分别', '两个', '两', '各',
    '参数', '已知', '计算', '求出', '求', '体积', '的', '是', '由', '与', '和', '及',
    '在', '绕', '轴', '而', '所', '为', '将', '把', '以', '个', '周', '度', '内侧',
)


def _check_prose(text: str) -> None:
    # Reject extra natural-language qualifiers instead of silently forgetting
    # e.g. "只取一半" or an unrecognised length/angle requirement.
    chinese = ''.join(re.findall(r'[\u3400-\u9fff]+', text))
    for token in sorted(_PROSE, key=len, reverse=True):
        chinese = chinese.replace(token, '')
    if chinese:
        raise GeometryError('题干含当前有限规则未覆盖的文字条件（'+chinese[:28]+'）；请裁剪到区域描述或手动输入完整边界。')


def _statement(text: str) -> tuple[str, dict[str, Any]]:
    # Keep recognition output untouched elsewhere. Only this interpretation
    # copy discards a clearly labelled solution; no formula content is guessed.
    display_text = re.sub(r'\\(?:text|mathrm|mathbf|mathsf)\{([^{}]*)\}', r'\1', text)
    marker = _SOLUTION.search(display_text)
    full_stem = display_text[:marker.start()] if marker else display_text
    stem = full_stem
    if re.search(r'\b(?:[Ii])\s*=|\\(?:iiint|iint|int)', stem):
        starts = list(re.finditer(r'其中', stem))
        if len(starts) != 1:
            raise GeometryError('题图含积分或多个题干，不能可靠分离几何区域；请保留“其中”后的区域描述或手动输入边界。')
        stem = stem[starts[0].end():]
    if re.search(r'\\(?:iiint|iint|int)', stem):
        raise GeometryError('几何题干仍含积分，不能将积分式当作边界；请裁剪题干或输入区域公式。')
    # TeX literal braces are a presentation of cases, not arithmetic groups.
    clean = stem.replace(r'\left\{', '').replace(r'\right\}', '').replace(r'\{', '').replace(r'\}', '')
    clean = clean.replace(r'\right.', '').replace(r'\left.', '')
    normalized = normalize_math(clean)
    return normalized, {'problem_statement': stem.strip(), 'labelled_solution_ignored': bool(marker),
                        'integrand_ignored': stem != full_stem}


def _relations(text: str) -> tuple[list[tuple[sp.Expr, str]], list[tuple[sp.Expr, str]]]:
    result = []
    denominators, domains = [], []
    for match in _FORMULA_BLOCK.finditer(text):
        part = match[0].strip().rstrip('.')
        if '=' not in part and '<' not in part and '>' not in part:
            continue
        if re.search(r'[<>]', part) or part.count('=') != 1:
            raise GeometryError('自然题意中的母线和平面须为明确等式；不等式请直接输入完整区域公式。')
        lhs, rhs = part.split('=')
        if not lhs.strip() or not rhs.strip():
            raise GeometryError('题干中的等式不完整，请修正识别结果。')
        result.append((sp.expand(_expression(lhs, denominators, domains)-
                                 _expression(rhs, denominators, domains)), part))
    if not result:
        raise GeometryError('未找到明确母线方程，请修正识别结果或输入规范公式。')
    domains.extend((-d*d, '<') for d in denominators)
    return result, list(dict.fromkeys(domains))


def _profile_domain_guards(domains, zero_coordinate, radial_coordinate, roots,
                           axis, limits, values):
    """Prove original function domains on the entire claimed mother curve.

    A closed solid cannot be inferred after a square root/logarithm or a
    cancelled denominator silently removes part of its mother curve. Retain
    the proved guards in editable formulas so changing a parameter keeps them.
    Proof is deliberately limited to decidable one-variable inequalities.
    """
    guards = []
    for expression, operator in domains:
        branches = roots if radial_coordinate in expression.free_symbols else [sp.Integer(0)]
        for root in branches:
            guard = sp.simplify(expression.subs({zero_coordinate: 0, radial_coordinate: root}, simultaneous=True))
            if (guard.is_negative if operator == '<' else guard.is_nonpositive):
                continue
            numeric = sp.simplify(guard.subs(values))
            if numeric.free_symbols - {axis}:
                raise GeometryError('母线的原始函数定义域含未赋值参数，不能推断完整旋转体。')
            valid = numeric.is_negative if operator == '<' else numeric.is_nonpositive
            if valid is not True and limits is not None:
                lo, hi = (sp.simplify(value.subs(values)) for value in limits)
                invalid = numeric >= 0 if operator == '<' else numeric > 0
                try:
                    counterexamples = sp.reduce_inequalities([axis >= lo, axis <= hi, invalid], axis)
                    valid = counterexamples is sp.false
                except (ValueError, TypeError, NotImplementedError, sp.PolynomialError):
                    valid = False
            if valid is not True:
                raise GeometryError('不能证明原始母线在完整范围内满足分母、根式或函数定义域；请核对条件或手动输入完整区域公式。')
            guards.append((guard, operator))
    return list(dict.fromkeys(guards))


def _numeric_parameters(relations: list[tuple[sp.Expr, str]], parameters: dict | None):
    # Reuse the original parser's parameter validation instead of accepting
    # names/NaNs here. Inline assignments are handled by that same parser.
    assignments, geometry = [], []
    seen = set()
    for residual, source in relations:
        left, right = source.split('=')
        if re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', left.strip()) and left.strip() not in 'xyztuv':
            name = left.strip()
            if name in seen:
                raise GeometryError(f'参数 {name} 在题干中出现多次赋值，请消除歧义。')
            seen.add(name)
            assignments.append(source)
        else:
            geometry.append((residual, source))
    probe = parse_math(';'.join(assignments+['x=0']), parameters=parameters)
    values = {sp.Symbol(k, real=True): sp.Rational(str(v)) for k, v in probe.parameters.items()}
    derived = probe.metadata.get('derived_parameters', {})
    for _ in range(len(derived)+1):
        for key, value in derived.items():
            candidate = _expression(value).subs(values)
            if not candidate.free_symbols:
                values[sp.Symbol(key, real=True)] = candidate
    return assignments, geometry, values


def _plane(residual: sp.Expr):
    present = residual.free_symbols.intersection(XYZ)
    if len(present) != 1:
        return None
    coordinate = next(iter(present))
    try:
        polynomial = sp.Poly(residual, coordinate)
    except sp.PolynomialError:
        return None
    if polynomial.degree() != 1:
        return None
    return coordinate, sp.simplify(-polynomial.nth(0)/polynomial.nth(1))


def _radius_extrema(radius_squared: sp.Expr, axis: sp.Symbol, lower: sp.Expr,
                    upper: sp.Expr, values: dict) -> tuple[float, float, float]:
    value = sp.simplify(radius_squared.subs(values))
    if value.free_symbols - {axis}:
        raise GeometryError('母线含未赋值参数，请先提供所有参数的数值。')
    try:
        polynomial = sp.Poly(value, axis)
    except sp.PolynomialError as exc:
        raise GeometryError('当前自然题意规则只接受可证明半径平方为二次多项式的母线。') from exc
    if polynomial.degree() > 2:
        raise GeometryError('当前自然题意规则只接受直线或二次母线，请手动输入其它曲面的区域公式。')
    lo_expr, hi_expr = sp.simplify(lower.subs(values)), sp.simplify(upper.subs(values))
    if lo_expr.free_symbols or hi_expr.free_symbols:
        raise GeometryError('截平面位置含未赋值参数。')
    lo, hi = float(lo_expr), float(hi_expr)
    if not all(math.isfinite(v) for v in (lo, hi)) or not lo < hi:
        raise GeometryError('两个截平面必须不同，并给出有限非零高度。')
    critical = []
    if polynomial.degree() > 0:
        for root in sp.solve(sp.diff(value, axis), axis):
            if root.is_real and lo < float(root) < hi:
                critical.append(root)
    samples = [sp.simplify(value.subs(axis, h)) for h in (lo_expr, hi_expr, *critical)]
    if any(v.is_real is not True or v.is_finite is not True for v in samples):
        raise GeometryError('给定范围内的旋转半径不是有限实数。')
    # Exact symbolic signs avoid treating a tiny negative value as zero.
    if any(v.is_negative is True for v in samples) or any(v <= 0 for v in samples[2:]):
        raise GeometryError('给定两平面间存在无实旋转半径或内部退化，不能确定唯一完整封闭体；请核对边界。')
    maximum = max(float(v) for v in samples)
    if maximum <= 0:
        raise GeometryError('母线与两平面未围成具有体积的区域。')
    return lo, hi, maximum


def parse_problem(text: str, parameters: dict | None = None,
                  display_bounds: tuple | None = None) -> GeometrySpec:
    """Parse formulas, or uniquely specified axis-aligned rotation problems.

    Supported natural grammar: explicit x/y/z rotation axis, a profile in a
    coordinate plane through that axis, a straight/quadratic profile with a
    unique radius, and (for a solid) exactly two perpendicular cutting planes
    plus an explicit enclosing-solid intent. Equations alone retain their
    original equality/inequality semantics via ``parse_math``.
    """
    # Validate size/emptiness even before looking for natural-language cues.
    if not isinstance(text, str) or not text.strip() or len(text) > 16000:
        return parse_math(text, parameters=parameters, display_bounds=display_bounds)
    if shell:=BOUNDARY_PREFIX.match(text):
        core=text[shell.end():]
        omit=re.search(r"(?:;|；|\n)\s*缺面\s*[:：]\s*([xyz])([+-])\s*$",core)
        if omit:
            core=core[:omit.start()]
        if BOUNDARY_PREFIX.match(core) or "法向" in core:
            raise GeometryError("边界曲面的区域条件中不能嵌套曲面标注。")
        spec=parse_problem(core,parameters=parameters,display_bounds=display_bounds)
        if spec.kind!="solid" or spec.equations or spec.parametric or not spec.inequalities:
            raise GeometryError("边界曲面需要一个能确定的有限立体不等式。")
        if any(re.search(r"(?<![<>])(?:<(?![=])|>(?![=]))",v) for v in spec.inequalities):
            raise GeometryError("请先用闭不等式明确边界曲面的立体范围。")
        from .view_bounds import fit_geometry_bounds
        bounds=fit_geometry_bounds(spec)
        if bounds is None or not all(math.isfinite(v) for v in bounds):
            raise GeometryError("不能证明立体有界，不能把显示范围当成边界曲面。")
        spec.metadata["boundary_of_solid"]=[float(v) for v in bounds]
        if omit:
            from .region_formula import _box_certificate
            from .geometry_engine import _inequalities
            box=_box_certificate([e for e,_ in _inequalities(spec)])
            if box is None:
                raise GeometryError("缺面标注仅用于一个由六个坐标平面围成的长方体。")
            dim="xyz".index(omit[1])
            level=box[dim][1 if omit[2]=='+' else 0]
            spec.metadata["missing_box_face"]=(dim,float(level))
        spec.metadata["geometry_dimension"]=2
        spec.metadata["automatic_kind"]="surface"
        spec.kind="surface"
        spec.title="边界曲面"
        spec.bounded=True
        spec.original=text
        spec.normalized="边界曲面: "+spec.normalized+(f"; 缺面:{omit[1]}{omit[2]}" if omit else "")
        if omit:
            spec.explanation="仅删除题目明确指定的一个外平面，其余五个面保留朝外的法向。 "+spec.explanation
        else:
            spec.explanation="只生成这些不等式所围立体的真实边界，包括真实端盖，不把显示框当端盖。 "+spec.explanation
        return spec
    if radial:=RADIAL_NORMAL_SUFFIX.search(text):
        core=text[:radial.start()]
        if "法向" in core:
            raise GeometryError("仅能指定一个曲面法向约定。")
        spec=parse_problem(core,parameters=parameters,display_bounds=display_bounds)
        if spec.kind!="surface" or len(spec.equations)!=1 or spec.parametric:
            raise GeometryError("内外侧法向仅支持一个确定中心的椭球类曲面。")
        field=_expression(spec.equations[0])
        replace={a:sp.Rational(str(spec.parameters[str(a)])) for a in field.free_symbols if str(a) in spec.parameters}
        field=sp.expand(field.subs(replace))
        if field.free_symbols!=set(XYZ) or not field.is_polynomial(*XYZ) or sp.Poly(field,*XYZ).total_degree()!=2:
            raise GeometryError("内外侧法向需要有界的椭球面等式。")
        h=sp.hessian(field,XYZ)
        if h.is_negative_definite is True:
            h,field=-h,-field
        if h.is_positive_definite is not True:
            raise GeometryError("无法证明该曲面是有界的椭球面。")
        zero=dict.fromkeys(XYZ,0)
        center=-h.inv()*sp.Matrix([sp.diff(field,s).subs(zero) for s in XYZ])
        if sp.simplify(field.subs(dict(zip(XYZ,center)))).is_negative is not True:
            raise GeometryError("曲面没有可定向的非空内部。")
        spec.metadata["radial_normal"]={"center":[float(a) for a in center],"sign":1 if radial[1]=="外" else -1}
        spec.original=text
        spec.normalized+=f"; 法向:{radial[1]}"
        spec.explanation+=f" 网格法向相对于闭合椭球指向{radial[1]}侧。"
        return spec
    if orient:=NORMAL_SUFFIX.search(text):
        core=text[:orient.start()]
        if "法向" in core:
            raise GeometryError("仅能指定一个曲面法向约定。")
        spec=parse_problem(core,parameters=parameters,display_bounds=display_bounds)
        if spec.kind not in ("surface","plane") or len(spec.equations)!=1 or spec.parametric:
            raise GeometryError("法向标注仅适用于单个平面或图形曲面。")
        axis,sign=orient.groups()
        coord=_COORDS[axis]
        derivative=sp.diff(_expression(spec.equations[0]),coord)
        if derivative.free_symbols or derivative.is_real is not True or derivative.is_zero is not False:
            # The parser can square a printed radical graph, adding a branch
            # inequality. Use its original explicit single-coordinate graph
            # as a proof; the other branch is still excluded by parse_math.
            from .math_parser import _split
            declared=[c for c in _split(normalize_math(core))
                      if re.fullmatch(r'[^=<>]+=[^=<>]+',c)]
            if len(declared)!=1:
                raise GeometryError("无法在整张曲面上证明法向分量不变号。")
            p,q=declared[0].split('=')
            if p.strip()==axis:
                graph=_expression(q)
            elif q.strip()==axis:
                graph=_expression(p)
            else:
                raise GeometryError("无法在整张曲面上证明法向分量不变号。")
            if coord in graph.free_symbols:
                raise GeometryError("无法在整张曲面上证明法向分量不变号。")
        spec.metadata["directed_normal"]=(axis,sign)
        spec.original=text
        spec.normalized+=f"; 法向:{axis}{sign}"
        spec.explanation+=f" 网格法向的 {axis} 分量保持为{'正' if sign=='+' else '负'}。"
        return spec
    from .region_formula import parse_extended_formula
    extended=parse_extended_formula(text,parameters,display_bounds)
    if extended is not None:
        return extended
    has_rotation_prose = bool(re.search(r'(?:绕|旋转|转动)', text))
    # Preserve the existing strict grammar in full, including rotation about an
    # arbitrary numerical axis, before considering any natural-language rule.
    try:
        spec = parse_math(text, parameters=parameters, display_bounds=display_bounds)
    except GeometryError:
        explicit=bool(re.match(r"^\s*绕(?:[xyz]轴|轴\s*\[[^\n]*\])\s*旋转\s*[:：]",text))
        if not has_rotation_prose or explicit:
            raise
    else:
        spec.metadata.update({'interpretation_mode': 'formula', 'automatic_kind': spec.kind})
        return spec
    statement, evidence = _statement(text)
    axes = set(re.findall(r'绕\s*([xyzXYZ])\s*轴', statement))
    axes = {axis.lower() for axis in axes}
    if len(axes) != 1:
        raise GeometryError('旋转题必须且只能明确一个 x、y 或 z 坐标轴；当前轴缺失或有多个候选。')
    full_angle = re.compile(r'(?:一\s*(?:周|圈)|1\s*周|360\s*(?:度|°)?|2\s*\*?\s*pi)')
    recognized_angle = False
    for action in re.finditer(r'(?:旋转|转动)\s*', statement):
        suffix = statement[action.end():]
        if suffix.startswith('曲面'):
            continue  # The name of a surface, not an angle-bearing action.
        match = full_angle.match(suffix)
        rest = suffix[match.end():].lstrip() if match else ''
        if (match is None or (rest and
                re.match(r'[A-Za-z0-9_+*/^().<>=\-°周圈度]', rest))):
            raise GeometryError('只对明确完整一周旋转的题意建模；角度表达式不能只匹配前缀，部分旋转请使用显式参数式。')
        recognized_angle = True
    if not recognized_angle and '旋转曲面' not in statement:
        raise GeometryError('旋转角度未明确为一周；不能自动假设完整旋转，请补充“一周”。')
    if re.search(r'(?:外部|外侧|环形|空心|内外|不围成|未围成|并非|不是)', statement):
        raise GeometryError('题意含外部、空心或否定条件，无法唯一确定内侧实体；请手动输入区域不等式。')
    # Unhandled geometric restrictions cannot be quietly dropped.
    if re.search(r'(?:象限|卦限|半空间|再与|以及平面|除去|去掉|挖去|交集|并集|第一部分|第二部分)', statement):
        raise GeometryError('题干含当前规则未覆盖的附加几何限制，请手动输入完整区域公式。')
    solid = bool(_SOLID_INTENT.search(statement))
    if not solid and re.search(r'(?:立体|实体|区域|围成|封闭|内侧)', statement):
        raise GeometryError('题干的曲面/实体意图不够明确；请明确“所围成的立体”或直接输入区域不等式。')
    _check_prose(statement)
    source_relations, source_domains = _relations(statement)
    assignments, relations, values = _numeric_parameters(source_relations, parameters)
    axis_name = next(iter(axes))
    axis = _COORDS[axis_name]
    transverse = [coordinate for coordinate in XYZ if coordinate != axis]
    markers, limits, profiles = [], [], []
    for residual, source in relations:
        plane = _plane(residual)
        if plane is None:
            profiles.append((residual, source))
        elif plane[0] == axis:
            limits.append((plane[1], source))
        elif plane[0] in transverse and sp.simplify(plane[1]) == 0:
            markers.append((plane[0], source))
        else:
            profiles.append((residual, source))
    if len(markers) != 1 or len(profiles) != 1:
        raise GeometryError('母线必须唯一，且须明确一个经过旋转轴的坐标平面（例如 x=0）；额外平面、多条母线或偏置平面不能自动猜选。')
    profile, profile_source = profiles[0]
    zero_coordinate, plane_source = markers[0]
    radial_coordinate = next(c for c in transverse if c != zero_coordinate)
    if zero_coordinate in profile.free_symbols:
        raise GeometryError('母线方程仍含坐标平面的法向坐标，不能安全推导旋转面。')
    if profile.free_symbols.intersection(XYZ) - {axis, radial_coordinate}:
        raise GeometryError('母线坐标与旋转轴、所在平面不一致。')
    try:
        polynomial = sp.Poly(profile, radial_coordinate)
        whole_polynomial = sp.Poly(profile, *XYZ)
    except sp.PolynomialError as exc:
        raise GeometryError('自然题意规则只接受直线或二次母线；其它曲线请输入明确旋转方程。') from exc
    if whole_polynomial.total_degree() > 2:
        raise GeometryError('母线超出二次形式，请手动输入旋转后的区域公式。')
    if polynomial.degree() == 2 and sp.simplify(polynomial.nth(1)) == 0:
        radius_squared = sp.cancel(-polynomial.nth(0)/polynomial.nth(2))
        radial_roots = [sp.sqrt(radius_squared), -sp.sqrt(radius_squared)]
    elif polynomial.degree() == 1:
        radius_squared = sp.cancel((polynomial.nth(0)/polynomial.nth(1))**2)
        radial_roots = [-polynomial.nth(0)/polynomial.nth(1)]
    else:
        raise GeometryError('母线具有偏心项或多个半径分支，旋转后可能形成环形体；请手动输入区域公式。')
    if missing := (radius_squared.free_symbols - {axis} - set(values)):
        raise MissingParameterValues(missing, '母线含未赋值参数，请先提供参数数值。')
    radial_squared = sum(c*c for c in transverse)
    canonical = [*assignments]
    proof = None
    axial_limits = None
    if solid or limits:
        if len(limits) != 2:
            raise GeometryError('该规则要求恰好两个垂直于旋转轴的截平面；缺失、多候选或额外边界均需手动确认公式。')
        numeric_limits = []
        for limit, source in limits:
            numeric = sp.simplify(limit.subs(values))
            if numeric.free_symbols: raise MissingParameterValues(numeric.free_symbols)
            if numeric.is_real is not True or numeric.is_finite is not True:
                raise GeometryError('截平面位置必须是已赋值的有限实数。')
            numeric_limits.append((float(numeric), limit, source))
        numeric_limits.sort(key=lambda item: item[0])
        lower, upper = numeric_limits[0][1], numeric_limits[1][1]
        proof = _radius_extrema(radius_squared, axis, lower, upper, values)
        axial_limits = (lower, upper)
        if not solid and not re.search(r'(?:之间|截取|截得|范围|限定|限制)', statement):
            raise GeometryError('曲面与两个平面的关系不明确；请明确“之间的曲面”或“围成的立体”。')
        canonical += [f'({radial_squared})' + ('<=' if solid else '=') + f'({radius_squared})',
                      f'({lower})<={axis}<=({upper})']
    else:
        canonical.append(f'({radial_squared})=({radius_squared})')
    original_guards = _profile_domain_guards(source_domains, zero_coordinate,
                                            radial_coordinate, radial_roots,
                                            axis, axial_limits, values)
    canonical += [f'({expression}){operator}0' for expression, operator in original_guards]
    canonical_text = '; '.join(canonical)
    spec = parse_math(canonical_text, parameters=parameters, display_bounds=display_bounds)
    # Present the actual radius and axial interval instead of zero residuals.
    # Independent numerical parameters live in spec.parameters, so numeric
    # assignments must not be copied here and prevent subsequent editing.
    dependent = {sp.Symbol(key, real=True): _expression(value)
                 for key, value in spec.metadata.get('derived_parameters', {}).items()}
    display_radius = radius_squared.subs(dependent, simultaneous=True)
    display_parts = [f'{radial_squared}' + ('<=' if solid else '=') + str(display_radius)]
    if proof:
        display_parts.append(f'{lower.subs(dependent, simultaneous=True)}<={axis}<={upper.subs(dependent, simultaneous=True)}')
    # The strict parser may append guards from parameter/function domains.
    # Keep those guards, including ones whose parameters do not affect the
    # current geometry, so editing never discards an original definition.
    extra_guards = [f'({expression.subs(dependent, simultaneous=True)}){operator}0'
                    for expression, operator in original_guards]
    spec.normalized = '; '.join(display_parts + extra_guards)
    spec.original = text
    spec.metadata.update(evidence)
    spec.metadata.update({'interpretation_mode': 'natural_rotation_region' if solid else 'natural_rotation_surface',
                          'automatic_kind': spec.kind, 'rotation_axis_point': [0.0,0.0,0.0],
                          'rotation_axis_direction': [float(name == axis_name) for name in 'xyz'],
                          'rotation_profile': profile_source, 'profile_coordinate_plane': plane_source,
                          'rotation_radius_squared': str(radius_squared), 'enclosed_solid_explicit': solid,
                          'canonical_region_formula': spec.normalized,
                          'interpretation_evidence': {'axis': axis_name, 'profile': profile_source,
                                                      'profile_plane': plane_source,
                                                      'cutting_planes': [source for _, source in limits],
                                                      'solid_intent': _SOLID_INTENT.search(statement)[0] if solid else None}})
    spec.metadata.setdefault('tags', []).append('旋转曲面')
    prefix = (f'按题干解析：由母线 {profile_source}（{plane_source}）绕 {axis_name} 轴旋转一周，'
              f'旋转后的半径平方为 {radius_squared}。')
    if proof:
        lo, hi, maximum = proof
        prefix += f'两截平面限定 {lo:g}≤{axis_name}≤{hi:g}。'
        if solid:
            spec.bounded = True
            prefix += '题干明确要求围成的立体，因此采用曲面内侧并保留两个平面端面；请核对规范公式后点击生成。'
        else:
            prefix += '当前是两平面之间的曲面，等式不会改成实体，也不会自动添加端面。'
        if display_bounds is None:
            radius = math.sqrt(maximum)
            pad = max(radius*0.06, (hi-lo)*0.04, 0.05)
            bounds = []
            for coordinate in XYZ:
                bounds.extend((lo-pad,hi+pad) if coordinate == axis else (-radius-pad,radius+pad))
            spec.display_bounds = tuple(bounds)
    else:
        prefix += '当前题意仅指定曲面，不推断实体内部或端面。'
    if evidence['integrand_ignored'] or evidence['labelled_solution_ignored']:
        prefix += '已分离积分被积函数和已标注的解答，它们不参与几何边界。'
    spec.explanation = prefix + '\n' + _explain(spec)
    return spec
