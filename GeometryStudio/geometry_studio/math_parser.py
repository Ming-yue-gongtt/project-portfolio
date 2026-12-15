"""Offline, deliberately constrained mathematical language parser.

Untrusted text never reaches eval(), sympify(text), parse_expr(), or a shell.
Python's AST is only a syntax tree: permitted nodes are converted individually.
"""
from __future__ import annotations

import ast
import math
import re
import unicodedata
from typing import Any

import sympy as sp
from sympy.solvers.simplex import InfeasibleLPError, UnboundedLPError, lpmin

from .spec import DEFAULT_BOUNDS, GeometryError, GeometrySpec, MissingParameterValues

XYZ = tuple(sp.Symbol(n, real=True) for n in "xyz")
X, Y, Z = XYZ
TP = tuple(sp.Symbol(n, real=True) for n in ("t", "u", "v"))
FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
             "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
             "sinh": sp.sinh, "cosh": sp.cosh, "exp": sp.exp,
             "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "Min":sp.Min, "Max":sp.Max}
CONSTANTS = {"pi": sp.pi, "e": sp.E, "E": sp.E}
TOKEN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z_0-9]*|\*\*|[+\-*/(),]")


def _numeric_function_budget(expression: sp.Expr) -> None:
    """Bound constant growth before evaluating an exponential tower.

    Checking innermost nodes first keeps the check itself bounded. Repeat
    after parameter substitution: a small symbolic AST can hide large values.
    """
    for node in sp.postorder_traversal(expression):
        if node.func in (sp.exp, sp.sinh, sp.cosh) and node.args[0].is_number:
            try:
                argument = float(node.args[0])
            except (TypeError, ValueError, OverflowError) as exc:
                raise GeometryError('数值指数或双曲函数超出安全计算范围，请缩放或简化公式。') from exc
            if not math.isfinite(argument) or abs(argument) > 1000:
                raise GeometryError('数值指数或双曲函数超出安全计算范围，请缩放或简化公式。')


def _geometry_float(expression: sp.Expr) -> float:
    _numeric_function_budget(expression)
    try:
        value = float(expression)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError('几何坐标或向量不是可表示的有限实数，请缩放后重试。') from exc
    if not math.isfinite(value) or (expression != 0 and value == 0):
        raise GeometryError('几何坐标或向量超出双精度可表示范围，请缩放后重试。')
    return value


def _brace(text: str, start: int) -> tuple[str, int]:
    while start < len(text) and text[start].isspace(): start += 1
    if start >= len(text) or text[start] != "{":
        raise GeometryError("LaTeX 命令缺少成对的花括号。")
    depth = 1
    for j in range(start + 1, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[start + 1:j], j + 1
    raise GeometryError("公式括号未配对。")


def _latex(text: str) -> str:
    explicit_tex = bool(re.search(r'\\(?:\[|\(|begin|frac|dfrac|tfrac|sqrt)|\$\$', text))
    if explicit_tex:
        # In an explicitly marked TeX formula, whitespace is not numeric
        # multiplication. Real GLM OCR emits 1 6 and -0. 1 2 5.
        text = re.sub(r'(?<=[0-9.])\s+(?=[0-9.])', '', text)
    text = re.sub(r'(\\(?:frac|dfrac|tfrac|sqrt))\s+(?=\{)', r'\1', text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    while "\\frac" in text:
        i = text.index("\\frac")
        a, end = _brace(text, i + 5)
        b, end = _brace(text, end)
        text = text[:i] + "((" + _latex(a) + ")/(" + _latex(b) + "))" + text[end:]
    while "\\sqrt{" in text:
        i = text.index("\\sqrt{")
        a, end = _brace(text, i + 5)
        text = text[:i] + "sqrt(" + _latex(a) + ")" + text[end:]
    text = re.sub(r"\\begin\{array\}(?:\{[lcr| ]+\})?", "", text)
    text = re.sub(r"\\(?:begin|end)\{(?:cases|aligned|align|array|matrix)\}", "", text)
    text = re.sub(r"\\(?:mathrm|operatorname|text)\{(sin|cos|tan|log|ln|exp)\}", r"\1", text)
    # Text wrappers are transparent, never discarded wholesale: a model can
    # put the actual domain inside \text{0<=t<=1}. Only explicit connectives
    # become separators. Unknown prose remains visible and is rejected later.
    def unwrap(match):
        value = match[1].strip()
        return ';' if value in {'且', '其中', '满足', '条件', 'and', 'where', 'for'} else value
    text = re.sub(r"\\(?:text|mathrm|operatorname|mathbf|mathsf|boldsymbol)\{([^{}]*)\}", unwrap, text)
    text = re.sub(r'\\(?:bf|rm|it)(?![A-Za-z])', '', text)
    for wrapper in (r'\[', r'\]', r'\(', r'\)', r'\displaystyle', r'\textstyle'):
        text = text.replace(wrapper, '')
    text = text.replace("\\\\", ";")
    for a, b in ((r"\leq", "<="), (r"\geq", ">="), (r"\le", "<="), (r"\ge", ">="),
                 (r"\neq", "!="), (r"\cdot", "*"), (r"\times", "*"),
                 (r"\pi", "pi"), (r"\left", ""), (r"\right", ""),
                 (r"\quad", ";"), (r"\qquad", ";"), (r"\,", " "), (r"\;", " "), (r"\!", "")):
        text = text.replace(a, b)
    for f in FUNCTIONS:
        text = text.replace("\\" + f, f)
    # TeX's primitive fraction uses its surrounding group as numerator and
    # denominator scope; notably Paddle emits {x-1\over2} without whitespace.
    def groups(source):
        pieces, i = [], 0
        while i < len(source):
            if source[i] == '{':
                inner, i = _brace(source, i)
                value = groups(inner)
                if not value.strip():
                    continue  # TeX {} is a spacing/group marker, not a factor.
                # Braces around a complete relation are TeX presentation
                # grouping, not parentheses on each side of its comparator.
                pieces.append(value if re.search(r'[<>=]', value) else '(' + value + ')')
            else:
                pieces.append(source[i]); i += 1
        value = ''.join(pieces)
        if r'\over' in value:
            parts = value.split(r'\over')
            if len(parts) != 2 or not all(p.strip() for p in parts):
                raise GeometryError('TeX 分式的分子、分母不完整。')
            value = '((' + parts[0] + ')/(' + parts[1] + '))'
        return value
    return groups(text).replace("$", "").replace("&", "")


def normalize_math(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise GeometryError("请输入公式或导入含公式的内容。")
    if len(text) > 16000:
        raise GeometryError("单次数学输入过长，请按几何对象分开处理。")
    depth = 0
    for character in text:
        if character in '([{':
            depth += 1
            if depth > 64:
                raise GeometryError('公式括号嵌套过深，请简化后重试。')
        elif character in ')]}':
            depth = max(0, depth-1)
    for a, b in {"²": "^2", "³": "^3", "⁴": "^4", "⁵": "^5", "⁶": "^6", "⁻¹": "^(-1)",
                 "≤": "<=", "≥": ">=", "≠": "!=", "−": "-", "–": "-", "π": "pi",
                 "×": "*", "·": "*", "⋅": "*", "÷": "/", "，": ",", "；": ";", "：": ":"}.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace('√', 'sqrt')
    text = _latex(text)
    text = text.replace("^", "**").replace("==", "=").replace("\r", "")
    # Keep the sphere/solid word when it carries actual semantics in prose.
    text = re.sub(r"(?m)^\s*(球面|球体)\s*:\s*(?=球心)", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:直线|平面|曲面|二次曲面|柱面|球面|球体|旋转曲面|公式|方程组|参数式|对称式|一般式|点法式|截距式)\s*:", "", text)
    return text.strip()


def _expression(source: str, denominators: list | None = None, domains: list | None = None) -> sp.Expr:
    """Build symbolic values from a tiny AST whitelist, including 2x notation."""
    source = source.strip()
    if not source or len(source) > 3000:
        raise GeometryError("公式为空或过长。")
    raw = TOKEN.findall(source)
    if "".join(raw) != re.sub(r"\s+", "", source):
        raise GeometryError("公式含不支持的字符；请使用数学符号，禁止代码或属性访问。")
    tokens = []
    for tok in raw:
        if len(tok) > 1 and set(tok) <= set("xyz tuv".replace(" ", "")):
            tokens.extend(tok)
        else:
            tokens.append(tok)
    combined = []
    for tok in tokens:
        if combined:
            prev = combined[-1]
            previous_value = prev == ")" or bool(re.match(r"[A-Za-z_0-9.]", prev))
            next_value = tok == "(" or bool(re.match(r"[A-Za-z_0-9.]", tok))
            if re.match(r'[0-9.]', prev) and re.match(r'[0-9.]', tok):
                raise GeometryError('普通文本的数字内部含空格，含义不明确，请修正后重试。')
            if previous_value and next_value and not (prev in FUNCTIONS and tok == "("):
                combined.append("*")
        combined.append(tok)
    source_code = "".join(combined)
    try:
        tree = ast.parse(source_code, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise GeometryError("公式语法错误，请检查括号、运算符和分式。") from exc
    if sum(1 for _ in ast.walk(tree)) > 500:
        raise GeometryError("公式结构过于复杂，请简化表达式。")

    def complexity(node: ast.AST) -> float:
        if isinstance(node, ast.Name): return 0 if node.id in CONSTANTS else 1
        if isinstance(node, ast.Constant): return 0
        if isinstance(node, ast.UnaryOp): return complexity(node.operand)
        if isinstance(node, ast.Call): return max([1] + [complexity(v) for v in node.args])
        if isinstance(node, ast.BinOp):
            a, b = complexity(node.left), complexity(node.right)
            if isinstance(node.op, ast.Pow):
                exponent = node.right.value if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) else 1
                estimate = a * abs(exponent)
            elif isinstance(node.op, (ast.Mult, ast.Div)): estimate = a + b
            else: estimate = max(a, b)
            if estimate > 32: raise GeometryError("公式总次数过高，请简化以避免过量符号计算。")
            return estimate
        return 1
    complexity(tree.body)

    tangent_arguments = []

    def visit(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(float(node.value)) or abs(node.value) > 1e100:
                raise GeometryError("数值超出可计算范围。")
            # AST's float has already rounded decimal digits and underflowed
            # very small exponents. Recover the exact original numeric token.
            literal = ast.get_source_segment(source_code, node)
            exponent = re.search(r'[eE]([+-]?\d+)$', literal)
            if exponent and abs(int(exponent[1])) > 1000:
                raise GeometryError("科学计数法指数过大，请缩放坐标或简化公式。")
            return sp.Rational(literal)
        if isinstance(node, ast.Name):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,30}", node.id):
                raise GeometryError("不支持该变量名。")
            if node.id in FUNCTIONS:
                raise GeometryError("函数需要使用括号，例如 sin(x)。")
            return CONSTANTS.get(node.id, sp.Symbol(node.id, real=True))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            a = visit(node.operand)
            return a if isinstance(node.op, ast.UAdd) else -a
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return a + b
            if isinstance(node.op, ast.Sub): return a - b
            if isinstance(node.op, ast.Mult): return a * b
            if isinstance(node.op, ast.Div):
                if b == 0: raise GeometryError("分母为零，公式没有定义。")
                if denominators is not None and b.free_symbols: denominators.append(b)
                return a / b
            if not b.is_number or abs(float(b)) > 32:
                raise GeometryError("指数须为绝对值不超过 32 的常数。")
            if a.is_number and b.is_number and abs(float(a)) > 1e12 and abs(float(b)) > 8:
                raise GeometryError("幂运算数值过大。")
            if b.is_Rational and b.q > 1 and b.q % 2 == 1 and a.is_nonnegative is not True:
                raise GeometryError('奇分母分数幂在负底数处存在实根与复主值歧义；请改用等价隐式方程（如 x=z^3）。')
            if denominators is not None and b.is_negative and a.free_symbols: denominators.append(a)
            if domains is not None and b.is_Rational and b.q % 2 == 0:
                domains.append((-a, '<='))
            value = a ** b
            if value.is_real is False:
                raise GeometryError("幂运算产生非实数；实数几何请改用明确的实数表达式。")
            return value
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ("Min","Max") and not node.keywords and 2<=len(node.args)<=24:
            return FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and node.func.id not in ("Min","Max") and len(node.args) == 1 and not node.keywords:
            argument = visit(node.args[0])
            if node.func.id in ('exp', 'sinh', 'cosh') and argument.is_number:
                try:
                    numeric_argument = float(argument)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise GeometryError('数值指数或双曲函数超出安全计算范围，请缩放或简化公式。') from exc
                if not math.isfinite(numeric_argument) or abs(numeric_argument) > 1000:
                    raise GeometryError('数值指数或双曲函数超出安全计算范围，请缩放或简化公式。')
            if domains is not None:
                if node.func.id == 'sqrt': domains.append((-argument, '<='))
                elif node.func.id in ('log', 'ln'): domains.append((-argument, '<'))
                elif node.func.id in ('asin', 'acos'):
                    domains.extend([(argument-1, '<='), (-argument-1, '<=')])
                elif node.func.id == 'tan':
                    domains.append((-sp.cos(argument)**2, '<'))
            if node.func.id == 'tan':
                tangent_arguments.append(argument)
            return FUNCTIONS[node.func.id](argument)
        raise GeometryError("公式包含不允许的语法；只允许数字、变量和白名单数学函数。")

    try:
        out = visit(tree.body)
    except (ZeroDivisionError, OverflowError, ValueError) as exc:
        if isinstance(exc, GeometryError): raise
        raise GeometryError("公式数值无效。") from exc
    if out.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I) or out.is_real is False:
        raise GeometryError("公式包含无穷大、未定义值或非实数。")
    if any(argument.free_symbols and not out.has(sp.tan(argument)) for argument in tangent_arguments):
        raise GeometryError("正切项被约去会隐藏极点，当前不能可靠绘制这些定义域孔洞；请分段改写公式。")
    return out


def _split(text: str) -> list[str]:
    depth, current, pieces = 0, [], []
    for ch in text:
        if ch in "([": depth += 1
        if ch in ")]": depth -= 1
        if depth < 0: raise GeometryError("公式括号未配对。")
        if depth == 0 and ch in ";,\n":
            if "".join(current).strip(): pieces.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if depth: raise GeometryError("公式括号未配对。")
    if "".join(current).strip(): pieces.append("".join(current).strip())
    return pieces


def _vec(text: str, guards: list | None = None) -> list[sp.Expr]:
    domains = []
    denominators = []
    values = [_expression(s, denominators, domains) for s in _split(text)]
    if any(e.free_symbols and not (e.is_nonpositive if op == '<=' else e.is_negative) for e, op in domains):
        raise GeometryError('含受限根式或反函数的点/向量请改用带显式定义域的方程。')
    if len(values) != 3: raise GeometryError("空间点和向量必须包含三个分量。")
    if guards is not None:
        guards.extend(domains)
        guards.extend((-d*d, '<') for d in denominators)
    elif denominators:
        raise GeometryError('点和向量含符号分母，请先提供不含定义域孔洞的明确表示。')
    return values


def _preprocess(text: str) -> tuple[str, list[str]]:
    """Recognize explicit vector / point-normal syntax without guessing prose."""
    tags: list[str] = []
    guards = []
    # This is a finite, explicit statement grammar rather than arbitrary prose
    # extraction. Keeping the derived equation also checks that the printed
    # formula agrees with its stated radius and centre.
    mixed = re.fullmatch(r'球面方程如下\s*[,;]?\s*半径为\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[,;]\s*球心在原点\s*[。.;]?\s*(.+)', text, re.S)
    if mixed:
        radius = _expression(mixed[1])
        if radius <= 0: raise GeometryError('球面半径必须为正数。')
        text = f'x**2+y**2+z**2={radius**2};' + mixed[2]
        tags.append('文字给定球心与半径')
    # 点法式：(x-1,y-2,z-3)*(2,-1,4)=0
    match = re.fullmatch(r"\s*\(([^()]*)\)\s*\*\s*\(([^()]*)\)\s*=\s*0\s*", text)
    if match and "," in match[1] and "," in match[2]:
        a, b = _vec(match[1], guards), _vec(match[2], guards)
        if all(v == 0 for v in b): raise GeometryError("平面的法向量不能为零向量。")
        text = str(sum(p*q for p, q in zip(a, b))) + "=0"
        tags.append("点法式")
    match = re.fullmatch(r"\s*\(x\s*,\s*y\s*,\s*z\)\s*=\s*\(([^()]*)\)\s*\+\s*([tuv])\s*\*?\s*\(([^()]*)\)\s*(.*)", text, re.S)
    if match:
        p, d = _vec(match[1], guards), _vec(match[3], guards)
        if all(q == 0 for q in d): raise GeometryError("直线的方向向量不能为零向量。")
        text = ";".join(f"{n}=({a})+({b})*{match[2]}" for n, a, b in zip("xyz", p, d)) + match[4]
        tags.append("参数式")
    match = re.fullmatch(r"\s*过点\s*\(([^()]*)\)\s*[,;]?\s*(法向量|方向向量)\s*\(([^()]*)\)\s*", text)
    if match:
        p, d = _vec(match[1], guards), _vec(match[3], guards)
        if all(q == 0 for q in d): raise GeometryError("法向量或方向向量不能为零向量。")
        if match[2] == "法向量":
            text = str(sum(q*(v-a) for v, a, q in zip(XYZ, p, d))) + "=0"
            tags.append("点法式")
        else:
            text = ";".join(f"{n}=({a})+({b})*t" for n, a, b in zip("xyz", p, d))
    match = re.fullmatch(r"\s*(球面|球体)?\s*球心\s*\(([^()]*)\)\s*[,;]?\s*半径\s*=?\s*(.+)", text)
    if match:
        radius_denominators = []
        center = _vec(match[2], guards)
        radius = _expression(match[3], radius_denominators, guards)
        guards.extend((-d*d, '<') for d in radius_denominators)
        if radius.is_number and radius <= 0: raise GeometryError("球的半径必须大于零。")
        text = str(sum((v-a)**2 for v, a in zip(XYZ, center))) + ("<=" if match[1] == "球体" else "=") + str(radius**2) + f';({radius})>0'
    if guards:
        text += ';' + ';'.join(f'({value}){operator}0' for value, operator in guards)
    return text, tags


def _rotation(text: str) -> tuple[str, dict[str, Any]]:
    """Explicit grammar: 绕z轴旋转:r^2=h; or 绕轴[(p),(d)]旋转:r=h."""
    match = re.fullmatch(r"绕([xyz])轴旋转\s*:\s*(.+)", text, re.S)
    metadata: dict[str, Any] = {}
    axis_guards = []
    if match:
        point = [sp.Integer(0)]*3
        direction = [sp.Integer(int(n == match[1])) for n in "xyz"]
        profile = match[2]
    else:
        match = re.fullmatch(r"绕轴\s*\[\s*\(([^()]*)\)\s*,\s*\(([^()]*)\)\s*\]\s*旋转\s*:\s*(.+)", text, re.S)
        if not match: return text, metadata
        point, direction, profile = _vec(match[1], axis_guards), _vec(match[2], axis_guards), match[3]
    if any(v.free_symbols for v in point + direction):
        raise GeometryError("旋转轴的点与方向目前须为明确数值。")
    if any(e.free_symbols & set(XYZ+TP) for e, _ in axis_guards):
        raise GeometryError('旋转轴的点和方向不能依赖坐标或几何参数的分母、定义域。')
    norm = sp.sqrt(sum(d*d for d in direction))
    if norm == 0: raise GeometryError("旋转轴方向不能为零向量。")
    from .region_formula import H, transverse_frame, translate_coordinates
    h, rr, p, q = transverse_frame(point,direction)
    profile = profile.replace("θ","theta").replace("ϑ","theta")
    profile = profile.replace(r"\theta","theta")
    converted, angle = translate_coordinates(profile,radial_sq=rr,height=(H,h),phase=(p,q))
    terms = [converted]
    terms.extend(f"({e}){op}0" for e,op in axis_guards)
    metadata = {"tags": ["旋转曲面"], "rotation_axis_point": [float(v) for v in point],
                "rotation_axis_direction": [float(v/norm) for v in direction],
                "rotation_profile": profile, "angle_radians": angle}
    return ";".join(terms), metadata


def _bounds(values: tuple | None) -> tuple:
    if values is None: return DEFAULT_BOUNDS
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise GeometryError("显示范围须为六个有限数值。") from exc
    if len(out) != 6 or not all(math.isfinite(v) for v in out) or any(out[i] >= out[i+1] for i in (0, 2, 4)):
        raise GeometryError("显示范围须为 xmin<xmax、ymin<ymax、zmin<zmax。")
    return out


def _linear_geometry(equations: list[sp.Expr], spec: GeometrySpec) -> bool:
    if not equations: return False
    try:
        if any(sp.Poly(e, *XYZ).total_degree() > 1 for e in equations): return False
    except sp.PolynomialError:
        return False
    matrix, rhs = sp.linear_eq_to_matrix(equations, XYZ)
    rank = matrix.rank()
    if rank != matrix.row_join(rhs).rank(): raise GeometryError("方程组互相矛盾，没有实数解。")
    solution = next(iter(sp.linsolve((matrix, rhs), XYZ)))
    spec.equations = [str(e) for e in equations if e != 0]
    free = sorted(set().union(*(v.free_symbols for v in solution)), key=str)
    if rank == 3:
        spec.kind, spec.title, spec.bounded = "point", "空间点", True
        spec.metadata["point"] = [_geometry_float(v) for v in solution]
    elif rank == 2:
        t = TP[0]
        coords = [v.subs(free[0], t) for v in solution]
        spec.kind, spec.title = "line", "空间直线"
        if spec.bounded is not True: spec.bounded = False
        spec.parametric = {n: str(v) for n, v in zip("xyz", coords)}
        spec.metadata["point"] = [_geometry_float(v.subs(t, 0)) for v in coords]
        spec.metadata["direction"] = [_geometry_float(sp.diff(v, t)) for v in coords]
    elif rank == 1:
        spec.kind, spec.title = "plane", "平面"
        if spec.bounded is not True: spec.bounded = False
        row = next(i for i in range(matrix.rows) if any(v != 0 for v in matrix.row(i)))
        spec.metadata['plane_normal'] = [_geometry_float(v) for v in matrix.row(row)]
    else:
        raise GeometryError("恒等式没有限定几何对象，请补充有效方程或约束。")
    return True


def _quadratic_details(expr: sp.Expr) -> tuple | None:
    try:
        poly = sp.Poly(expr, *XYZ)
    except sp.PolynomialError:
        return None
    if poly.total_degree() != 2: return None
    q = sp.hessian(expr, XYZ) / 2
    b = sp.Matrix([sp.diff(expr, v).subs(dict.fromkeys(XYZ, 0)) for v in XYZ])
    try:
        centers = sp.linsolve((q, -b/2), XYZ)
        if centers is sp.EmptySet: return q, None, None
        center = next(iter(centers))
        val = sp.simplify(expr.subs(dict(zip(XYZ, center)), simultaneous=True))
        return q, center, val
    except (ValueError, TypeError):
        return q, None, None


def _exact_zero(value: sp.Expr) -> bool:
    return value == 0 or sp.simplify(value) == 0


def _exact_sign(value: sp.Expr) -> int | None:
    value = sp.simplify(value)
    if value.is_zero is True: return 0
    if value.is_positive is True: return 1
    if value.is_negative is True: return -1
    return None


def _quadratic_inertia(matrix: sp.Matrix) -> tuple[int, int, int] | None:
    """Exact symmetric congruence; never merge close eigenvalues numerically."""
    remaining = sp.Matrix(matrix)
    positive = negative = 0
    while remaining.rows:
        size = remaining.rows
        pivot = next((i for i in range(size) if _exact_sign(remaining[i,i]) in (-1,1)), None)
        if pivot is not None:
            sign = _exact_sign(remaining[pivot,pivot])
            positive += int(sign == 1); negative += int(sign == -1)
            keep = [i for i in range(size) if i != pivot]
            column = remaining.extract(keep,[pivot])
            remaining = (remaining.extract(keep,keep)-column*column.T/remaining[pivot,pivot]).applyfunc(sp.simplify)
            continue
        # A zero diagonal with a nonzero off-diagonal is an exact +/- block.
        if any(_exact_sign(remaining[i,i]) is None for i in range(size)): return None
        pair = next(((i,j) for i in range(size) for j in range(i+1,size)
                     if _exact_sign(remaining[i,j]) in (-1,1)), None)
        if pair is None:
            if all(_exact_zero(v) for v in remaining): return positive,negative,size
            return None
        positive += 1; negative += 1
        keep = [i for i in range(size) if i not in pair]
        block = remaining.extract(pair,pair)
        cross = remaining.extract(keep,pair)
        remaining = (remaining.extract(keep,keep)-cross*block.inv()*cross.T).applyfunc(sp.simplify)
    return positive,negative,0


def _finite_vector(vector) -> list[float] | None:
    try:
        values = [float(sp.N(v,17)) for v in vector]
    except (TypeError, ValueError, OverflowError): return None
    return values if all(math.isfinite(v) for v in values) else None


def _unit_vector(vector) -> list[float] | None:
    squared = sp.simplify(vector.dot(vector))
    if squared.is_positive is not True: return None
    return _finite_vector(vector/sp.sqrt(squared))


def _rotation_axis_point(q: sp.Matrix, b: sp.Matrix, direction: sp.Matrix):
    projection = sp.eye(3)-direction*direction.T/direction.dot(direction)
    solution = sp.linsolve((2*projection*q,-projection*b),XYZ)
    if solution is sp.EmptySet: return None
    point = sp.Matrix(next(iter(solution)))
    return point.subs(dict.fromkeys(XYZ,0))


def _quadratic_axis_directions(q: sp.Matrix) -> list[sp.Matrix]:
    if q == sp.eye(3)*q[0,0] and q[0,0] != 0:
        return [sp.eye(3).col(i) for i in range(3)]
    variable = sp.Symbol('_lambda')
    polynomial = q.charpoly(variable).as_poly()
    repeated = sp.gcd(polynomial,polynomial.diff())
    if repeated.degree() != 1: return []
    eigenvalue = sp.simplify(-repeated.nth(0)/repeated.nth(1))
    difference = q-sp.eye(3)*eigenvalue
    # Symmetry plus one repeated eigenvalue proves a scalar action on the
    # transverse plane; a column of this rank-one matrix is its axis.
    if difference.rank() != 1: return []
    return [next(column for column in difference.columnspace() if any(v != 0 for v in column))]


def _quadric_features(expr: sp.Expr) -> dict[str, Any] | None:
    data = _quadratic_details(expr)
    if data is None: return None
    q, center, value = data
    inertia = _quadratic_inertia(q)
    if inertia is None:
        return {'quadric_type':'一般二次曲面','classification_status':'exact_signature_undetermined',
                'support_surface_attributes':['二次曲面'],'_q':q}
    positive,negative,zero = inertia
    rank = positive+negative
    b = sp.Matrix([sp.diff(expr,v).subs(dict.fromkeys(XYZ,0)) for v in XYZ])
    invariant = q.col_join(b.T).nullspace()
    subtype = '一般二次曲面'
    degenerate = False
    if center is None:
        if rank == 2: subtype = '椭圆抛物面' if positive == 0 or negative == 0 else '双曲抛物面'
        elif rank == 1: subtype = '抛物柱面'
    else:
        sign = _exact_sign(value)
        if rank == 3:
            if positive == 0 or negative == 0:
                oriented = sign if positive else (-sign if sign is not None else None)
                if oriented == -1: subtype = '椭球面'
                elif oriented == 0: subtype,degenerate = '空间点',True
                elif oriented == 1: subtype = '空集'
            elif sign == 0: subtype = '椭圆锥面'
            elif sign in (-1,1):
                on_right_positive = positive if sign == -1 else negative
                subtype = '单叶双曲面' if on_right_positive == 2 else '双叶双曲面'
        elif rank == 2:
            if positive and negative:
                if sign == 0: subtype,degenerate = '一对相交平面',True
                elif sign in (-1,1): subtype = '双曲柱面'
            else:
                oriented = sign if positive else (-sign if sign is not None else None)
                if oriented == -1: subtype = '椭圆柱面'
                elif oriented == 0: subtype,degenerate = '直线',True
                elif oriented == 1: subtype = '空集'
        elif rank == 1:
            oriented = sign if positive else (-sign if sign is not None else None)
            if oriented == -1: subtype,degenerate = '一对平行平面',True
            elif oriented == 0: subtype,degenerate = '平面',True
            elif oriented == 1: subtype = '空集'
    axes = []
    for direction in _quadratic_axis_directions(q):
        point = _rotation_axis_point(q,b,direction)
        if point is not None: axes.append((point,direction))
    if q == sp.eye(3)*q[0,0] and q[0,0] != 0 and subtype == '椭球面': subtype = '球面'
    elif axes:
        subtype = {'椭圆柱面':'圆柱面','椭圆锥面':'圆锥面','椭圆抛物面':'旋转抛物面'}.get(subtype,subtype)
    attributes = ['二次曲面']
    if subtype in ('圆柱面','椭圆柱面','双曲柱面','抛物柱面'): attributes.append('柱面')
    if axes: attributes.append('旋转曲面')
    if degenerate: attributes.append('退化二次曲面')
    result = {'quadric_type':subtype,'quadric_inertia':{'positive':positive,'negative':negative,'zero':zero},
              'quadric_rank':rank,'classification_status':'exact' if subtype != '一般二次曲面' else 'exact_inertia_subtype_undetermined',
              'support_surface_attributes':attributes,'degenerate':degenerate,
              'translation_invariant_directions':[values for n in invariant if (values:=_unit_vector(n)) is not None],
              '_q':q,'_b':b,'_center':center,'_value':value,'_axes':axes}
    return result


def _invariant_about_axis(expression: sp.Expr, point: sp.Matrix, direction: sp.Matrix) -> bool:
    offset = sp.Matrix(XYZ)-point
    gradient = sp.Matrix([sp.diff(expression,v) for v in XYZ])
    return _exact_zero(direction.dot(offset.cross(gradient)))


def _classify_quadratic(expr: sp.Expr, spec: GeometrySpec, relations=()) -> bool:
    features = _quadric_features(expr)
    if features is None: return False
    spec.metadata.update({key:value for key,value in features.items() if not key.startswith('_')})
    tags = spec.metadata.setdefault('tags',[])
    for tag in features['support_surface_attributes']:
        if tag != '旋转曲面' and tag not in tags: tags.append(tag)
    if spec.kind == 'surface': spec.title = features['quadric_type']
    if features['quadric_type'] in ('椭球面','球面'): spec.bounded = True
    axes = list(features.get('_axes',[]))
    q = features['_q']
    # A sphere has infinitely many possible axes. Plane constraints can select
    # a non-coordinate one; consider their normals, then verify every condition.
    if features['quadric_type'] == '球面':
        for residual,_ in relations:
            try:
                poly = sp.Poly(residual,*XYZ)
                if poly.total_degree() != 1: continue
            except sp.PolynomialError: continue
            direction = sp.Matrix([sp.diff(residual,v) for v in XYZ])
            point = _rotation_axis_point(q,features['_b'],direction)
            if point is not None: axes.append((point,direction))
    for point,direction in axes:
        if all(_invariant_about_axis(residual,point,direction) for residual,_ in relations):
            unit,location = _unit_vector(direction),_finite_vector(point)
            if unit is None or location is None: continue
            if '旋转曲面' not in tags: tags.append('旋转曲面')
            spec.metadata['rotation_symmetry_proven'] = True
            spec.metadata.setdefault('rotation_axis_point',location)
            spec.metadata.setdefault('rotation_axis_direction',unit)
            spec.metadata['rotation_classification_method'] = 'exact_quadric_and_constraint_invariance'
            break
    else:
        spec.metadata.setdefault('rotation_symmetry_proven',False)
    if features['quadric_type'] == '球面':
        center = [v.subs(dict.fromkeys(XYZ,0)) for v in features['_center']]
        radius_squared = sp.simplify(-features['_value']/q[0,0])
        if radius_squared.is_positive:
            spec.metadata['sphere_center'] = [float(v) for v in center]
            spec.metadata['sphere_radius'] = float(sp.sqrt(radius_squared))
        if '球面' not in tags: tags.append('球面')
    return True


def _finish_classification(spec: GeometrySpec, relations=()) -> None:
    spec.metadata['geometry_dimension'] = {'point':0,'line':1,'curve':1,'plane':2,'surface':2,'solid':3}.get(spec.kind)
    if spec.kind != 'solid': return
    supports = []
    for residual,operator in relations:
        features = _quadric_features(residual)
        if features is not None:
            supports.append({'type':features['quadric_type'],'attributes':features['support_surface_attributes'],
                             'constraint':f'({residual}) {operator} 0'})
        else:
            try:
                if sp.Poly(residual,*XYZ).total_degree() == 1:
                    supports.append({'type':'平面','attributes':[],'constraint':f'({residual}) {operator} 0'})
            except sp.PolynomialError: pass
    # These are equation-support classifications, not a claim that every
    # supplied constraint is active on the boundary of the intersection.
    spec.metadata['boundary_types'] = supports
    spec.metadata['boundary_type_scope'] = 'constraint_supports_not_proven_active'


def _ranges(relations: list[tuple[sp.Expr, str]], symbols: set[sp.Symbol]) -> dict[str, tuple[float, float]]:
    result = {}
    for p in symbols:
        own = [(e, op) for e, op in relations if e.free_symbols == {p}]
        if not own: continue
        constraints = [(e < 0 if op == "<" else e <= 0) for e, op in own]
        try:
            domain = sp.reduce_inequalities(constraints, p).as_set()
        except (NotImplementedError, ValueError, TypeError) as exc:
            raise GeometryError(f"无法可靠解析参数 {p} 的范围，请使用单个连续区间。") from exc
        if domain is sp.EmptySet: raise GeometryError(f"参数 {p} 的范围为空。")
        if not isinstance(domain, sp.Interval): raise GeometryError(f"参数 {p} 的范围必须是单个非空区间。")
        result[str(p)] = (float(domain.start), float(domain.end))
    return result


def _lp_expression(expression: sp.Expr) -> sp.Expr:
    """Copy a linear expression with irrational constants made rational.

    ``sympy.lpmin`` accepts only rational and float coefficients, so a valid
    constraint such as ``x + y + z <= pi/2`` would otherwise raise a bare
    TypeError.  Every irrational atomic constant is replaced by a rational of
    one fixed precision, which keeps equivalent forms (``pi/2`` and
    ``2*(pi/4)``) on the same value and leaves the published expression exact;
    the copy exists only for the feasibility test.
    """
    replacements = {}
    for atom in sp.preorder_traversal(expression):
        if atom.free_symbols:
            continue
        if isinstance(atom, sp.NumberSymbol) or (atom.is_Pow and atom.is_number and not atom.is_rational):
            try:
                replacements[atom] = sp.Rational(str(sp.N(atom, 50)))
            except (TypeError, ValueError):
                continue
    return expression.xreplace(replacements) if replacements else expression


def _linear_feasibility(equations: list, relations: list, spec: GeometrySpec) -> list:
    """Exact LP catches empty and lower-dimensional polyhedra, not just pairs."""
    if not relations: return equations
    try:
        if any(sp.Poly(e, *XYZ).total_degree() > 1 for e in equations + [r[0] for r in relations]):
            return equations
    except sp.PolynomialError:
        return equations
    lp_equations = [_lp_expression(e) for e in equations]
    lp_relations = [(_lp_expression(e), op) for e, op in relations]
    constraints = [sp.Eq(e, 0) for e in lp_equations] + [e <= 0 for e, _ in lp_relations]
    try:
        lpmin(0, constraints)
        if any(op == "<" for _, op in relations):
            margin = sp.Symbol("margin", real=True)
            strict = ([sp.Eq(e, 0) for e in lp_equations]
                      + [e+margin <= 0 if op == "<" else e <= 0 for e, op in lp_relations])
            value, _ = lpmin(-margin, strict + [margin >= 0, margin <= 1])
            if value == 0: raise GeometryError("严格不等式没有共同可行点，区域为空。")
        # A supposedly volumetric set may actually be an edge, plane, or point.
        for index, (e, op) in enumerate(relations):
            try:
                value, _ = lpmin(lp_relations[index][0], constraints)
                if value == 0 and op == "<=": equations.append(e)
            except UnboundedLPError: pass
        bounded = True
        for v in XYZ:
            for sign in (-1, 1):
                try: lpmin(sign*v, constraints)
                except UnboundedLPError: bounded = False
        if bounded: spec.bounded = True
    except InfeasibleLPError as exc:
        raise GeometryError("线性约束互相矛盾，没有共同可行区域。") from exc
    return equations


def _prune_relations(equations: list, relations: list) -> list:
    if not equations: return relations
    result = []
    for e, op in relations:
        try: remainder = sp.reduced(e, equations, *XYZ)[1]
        except sp.PolynomialError: remainder = e
        if not remainder.free_symbols:
            if not bool(remainder < 0 if op == '<' else remainder <= 0):
                raise GeometryError('附加约束与方程矛盾，交集为空。')
        else:
            result.append((e,op))
    return result


def _square_isolated_root_equations(equations, relations):
    """The same real root surface, with its principal-root sign retained."""
    checked=[]
    for equation in equations:
        result=equation
        for term in sp.Add.make_args(equation):
            weight,root=term.as_coeff_Mul()
            if weight not in (1,-1) or not root.is_Pow or root.exp!=sp.S.Half:
                continue
            side=sp.expand((term-equation)/weight)
            if side.has(root) or any(side.has(v) for v in TP):
                continue
            result=sp.expand(root.base-side**2)
            if side.is_nonnegative is not True:
                relations.append((-side,"<="))
            break
        checked.append(result)
    return checked


def _square_guarded_roots(relations):
    """Rewrite signed sqrt comparisons with an independently proven sign."""
    explicit = {-e for e, op in relations}
    nonnegative = set(explicit)
    def principal_roots(expression):
        roots=[]
        for term in sp.Add.make_args(expression):
            weight, root = term.as_independent(*expression.free_symbols, as_Add=False)
            if weight.is_real is True and weight.is_zero is False and root.is_Pow and root.exp==sp.S.Half:
                roots.append((term,weight,root))
        return roots
    # A positive lower bound sqrt(A) <= B makes B nonnegative for other
    # comparisons. Keep that bound itself in graph form unless independently known.
    for residual, _ in relations:
        for term, weight, root in principal_roots(residual):
            side=sp.expand(term-residual)
            if weight.is_positive is True and not side.has(root):
                nonnegative.add(side)
    result = []
    for residual, op in relations:
        rewrite = residual
        roots=principal_roots(residual)
        if (len(roots)==2 and len(sp.Add.make_args(residual))==2
                and (roots[0][1]*roots[1][1]).is_negative is True):
            # Both principal-root domains were recorded by the input parser.
            rewrite=sp.expand(sum(sp.sign(weight)*weight**2*root.base for _,weight,root in roots))
        else:
            for term, weight, root in roots:
                side = sp.expand(term-residual)
                # weight*sqrt(A) <= side (or its reverse after division).
                # In both cases the quantity being squared is side/weight.
                quotient = sp.expand(side/weight)
                proofs=nonnegative if weight.is_negative is True else explicit
                if quotient.has(root) or (quotient.is_nonnegative is not True and quotient not in proofs):
                    continue
                try:
                    if sp.Poly(root.base,*XYZ).total_degree()<=1:
                        # Preserve exact solved graph bounds when a separate
                        # halfspace keeps this root strictly away from zero.
                        # Otherwise desingularize a signed upper bound at its tip.
                        if weight.is_negative is not True:
                            continue
                        variables=root.base.free_symbols
                        if len(variables)==1:
                            var=next(iter(variables))
                            gradient=sp.diff(root.base,var)
                            positive_floor=False
                            for guard,_ in relations:
                                factor=sp.cancel(sp.diff(guard,var)/gradient)
                                constant=sp.expand(guard-factor*root.base)
                                if (factor.is_negative is True and not factor.free_symbols
                                        and constant.is_positive is True and not constant.free_symbols):
                                    positive_floor=True;break
                            if positive_floor:
                                continue
                except sp.PolynomialError:
                    pass
                rewrite = sp.expand(weight*(root.base-quotient**2))
                break
        result.append((rewrite,op))
    return result


def parse_math(text: str, parameters: dict | None = None, display_bounds: tuple | None = None) -> GeometrySpec:
    original = text
    normalized = normalize_math(text)
    normalized, tags = _preprocess(normalized)
    normalized, rotation = _rotation(normalized)
    spec = GeometrySpec(kind="surface", original=original, display_bounds=_bounds(display_bounds))
    spec.metadata.update(rotation)
    spec.metadata.setdefault("tags", []).extend(tags)
    spec.metadata["auto_bounds"] = display_bounds is None
    given: dict[sp.Symbol, sp.Expr] = {}
    for name, value in (parameters or {}).items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,30}", name) or name in "xyztuv" or name in CONSTANTS or name in FUNCTIONS:
            raise GeometryError("参数名无效或与坐标、保留字冲突。")
        if isinstance(value, bool):
            raise GeometryError(f'参数 {name} 必须为有限实数，不能使用布尔值。')
        try:
            f = float(value)
        except (TypeError, ValueError) as exc:
            raise GeometryError(f"参数 {name} 必须为有限实数。") from exc
        if not math.isfinite(f) or abs(f) > 1e100: raise GeometryError(f"参数 {name} 超出可计算范围。")
        given[sp.Symbol(name, real=True)] = sp.Rational(str(value))
    pieces = _split(normalized)
    if not pieces or len(pieces) > 64: raise GeometryError("请提供 1 至 64 条有效数学关系。")
    assignments, remaining = {}, []
    assignment_denominators, assignment_domains = [], []
    for piece in pieces:
        m = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)\s*=\s*(.+)", piece)
        if m and m[1] not in ("x", "y", "z", "t", "u", "v"):
            if m[1] in CONSTANTS or m[1] in FUNCTIONS: raise GeometryError("不能给数学常量或函数赋值。")
            names = [v for v in TOKEN.findall(m[2]) if re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', v)]
            if any(v in ('x','y','z','t','u','v') or (len(v)>1 and set(v) <= set('xyztuv')) for v in names):
                raise GeometryError('参数赋值不能依赖坐标或几何参数，即使代数约分后看似常数。')
            parameter = sp.Symbol(m[1], real=True)
            value = _expression(m[2], assignment_denominators, assignment_domains)
            if parameter in assignments and sp.simplify(assignments[parameter]-value) != 0:
                raise GeometryError(f'参数 {parameter} 有重复且不同的定义，不能用后一次赋值覆盖前面的条件。')
            assignments[parameter] = value
        else: remaining.append(piece)
    # Keep symbolic dependencies in the editable formula; only independent values
    # belong in the parameter editor.  For a=b+1,b=2, editing b must update a.
    dependent = {p: value for p, value in assignments.items() if value.free_symbols}
    for _ in range(len(dependent)):
        dependent = {p: value.subs(dependent, simultaneous=True) for p, value in dependent.items()}
    # Explicit assignments are constants; forward references are resolved safely.
    for _ in range(len(assignments)+1):
        progress = False
        for p, val in list(assignments.items()):
            val = val.subs(given)
            _numeric_function_budget(val)
            if not val.free_symbols:
                if not val.is_real or not val.is_finite: raise GeometryError(f"参数 {p} 不是有限实数。")
                if p in given and sp.simplify(given[p]-val) != 0: raise GeometryError(f"参数 {p} 有互相冲突的赋值。")
                given[p] = val
                assignments.pop(p)
                progress = True
            else: assignments[p] = val
        if not progress: break
    if assignments:
        raise GeometryError("参数赋值含未定义名称或循环依赖：" + "、".join(map(str, assignments)))
    if any(value != 0 and float(value) == 0 for value in given.values()):
        raise GeometryError('参数非零数值小于双精度可表示范围，请缩放坐标或参数后重试。')
    assignment_domains.extend([(-d*d, '<') for d in assignment_denominators])
    for e, op in assignment_domains:
        evaluated = sp.simplify(e.subs(given))
        _numeric_function_budget(evaluated)
        if evaluated.free_symbols:
            raise GeometryError('参数定义域缺少数值：'+'、'.join(sorted(map(str,evaluated.free_symbols))))
        if not bool(evaluated < 0 if op == '<' else evaluated <= 0):
            raise GeometryError('参数赋值不满足原始分母或函数定义域，不能约分忽略。')
    spec.parameters = {str(k): float(v) for k, v in given.items() if k not in dependent}
    if dependent:
        spec.metadata['derived_parameters'] = {str(k): str(v) for k, v in dependent.items()}
    equations: list[sp.Expr] = []
    relations: list[tuple[sp.Expr, str]] = []  # residual <[=] 0
    coordinate_assignments: dict[str, sp.Expr] = {}
    declared_coordinate_parameters: set[sp.Symbol] = set()
    all_denominators: list[sp.Expr] = []
    editable_relations: list[str] = []
    symbolic_parameter_used = False
    source_domains = list(assignment_domains)
    for piece in remaining:
        parts = re.split(r"(<=|>=|!=|=|<|>)", piece)
        if len(parts) < 3 or len(parts) % 2 != 1:
            raise GeometryError("每条公式需要明确的 =、<、<=、> 或 >=；暂不猜测自然语言含义。")
        if "!=" in parts: raise GeometryError("暂不支持不等于约束，请拆为明确的区域。")
        denoms = []
        source_exprs = [_expression(parts[i], denoms, source_domains) for i in range(0, len(parts), 2)]
        editable_exprs = [e.subs(dependent, simultaneous=True) for e in source_exprs]
        symbolic_parameter_used = symbolic_parameter_used or any(e.free_symbols & set(given) for e in editable_exprs)
        editable_relations.append(''.join(str(editable_exprs[i//2]) if i % 2 == 0 else parts[i] for i in range(len(parts))))
        exprs = [e.subs(given) for e in source_exprs]
        for expression in exprs:
            _numeric_function_budget(expression)
        denoms = [d.subs(given) for d in denoms]
        if any(d == 0 for d in denoms): raise GeometryError("参数代入后分母为零。")
        all_denominators.extend(d for d in denoms if d.free_symbols)
        missing_now = set().union(*(e.free_symbols for e in exprs)) - set(XYZ) - set(TP)
        if missing_now: raise MissingParameterValues(missing_now)
        if len(parts) == 3 and parts[1] == "=" and parts[0].strip() in "xyz" and len(parts[0].strip()) == 1:
            key = parts[0].strip()
            # Repeated coordinate equations can be compatible constraints,
            # e.g. x=y and x=z. Keep all equations for the actual solver.
            coordinate_assignments[key] = exprs[1]
            declared_coordinate_parameters.update(source_exprs[1].free_symbols & set(TP))
        for i in range(1, len(parts), 2):
            residual = exprs[(i-1)//2]-exprs[(i+1)//2]
            if residual.has(sp.sin,sp.cos,sp.tan,sp.asin,sp.acos,sp.atan,sp.sinh,sp.cosh):
                tangent_terms = residual.atoms(sp.tan)
                residual = sp.trigsimp(residual)
                if any(not residual.has(term) for term in tangent_terms):
                    raise GeometryError('正切化简会隐藏极点，当前不能可靠绘制这些定义域孔洞；请分段改写公式。')
            if residual.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I): raise GeometryError("公式包含零分母或非实数。")
            if parts[i] == "=":
                if any(d.free_symbols & set(XYZ) for d in denoms):
                    numerator, denominator = sp.fraction(sp.together(residual))
                    if denominator == 1 and any(d.free_symbols for d in denoms):
                        raise GeometryError("约去的坐标分母会丢失定义域，请改写成带明确域的表达式。")
                    try:
                        for d in denoms:
                            if not d.free_symbols: continue
                            remainder = sp.reduced(numerator, [d], *XYZ)[1]
                            if remainder.free_symbols or remainder == 0:
                                raise GeometryError("分母为零处存在定义域孔洞，请分段或改用参数式。")
                    except sp.PolynomialError as exc:
                        raise GeometryError("暂不支持含非多项式坐标分母的隐式方程。") from exc
                    residual = numerator
                equations.append(sp.expand(residual))
            else:
                if any(d.free_symbols & set(XYZ) for d in denoms):
                    raise GeometryError("含坐标分母的不等式须先按分母符号分段。")
                if parts[i] in (">", ">="): residual = -residual
                op = "<" if parts[i] in ("<", ">") else "<="
                if not residual.free_symbols:
                    if not bool(residual < 0 if op == '<' else residual <= 0):
                        raise GeometryError("常量不等式不成立，区域为空。")
                else:
                    relations.append((sp.expand(residual), op))
    # Capture function domains from AST *before* SymPy cancels them. This
    # preserves sqrt(x)**2, log(x)-log(x), exp(log(x)), sin(asin(x)), etc.
    for e, op in source_domains:
        original_guard = e.subs(dependent, simultaneous=True)
        if (original_guard.is_negative if op == '<' else original_guard.is_nonpositive):
            continue
        editable_relations.append(f'({original_guard}) {op} 0')
        symbolic_parameter_used = symbolic_parameter_used or bool(original_guard.free_symbols & set(given))
        e = sp.simplify(e.subs(given))
        _numeric_function_budget(e)
        if not e.free_symbols:
            if not bool(e < 0 if op == '<' else e <= 0):
                raise GeometryError('原始公式的函数定义域不成立。')
        else:
            relations.append((sp.expand(e),op))
    if equations and not any(e.free_symbols & set(TP) for e in equations):
        equations = _square_isolated_root_equations(equations,relations)
    if not equations:
        relations = _square_guarded_roots(relations)
    relations = list(dict.fromkeys(relations))
    if not equations and not relations: raise GeometryError("只有参数赋值，缺少几何定义。")
    if len(coordinate_assignments) == 3:
        free = set().union(*(e.free_symbols for e in coordinate_assignments.values()))
        substituted_equations = [sp.simplify(e.subs({XYZ[i]: coordinate_assignments[n] for i, n in enumerate('xyz')}, simultaneous=True)) for e in equations]
        if not (free & set(XYZ)) and all(e == 0 for e in substituted_equations):
            missing = free - set(TP)
            if missing: raise MissingParameterValues(missing)
            # A canonical point can still carry xyz constraints (e.g. a zero
            # radius closed ball). Evaluate these at the point before checking
            # parameter-domain syntax. For nonconstant parameterizations the
            # same substitution correctly turns x>=0 into a t/u/v constraint.
            substitutions = {XYZ[i]: coordinate_assignments[n] for i, n in enumerate('xyz')}
            parameter_relations = []
            for e, op in relations:
                restricted = sp.simplify(e.subs(substitutions, simultaneous=True))
                if not restricted.free_symbols:
                    if not bool(restricted < 0 if op == '<' else restricted <= 0):
                        raise GeometryError("参数式或空间点不满足附加约束，交集为空。")
                else:
                    parameter_relations.append((restricted, op))
            relations = parameter_relations
            if any(e.free_symbols-set(TP) for e, _ in relations):
                raise GeometryError("参数式的附加约束目前须直接使用参数 t、u 或 v 表示。")
            valid_parameters = free if free else declared_coordinate_parameters
            if any(not e.free_symbols.issubset(valid_parameters) or len(e.free_symbols) > 1 for e, _ in relations):
                raise GeometryError("参数域请使用实际参与坐标表达式的参数，并分别给出独立区间。")
            ranges = _ranges(relations, valid_parameters)
            if any(d.free_symbols for d in all_denominators):
                import math as _math
                from .geometry_engine import _interval
                parameter_box={p:ranges[str(p)] for p in TP if str(p) in ranges}
                for denominator in all_denominators:
                    interval=_interval(denominator,parameter_box)
                    if not all(_math.isfinite(v) for v in interval) or interval[0]<=0<=interval[1]:
                        raise GeometryError("参数分母在给定区间内可能为零；请避开极点或分段输入。")
            spec.parameter_ranges = ranges
            if any(op == '<' for _, op in relations):
                spec.warnings.append("参数区间含开端点；数值图形显示其极限位置，端点是否属于对象以原公式为准。")
                spec.metadata['open_parameter_endpoints'] = True
            spec.parametric = {n: str(coordinate_assignments[n]) for n in "xyz"}
            if not free:
                spec.kind, spec.title, spec.bounded = "point", "空间点", True
                spec.metadata["point"] = [_geometry_float(coordinate_assignments[n]) for n in "xyz"]
            elif len(free) == 1:
                p = next(iter(free))
                coords = list(coordinate_assignments.values())
                linear = all(sp.diff(e, p, 2) == 0 for e in coords)
                if linear:
                    if all(sp.diff(e, p) == 0 for e in coords): raise GeometryError("参数式方向为零，不能构成直线。")
                    spec.kind, spec.title = "line", "参数直线"
                else: spec.kind, spec.title = "curve", "参数曲线"
                if str(p) != "t":
                    spec.parametric = {n: str(e.subs(p, TP[0])) for n, e in coordinate_assignments.items()}
                    relations = [(e.subs(p, TP[0]), op) for e, op in relations]
                    if str(p) in ranges: ranges["t"] = ranges.pop(str(p))
                spec.bounded = all(math.isfinite(v) for v in ranges.get("t", (-math.inf, math.inf)))
                if spec.kind == "curve" and not spec.bounded:
                    raise GeometryError("非线性参数曲线需要明确的有限参数范围。")
                if linear:
                    spec.metadata["point"] = [_geometry_float(coordinate_assignments[n].subs(p, 0)) for n in "xyz"]
                    spec.metadata["direction"] = [_geometry_float(sp.diff(coordinate_assignments[n], p)) for n in "xyz"]
            elif len(free) == 2:
                if free != {TP[1], TP[2]}: raise GeometryError("参数曲面请使用 u、v 两个参数。")
                if not all(str(p) in ranges and all(math.isfinite(v) for v in ranges[str(p)]) for p in free):
                    raise GeometryError("参数曲面需要 u、v 的有限范围。")
                tangent_u = sp.Matrix([sp.diff(coordinate_assignments[n], TP[1]) for n in 'xyz'])
                tangent_v = sp.Matrix([sp.diff(coordinate_assignments[n], TP[2]) for n in 'xyz'])
                if all(sp.simplify(e) == 0 for e in tangent_u.cross(tangent_v)):
                    raise GeometryError("参数曲面退化为低维对象，请改用单参数或隐式表达式。")
                spec.kind, spec.title, spec.bounded = "surface", "参数曲面", True
            else:
                if any(not all(math.isfinite(v) for v in ranges.get(str(sym),(-math.inf, math.inf))) for sym in TP):
                    raise GeometryError("三参数实体需要 t、u、v 的三个有限范围。")
                coords=sp.Matrix([coordinate_assignments[n] for n in "xyz"])
                jacobian=coords.jacobian(TP)
                if any(e.free_symbols for e in jacobian):
                    from .geometry_engine import _triangular_volume_certificate
                    intervals=[ranges[str(p)] for p in TP]
                    if _triangular_volume_certificate(list(coords),TP,intervals) is None:
                        raise GeometryError("非线性三参数映射无法证明一一对应，可能折叠或退化；请改用区域不等式。")
                    spec.kind,spec.title,spec.bounded="solid","单调参数实体",True
                    spec.metadata["triangular_parameter_volume"]=True
                    spec.normalized="; ".join([f"{n}={v}" for n,v in spec.parametric.items()]+[f"({e}) {op} 0" for e,op in relations])
                    if symbolic_parameter_used:
                        spec.normalized="; ".join(editable_relations)
                    _finish_classification(spec)
                    spec.explanation=_explain(spec)+" 映射通过逐坐标严格单调性证明，不以采样点猜测是否折叠。"
                    return spec
                if jacobian.det().is_zero is not False:
                    raise GeometryError("三参数映射退化，不能确定三维体积。")
                offset=coords.subs(dict.fromkeys(TP,0))
                inverse=jacobian.inv()*(sp.Matrix(XYZ)-offset)
                translated=[f"({sp.expand(e.xreplace(dict(zip(TP,inverse))))}) {op} 0" for e,op in relations]
                projected=parse_math(";".join(translated),display_bounds=display_bounds)
                if projected.kind!="solid":
                    raise GeometryError("三参数约束未形成有体积的实体。")
                projected.original=original
                projected.metadata["affine_parameter_volume"]=True
                projected.title="仿射参数实体"
                return projected
            openness = {}
            for name, (lo, hi) in spec.parameter_ranges.items():
                p = sp.Symbol(name, real=True)
                flags = []
                for endpoint in (lo, hi):
                    flag = False
                    if math.isfinite(endpoint):
                        for e, op in relations:
                            if op == '<' and e.free_symbols == {p}:
                                try: flag = flag or abs(float(e.subs(p, endpoint))) < 1e-9
                                except (TypeError, ValueError): pass
                    flags.append(flag)
                openness[name] = flags
            spec.metadata['parameter_interval_open'] = openness
            spec.normalized = "; ".join([f"{n}={v}" for n, v in spec.parametric.items()] + [f"({e}) {op} 0" for e, op in relations])
            if symbolic_parameter_used:
                spec.normalized = '; '.join(editable_relations)
            _finish_classification(spec)
            spec.explanation = _explain(spec)
            return spec
    used = set().union(*(e.free_symbols for e in equations), *(e.free_symbols for e, _ in relations))
    missing = used - set(XYZ)
    if missing: raise GeometryError("缺少参数值或参数式不完整：" + "、".join(sorted(map(str, missing))))
    equations = [sp.factor(e) for e in equations if e != 0]
    if any(not e.free_symbols and e != 0 for e in equations): raise GeometryError("方程组互相矛盾，没有实数解。")
    clean = []
    for e, op in relations:
        if not e.free_symbols:
            valid = bool(e < 0) if op == "<" else bool(e <= 0)
            if not valid: raise GeometryError("不等式条件互相矛盾，区域为空。")
        else: clean.append((e, op))
    relations = clean
    # Opposite non-strict inequalities restrict dimension instead of creating
    # volume, including exact negative multiples of the same residual.
    consumed: set[int] = set()
    for i, (e, op) in enumerate(relations):
        if i in consumed: continue
        for j in range(i+1, len(relations)):
            if j in consumed:
                continue
            ratio = sp.cancel(relations[j][0]/e)
            if ratio.is_number and ratio.is_negative is True:
                if op == "<" or relations[j][1] == "<": raise GeometryError("严格不等式约束互相矛盾，区域为空。")
                equations.append(e)
                consumed.update((i, j))
                break
    relations = [r for i, r in enumerate(relations) if i not in consumed]
    # Proportional equations with unequal constants are inconsistent.
    for i, a in enumerate(equations):
        for b in equations[i+1:]:
            diff = sp.expand(a-b)
            if diff != 0 and not diff.free_symbols: raise GeometryError("方程组互相矛盾，没有实数解。")
    for e, op in relations:
        details = _quadratic_details(e)
        if details is not None:
            q, center, val = details
            if center is not None and q.is_positive_semidefinite:
                if val.is_positive or (val == 0 and op == "<"):
                    raise GeometryError("二次不等式没有实数解，区域为空。")
                if val == 0:
                    equations.extend(list(q * (sp.Matrix(XYZ)-sp.Matrix(center))))
    # Reduce positive/negative semidefinite zero-level equations before intersections.
    reduced = []
    for e in equations:
        details = _quadratic_details(e)
        if details is not None:
            q, center, val = details
            if center is not None and (q.is_positive_semidefinite or q.is_negative_semidefinite):
                if (q.is_positive_semidefinite and val.is_positive) or (q.is_negative_semidefinite and val.is_negative):
                    raise GeometryError("该二次方程没有实数解（空集）。")
                if val == 0:
                    source = _quadric_features(e)
                    if source is not None:
                        spec.metadata.setdefault('source_quadric_types',[]).append(source['quadric_type'])
                    reduced.extend(list(q * (sp.Matrix(XYZ)-sp.Matrix(center))))
                    spec.metadata['degenerate'] = True
                    continue
        reduced.append(e)
    equations = []
    for e in reduced:
        if e == 0: continue
        if any(sp.simplify(e/existing).is_number for existing in equations): continue
        equations.append(e)
    # Do not infer dimension from the number of syntactically distinct
    # equations. A multiple of an existing equation adds no constraint.
    # Remove one certified redundant equation at a time to preserve equivalence.
    for index in range(len(equations)-1, -1, -1):
        others = equations[:index] + equations[index+1:]
        if not others:
            continue
        try:
            # Linear redundancy is already handled by exact matrix rank;
            # retain its printed equations for stable normalized round trips.
            if sp.Poly(equations[index], *XYZ).total_degree() <= 1:
                continue
            remainder = sp.reduced(equations[index], others, *XYZ)[1]
        except sp.PolynomialError:
            continue
        if remainder == 0:
            equations.pop(index)
    if len(equations) > 1:
        try:
            common = sp.Poly(equations[0], *XYZ)
            for equation in equations[1:]:
                common = sp.gcd(common, sp.Poly(equation, *XYZ))
            if common.total_degree() > 0:
                raise GeometryError('多个方程存在公共因子，交集可能含不同维数的分量，不能可靠地当作交线；请拆分或简化公式。')
        except sp.PolynomialError:
            pass
    # Inequalities identically satisfied on an equality are redundant; a
    # strict inequality equal to zero there is an empty intersection. Leaving
    # these for floating clipping would erase valid surfaces due to roundoff.
    relations = _prune_relations(equations, relations)
    equations = _linear_feasibility(equations, relations, spec)
    relations = _prune_relations(equations, relations)
    if equations:
        if _linear_geometry(equations, spec): pass
        elif len(equations) == 1:
            spec.kind, spec.title = "surface", "隐式曲面"
            _classify_quadratic(equations[0], spec, relations)
        elif len(equations) == 2:
            spec.kind, spec.title = "curve", "曲面交线"
        else:
            raise GeometryError("三个及以上非线性方程的交集目前无法可靠分类，请简化或改用参数式。")
    elif relations:
        spec.kind, spec.title = "solid", "不等式限定区域"
        if any((_quadratic_details(e) is not None and _quadratic_details(e)[0].is_positive_definite) for e, _ in relations):
            spec.bounded = True
    else:
        raise GeometryError("恒等式没有限定几何对象，请补充有效方程或约束。")
    if not spec.equations:
        spec.equations = [str(e) for e in equations]
    spec.inequalities = [f"({e}) {op} 0" for e, op in relations]
    if spec.kind == "point":
        substitution = dict(zip(XYZ, spec.metadata["point"]))
        for e, op in relations:
            val = float(e.subs(substitution))
            if (op == "<" and val >= 0) or (op == "<=" and val > 1e-10):
                raise GeometryError("该点不满足附加约束，交集为空。")
    spec.normalized = "; ".join([f"{e}=0" for e in spec.equations] + spec.inequalities)
    if symbolic_parameter_used:
        spec.normalized = '; '.join(editable_relations)
    _finish_classification(spec,relations)
    spec.explanation = _explain(spec)
    return spec


def _explain(spec: GeometrySpec) -> str:
    if spec.kind == "point": return "该定义确定一个空间点，坐标为 " + str(tuple(spec.metadata["point"])) + "。"
    names = {"line": "一维直线", "plane": "二维平面", "surface": "三维空间中的二维曲面", "solid": "三维空间中的不等式区域", "curve": "三维空间中的曲线"}
    explanation = "该定义表示" + names.get(spec.kind, spec.title) + "。"
    if spec.kind == 'surface' and spec.metadata.get('quadric_type'):
        explanation = '该定义表示'+spec.metadata['quadric_type']+'。'
    def vector(values):
        return '(' + ', '.join(f'{v:.6g}' for v in values) + ')'
    if spec.kind == 'surface' and 'sphere_center' in spec.metadata:
        explanation = ('该定义表示球面，球心约为' + vector(spec.metadata['sphere_center'])
                       + f"，半径约为 {spec.metadata['sphere_radius']:.6g}。")
    if spec.kind == 'line' and 'point' in spec.metadata and 'direction' in spec.metadata:
        explanation += ('直线经过点' + vector(spec.metadata['point'])
                        + '，方向向量可取' + vector(spec.metadata['direction']) + '。')
    if spec.kind == 'plane' and 'plane_normal' in spec.metadata:
        explanation += '平面的法向量可取' + vector(spec.metadata['plane_normal']) + '。'
    tags = [tag for tag in spec.metadata.get('tags', []) if tag in ('二次曲面','柱面','旋转曲面')]
    if tags: explanation += '几何属性：' + '、'.join(dict.fromkeys(tags)) + '。'
    if '旋转曲面' in spec.metadata.get('support_surface_attributes',[]) and '旋转曲面' not in tags:
        explanation += '支撑曲面具有旋转对称性；尚未证明附加约束所取的部分具有同一旋转对称性。'
    if '柱面' in tags and spec.metadata.get('translation_invariant_directions'):
        explanation += '支撑柱面的母线方向可取'+vector(spec.metadata['translation_invariant_directions'][0])+'。'
    if 'rotation_axis_point' in spec.metadata:
        explanation += ('旋转轴经过点' + vector(spec.metadata['rotation_axis_point'])
                        + '，轴正方向约为' + vector(spec.metadata['rotation_axis_direction']) + '。')
    if spec.kind == 'solid':
        explanation += '该区域是所有不等式条件的公共部分。'
        explanation += ('已判定该区域有界。' if spec.bounded is True else
                        '已判定该区域无界。' if spec.bounded is False else '当前尚未判定该区域是否有界。')
    if spec.kind == 'solid':
        support_types = list(dict.fromkeys(item['type'] for item in spec.metadata.get('boundary_types',[])))
        if support_types:
            explanation += '约束对应的曲面类型：'+'、'.join(support_types)+'；不据此假设每个约束都构成实际边界。'
    if spec.parametric:
        if spec.parameter_ranges:
            flags = spec.metadata.get('parameter_interval_open', {})
            explanation += "参数范围：" + "；".join(f"{a:g} {'<' if flags.get(p, [False, False])[0] else '≤'} {p} {'<' if flags.get(p, [False, False])[1] else '≤'} {b:g}" for p, (a, b) in spec.parameter_ranges.items()) + "。"
        elif spec.kind == "line": explanation += "参数未限制，直线无限延伸。"
    if spec.inequalities and spec.kind != "solid": explanation += "仅显示满足附加不等式的部分。"
    if spec.metadata.get("degenerate"): explanation += "原二次方程已退化，按实际维度处理。"
    explanation += "显示范围只用于裁剪视图，不是数学边界。"
    return explanation
