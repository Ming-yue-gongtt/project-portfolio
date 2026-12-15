"""Separate clearly numbered subquestions without mixing their boundaries."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QuestionPart:
    number: int
    text: str
    formula: str | None
    explanation: str = ""
    unresolved_math: tuple[str, ...] = ()
    label: str | None = None


_MARK = re.compile(r"(?:^|(?<=[：:;；。\n]))[ \t]*[（(]\s*([1-9]\d?)\s*[）)]", re.M)
_TASK = re.compile(r"下列|分别|各小问|以下|^(?:计算|求|填空题|设|已知|把对|利用|化三重|选择|选用)")
_CHOICE = re.compile(r"选择题|正确的是|错误的是|哪一项|哪项|符合.?.?的是")
_DEPENDENT = re.compile(r"(?:第\s*[（(]?\d+[）)]?\s*[问小题]|同上|同前|如上|前一问|上一问|上述|此(?:区|曲|立)|该(?:区|曲|立)|如图)")
_DECLARE = re.compile(r"(?:[ΩΩΣSLΓC]|闭区域|整个边界曲面)\s*(?:是|为|由|[:：])")
_SHARED_OBJECT = re.compile(r"[,，]?\s*其中\s*([ΩΩΣSLΓC])\s*(?:分别)?(?:是|为|如下)?\s*$")
_DIRECTION = re.compile(r"逆时针|顺时针|有向|正向边界|负向边界")
_GLOBAL_GEOMETRY = re.compile(r"第一[卦象]限|第[二三四五六七八][卦象]限|半空间|内部|外部|位于|由[^。]{0,120}[xyz]\s*(?:\^\s*\d+\s*)?[=<>≤≥][^。]*所围")
_FIELD_ONLY = re.compile(r"(?:向量场[^。]{0,20}的(?:散度|梯度|旋度)|全微分方程|通解)")


def split_numbered(text):
    """Require consecutive numbering and a task introduction, not numeric literals."""
    from .exercise_ocr import clean_question_text
    stem = clean_question_text(text)
    marks = list(_MARK.finditer(stem))
    if not 2 <= len(marks) <= 20 or [int(m[1]) for m in marks] != list(range(1, len(marks)+1)):
        return None
    intro = stem[:marks[0].start()].strip().rstrip("：:")
    if not _TASK.search(intro) or _CHOICE.search(intro):
        return None
    parts = [stem[m.end():marks[i+1].start() if i+1 < len(marks) else len(stem)].strip(" 。;；\n")
             for i,m in enumerate(marks)]
    if not all(parts):
        return None
    return intro, parts


def _syntactic_model_kind(formula):
    """Classify an already converted formula without picking parameter values."""
    from .problem_parser import BOUNDARY_PREFIX, NORMAL_SUFFIX, RADIAL_NORMAL_SUFFIX
    from .math_parser import _split, normalize_math
    if BOUNDARY_PREFIX.match(formula) or NORMAL_SUFFIX.search(formula) or RADIAL_NORMAL_SUFFIX.search(formula):
        return "surface"
    normalized=normalize_math(formula)
    standalone=[line for line in _split(normalized) if re.search(r'(?<![<>])=(?!=)',line)]
    if not standalone:return "solid"
    if len(standalone)==1:
        lhs,rhs=standalone[0].split('=',1)
        lhs=lhs.strip()
        coord_set=set(re.findall(r'(?<![A-Za-z_])[xyz](?![A-Za-z_])',lhs+' '+rhs))
        if lhs in ('x','y','z') and not re.search(r'(?<![A-Za-z_])[tuv](?![A-Za-z_])',rhs):
            return "surface"
        if len(coord_set)>=2:
            return "surface"
    if len(standalone)==3 and all(re.fullmatch(r'[xyz]\s*',row.split('=',1)[0]) for row in standalone):
        vars_=set(re.findall(r'(?<![A-Za-z_])[tuv](?![A-Za-z_])',' '.join(standalone)))
        return {1:'curve',2:'surface',3:'solid'}.get(len(vars_))
    return None


def _numbered_named_boundary(intro,parts):
    """Inherit just the same named integration path, never a sibling's conditions."""
    from .text_conversion import _named_rectangle_boundary_scope
    from .spec import GeometryError
    try:
        scope=_named_rectangle_boundary_scope(intro)
    except (ValueError,TypeError,GeometryError,SyntaxError,ArithmeticError):
        return ()
    if not scope:return ()
    formula,explanation,_,label=scope
    # Every part must visibly name this path, with no new geometric target.
    # Lowercase script ell and narrow iota can occur for the same glyph but
    # never suffice as the only evidence that a given part uses this label.
    forms={label}
    if label=='L':forms.update(('ι','ℓ','ⅼ'))
    for body in parts:
        if (_DECLARE.search(body) or _DEPENDENT.search(body)
                or re.search(r"边界|曲线|位于|投影|旋转|方向|裁去|其中|另取|换成|平面|沿|再取|反向|逆时针|顺时针",body)):
            return ()
        draws=re.findall(r"[∮∫]\s*_?\s*([A-ZΓιℓⅼ])",body)
        if label not in draws or any(q not in forms for q in draws):
            return ()
    return tuple(QuestionPart(i,body,formula,explanation,label=label)
                 for i,body in enumerate(parts,1))


def _explained_non_geometric_part(text):
    """Keep unresolved subquestions without hiding the ones that have geometry."""
    s=re.sub(r"\s+","",text)
    if re.search(r"球面|锥面|抛物面|柱面|交线|公式为|所围成|取第一",s):return ""
    if re.search(r"已知曲面[ΣS]的面积为[A-Za-z0-9.]+[,，]则",s):
        return "这一问只给曲面面积，没有给曲面形状或边界。"
    if re.search(r"[∬∫][ΣS].{1,65}dS=[∬∫]D_(?:x_y|y_z|x_z).{1,80}d[xyz]d[xyz]$",s):
        return "这是一般的投影积分公式，投影区域没有给出具体边界。"
    if re.search(r"[LΓC]为任(?:一|意)[^。]{0,60}(?:闭合曲线|闭曲线|封闭曲线|路径)",s):
        return "题面允许多条路径，没有指定唯一的曲线形状。"
    return ""


def convert_numbered(text):
    """Retain unresolved siblings and never fall back to the combined transcript."""
    from .exercise_ocr import _decode_region, _REL, _CN_DASH
    split = split_numbered(text)
    if split is None:
        return ()
    intro, parts = split
    if same_path:=_numbered_named_boundary(intro,parts):
        return same_path
    shared = _SHARED_OBJECT.search(re.sub(r"\s*[（(]图\s*[0-9.\-–—]+\s*[）)]\s*$","",intro))
    # Free-standing task boilerplate can provide intent but never numerical
    # coefficients or relations. Shared boundaries need human confirmation.
    volume_task = bool(re.search(r"三重积分|立体的(?:体积|质心)|积分区域\s*[ΩΩ]", intro))
    surface_task = bool(re.search(r"曲面积分|曲面[^。]*通量", intro))
    planar_task = bool(re.search(r"曲线[^。]*所围成的图形的面积", intro))
    answer = []
    for i, part in enumerate(parts, 1):
        trace = {}
        conversion = None
        if not _DEPENDENT.search(part) and not _FIELD_ONLY.search(intro) and not _GLOBAL_GEOMETRY.search(intro):
            body=re.sub(r"(?<=[+\-−*/(=])\s*\n\s*(?=[xyz0-9√(])","",part)
            if not _DECLARE.search(body):
                if volume_task and _REL.search(body.translate(_CN_DASH)):
                    if ("所围" in intro or "围成" in intro) and not re.search(r"外侧|公共部分|另外|或|位于|截去|其中|不是",body):
                        # Inherit the explicit “surfaces enclose a solid”
                        # instruction, never a condition from another part.
                        body = "其中 Ω 由 " + body.strip("。；;") + " 所围成的立体"
                    else:
                        body = "求下列立体的体积，其中 Ω 为：" + body
                elif shared:
                    body = f"其中 {shared[1]} 为 " + body
                elif planar_task:
                    body = "求曲线所围成的平面区域：" + body
            try:
                explicit_intent = (
                    _DECLARE.search(body) or shared or volume_task or surface_task or planar_task
                    or re.search(r"曲线|直线段|抛物线|所围|圆周|截得", part)
                )
                conversion = _decode_region(body,trace) if explicit_intent else None
                direction_of_curve=lambda text:_DIRECTION.search(re.sub(r"有向(?:空间)?曲面", "",text))
                if conversion and not surface_task and (direction_of_curve(part) or direction_of_curve(intro)):
                    # A path traversal and a surface normal are distinct.
                    # Preserve an explicit traversal when this is a curve.
                    if not re.search(r"走向|方向|起点|逆时针|顺时针|(?m:^x\s*=.*\bt\b)", conversion.formula):
                        conversion = None
                # Don't expose a filled solid when the explicitly named target
                # is only a surface (or vice versa for a volume integral).
                if conversion and (surface_task or volume_task or re.search(r"边界曲面|表面的外侧",part)):
                    from .problem_parser import parse_problem
                    from .spec import MissingParameterValues
                    try:
                        spec = parse_problem(conversion.formula)
                    except MissingParameterValues:
                        # No placeholder values are generated: the question
                        # stays in its original typed, editable symbolic form.
                        kind = _syntactic_model_kind(conversion.formula)
                    else:
                        kind = spec.kind
                    if ((surface_task or re.search(r"边界曲面|表面的外侧",part)) and kind not in ("surface","plane")
                            or volume_task and kind != "solid"):
                        conversion = None
                    elif surface_task and re.search(r"表面的外侧|的[上下内外]侧|朝[上下内外]|指向[上下内外]",part):
                        if not re.search(r"法向|边界曲面|(?m:^x\s*=.*\bu\b)",conversion.formula):
                            conversion = None
            except (ValueError, RuntimeError, SyntaxError, TypeError, ArithmeticError) as exc:
                # Missing symbols remain editable only if already recovered;
                # never bypass the kind gate when expected type was explicit.
                conversion = None
                trace.setdefault("unresolved_math",[]).append(str(exc))
        answer.append(QuestionPart(i,part,conversion.formula if conversion else None,
                                   conversion.explanation if conversion else _explained_non_geometric_part(part),
                                   tuple(trace.get("unresolved_math",()))))
    return tuple(answer)


def convert_related_spherical_surfaces(text):
    """Expose two explicitly named surfaces separately, never intersect by default."""
    from .exercise_ocr import clean_question_text,_CN_DASH,_normalize_relation,_geo_expr
    from .math_parser import XYZ
    import sympy as sp
    s=clean_question_text(text).translate(_CN_DASH)
    m=re.search(r"(?<![A-Za-z])[ΣS]\s*(?:为|是)\s*(上半球面|下半球面|球面)\s*"
                r"([A-Za-z0-9.*/^+\-(){}\s]+?)\s*=\s*([A-Za-z0-9.*/^+\-(){}\s]+?)"
                r"(?:\s*\(\s*(z\s*(?:>=|<=|>|<)\s*0)\s*\))?\s*[,;]\s*"
                r"(?:曲面\s*)?([ΣS])\s*[_₁1]\s*(?:为|是)\s*(?:其|曲面\s*[ΣS])\s*"
                r"(上半球面|下半球面|在第一[卦象]限(?:中|内)(?:的)?部分)\s*(?=[,;。]|$)",s)
    if not m or re.search(r"除去|并集|旋转|外侧|内侧|视效|投影",s[:s.find('则',m.end()) if '则' in s[m.end():] else len(s)]):
        return ()
    role,field,level,stated,name,slice_kind=m.groups()
    try:
        eq=_normalize_relation(field+'='+level)
        left,right=(_geo_expr(k) for k in eq.split('='))
    except (ValueError,TypeError,ArithmeticError,SyntaxError):
        return ()
    if left!=sum(v*v for v in XYZ) or right.free_symbols&set(XYZ) or right.is_positive is False:
        return ()
    if stated and (role=='球面' or ('上' in role)!=('>' in stated)):
        return ()
    root=[eq]
    if role!='球面':
        root.append('z >= 0' if role=='上半球面' else 'z <= 0')
    if stated:
        root[-1]=stated
    helper=root.copy()
    if slice_kind in ('上半球面','下半球面'):
        if role!='球面' and role!=slice_kind:return ()
        if role=='球面':helper.append('z >= 0' if slice_kind=='上半球面' else 'z <= 0')
    else:
        if role=='下半球面':return ()
        helper.extend(['x >= 0','y >= 0'])
        if role=='球面':helper.append('z >= 0')
    return (QuestionPart(1,f'{name}：{role}',"; ".join(root),"单独保留题干第一张曲面。",label=name),
            QuestionPart(2,f'{name}₁：{slice_kind}',"; ".join(helper),"第二张是明确限定的曲面片；不会覆盖第一张。",label=name+"₁"))


def convert_related_radial_domains(text):
    """Separate a named ball/domain and its separately declared planar disk."""
    from .exercise_ocr import clean_question_text,_CN_DASH
    from .math_parser import XYZ,_expression,normalize_math
    import sympy as sp
    clean=clean_question_text(text).translate(_CN_DASH)
    if re.search(r"并集|交集|差集|补集|旋转|挖|另取|作差",clean):return ()
    parsed=list(re.finditer(r"([ΩD])\s*\(\s*([a-zA-Z])\s*\)\s*=\s*\{\s*\((x\s*,\s*y(?:\s*,\s*z)?)\)"
                            r"\s*[|∣]\s*([^{}]{4,120})\}",clean))
    if len(parsed)!=2 or ''.join(sorted(m[1] for m in parsed))!='DΩ' or parsed[0][2]!=parsed[1][2]:return ()
    symbol=sp.Symbol(parsed[0][2],real=True)
    if symbol in (set(XYZ)|{sp.Symbol('u',real=True),sp.Symbol('v',real=True)}):return ()
    alias='T' if str(symbol)=='t' else str(symbol)
    r=[]
    for id,m in enumerate(parsed,1):
        planar=m[1]=='D'
        axes=m[3].replace(' ','')
        if axes!=('x,y' if planar else 'x,y,z'):return ()
        body=normalize_math(m[4])
        atoms=re.split(r"(<=|<)",body)
        if len(atoms)!=3:return ()
        l,rr=_expression(atoms[0]),_expression(atoms[2])
        if l!=sum(q*q for q in XYZ[:(2 if planar else 3)]) or rr!=symbol**2:return ()
        f=("z = 0; " if planar else "")+f"{'x^2+y^2' if planar else 'x^2+y^2+z^2'} {atoms[1]} {alias}^2; {alias}^2 > 0"
        text0=f'{m[1]}({m[2]})：'+("平面圆域" if planar else "空间球域")
        exp="两个具名区域单独保留，不改成它们的交集。"
        if alias!=str(symbol):exp+=f"题面长度 {symbol} 在本工具的参数栏叫 {alias}。"
        r.append(QuestionPart(id,text0,f,exp,label=f'{m[1]}({m[2]})'))
    return tuple(r)


def convert_quadric_perpendicular_tangent_sections(text):
    """Derive a specified tangent locus and its separately named graph side."""
    import sympy as sp
    from .exercise_ocr import clean_question_text,_CN_DASH
    from .math_parser import XYZ,normalize_math,_expression
    from .spec import GeometryError
    from .problem_parser import parse_problem
    s=clean_question_text(text).translate(_CN_DASH)
    if re.search(r"并集|投影|朝向|内侧|外侧|顺时针|逆时针|再截|另外|两部分|另一条|分别|可任选",s):return ()
    m=re.search(r"设\s*([A-Z])\s*是\s*椭球面\s*([A-Z])\s*[:：]\s*([^=。,，;；]{3,105})"
                r"\s*=\s*([^=。,，;；]{1,60})\s*上的动点[,，]\s*若\s*([A-Z])\s*在点\s*([A-Z])"
                r"\s*处的切平面与\s*([xyz])[Oo0]([xyz])\s*(?:平)?面垂直\s*[,，]\s*求(?:点)?\s*([A-Z])\s*的轨迹\s*([A-Z])",
                s)
    if not m or m[1]!=m[6] or m[1]!=m[9] or m[2]!=m[5] or m[7]==m[8]:return ()
    later=s[m.end():]
    side=re.search(r"其中\s*[ΣS]\s*是\s*椭球面\s*"+m[2]+r"\s*位于曲线\s*"+m[10]+r"\s*([上下])方的部分\s*[。.]?$",later)
    if not side:return ()
    # Above/below is unambiguous for xOy and z. Do not assume a
    # positive direction from the viewer in the other two coordinate planes.
    if set(m.group(7,8))!={'x','y'}:return ()
    try:
        a,b=map(normalize_math,m.group(3,4))
        if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",q) for q in (a,b)):return ()
        f=sp.expand(_expression(a)-_expression(b))
        if f.free_symbols!=set(XYZ) or sp.Poly(f,*XYZ).total_degree()!=2:return ()
        H=sp.hessian(f,XYZ)/2
        if all(H[:i,:i].det().is_positive is True for i in (1,2,3)):
            pass
        elif all((-H)[:i,:i].det().is_positive is True for i in (1,2,3)):
            f=-f;H=-H
        else:return ()
        origin=dict.fromkeys(XYZ,0)
        center=-H.inv()*sp.Matrix([sp.diff(f,w).subs(origin) for w in XYZ])/2
        if f.subs(dict(zip(XYZ,center)),simultaneous=True).is_negative is not True:return ()
        height=XYZ[2]; g=sp.diff(f,height)
        if sp.diff(g,height).is_positive is not True:return ()
        render=lambda e:sp.sstr(e).replace('**','^')
        parent=render(f)+" = 0; "; plane=render(g)
        formulas=(parent+plane+" = 0",parent+plane+(" >= 0" if side[1]=='上' else " <= 0"))
        if parse_problem(formulas[0]).kind not in ('curve','line') or parse_problem(formulas[1]).kind!='surface':return ()
    except (GeometryError,ValueError,TypeError,ArithmeticError,SyntaxError):return ()
    return (
        QuestionPart(1,m[10]+'：垂直切平面的切点轨迹',formulas[0],
                     '切平面的法向量是椭球方程的梯度，与 z 轴点积为零，因此其 z 偏导为零。',label=m[10]),
        QuestionPart(2,'Σ：椭球的指定部分',formulas[1],
                     '在每个垂直截面里，偏导的符号精确区分上支和下支；保留题面选定的一侧。',label='Σ'),
    )


def convert_tangent_centers_sphere_cap(text):
    """Expose the general nested cap and the explicitly requested extremum."""
    from .exercise_ocr import clean_question_text,_CN_DASH
    s=clean_question_text(text).translate(_CN_DASH)
    s=re.sub(r'(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])','',s)
    h=re.fullmatch(r"已知球\s*([A-Z])\s*的半径为\s*([A-Za-z])\s*[,，]\s*另一半径为\s*([A-Za-z])\s*的球\s*([A-Z])"
                   r"\s*的中心在球\s*([A-Z])\s*的表面上\s*\(\s*([A-Za-z])\s*<\s*2\s*([A-Za-z])\s*\)"
                   r"\s*[。.]*\s*\(1\)\s*求球\s*([A-Z])\s*被夹在球\s*([A-Z])\s*内部的表面积"
                   r"\s*[,;；。]\s*\(2\)\s*问\s*([A-Za-z])\s*为何值时这表面积最大\s*[?？]"
                   r"\s*并求最大表面积的值\s*[。.]?$",s)
    if not h:return ()
    outside,R,r,inside,again,rg,Rg,what,within,variable=h.groups()
    if outside==inside or outside!=again or outside!=within or what!=inside:return ()
    if R==r or R!=Rg or r!=rg or r!=variable or any(k in 'xyzuvt' for k in (R,r)):return ()
    cap=f"(x-{R})^2+y^2+z^2 = {r}^2; x <= {R}-{r}^2/(2*{R}); 0 < {r} < 2*{R}"
    max_cap=f"(x-{R})^2+y^2+z^2 = 16*{R}^2/9; x <= {R}/9; {R} > 0"
    return (
        QuestionPart(1,'一般半径下的球冠',cap,
                     '球心的绝对位置不影响面积：把外球球心放在原点、另一球球心放在 x 轴上。只取另一球的曲面，不封平面。',label='一般球冠'),
        QuestionPart(2,'面积最大的球冠',max_cap,
                     '端高为 r-r²/(2R)，球冠面积为 2πr²-πr³/R，在 0<r<2R 时最大点是 r=4R/3。',label='最大面积的球冠'),
    )


def convert_declared_sphere_with_planar_disk(text):
    """Separate a stated oriented sphere and a distinct named reference disk."""
    from .exercise_ocr import clean_question_text
    from .math_parser import normalize_math
    raw=normalize_math(clean_question_text(text)).replace("**","^")
    m=re.search(r"[ΣS]\s*是\s*球面\s*x\^2\s*\+\s*y\^2\s*\+\s*z\^2\s*=\s*([A-Za-z])\^2\s*的(外|内)侧"
                r"\s*[,，]\s*(D(?:_?xy|ₓᵧ))\s*(?:是|为)\s*x[0oO]y\s*面上\s*的(?:圆盘|圆域)"
                r"\s*x\^2\s*\+\s*y\^2\s*<=\s*\1\s*(\^?)2\s*[,，]\s*(?=下列|试问|求|计算)",raw)
    if not m or m[1] in 'xyzuvt' or re.search(r"再切|另外|取交集|相交成|另设",raw[m.start():m.end()]):return ()
    radius=m[1]
    sphere=QuestionPart(1,"球面：给定法向",f"x^2+y^2+z^2 = {radius}^2; {radius}^2 > 0; 法向:{m[2]}",
                        "保留所指定的球面朝向。",label='Σ')
    if not m[4]:
        return (sphere,QuestionPart(2,"xOy 面上的参考圆盘",None,
                      "圆盘右边的 2 是否为平方尚不能确认，请核对原图；没有直接套用球面半径。",
                      (f"{radius}2",),label=m[3]))
    return (sphere,
        QuestionPart(2,"xOy 面上的参考圆盘",f"z = 0; x^2+y^2 <= {radius}^2; {radius}^2 > 0",
                     "这是单独的圆盘，不把它和球面的交线当作所求。",label=m[3]))


def convert_named_objects(text):
    """The same named-object interpretation for OCR and corrected manual text."""
    from .spec import GeometryError
    for convert in (convert_related_radial_domains,convert_related_spherical_surfaces,
                    convert_quadric_perpendicular_tangent_sections,
                    convert_tangent_centers_sphere_cap,
                    convert_declared_sphere_with_planar_disk):
        try:
            if result:=convert(text):
                return result
        except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):
            continue
    return ()
