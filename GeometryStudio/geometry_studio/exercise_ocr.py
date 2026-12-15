"""Conservative question-stem extraction for printed math exercise screenshots."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import re
import unicodedata

import numpy as np
import sympy as sp

from .math_parser import XYZ, _expression, _split, normalize_math
from .spec import GeometryError
from .text_conversion import explicit_text_conversion, bounded_quadratic_graph_pair, parabolic_strip_cap, _out

x,y,z=XYZ
XY2=x*x+y*y
XYZ2=XY2+z*z
_CHN=r"[\u3400-\u9fff]"
_REL=re.compile(r"<=|>=|!=|=|<|>")
_PARAM=re.compile(r"(?<![A-Za-z0-9])([a-zA-Z][A-Za-z0-9]*)")
_HEAD=re.compile(r"(?:例\s*[\d一二三四五六七八九十]|(?:^|[.)）]\s*)\d{1,2}\s*[.、．)）]?\s*(?:已知|设|若|求|计算|将))")
_ANS=re.compile(r"^\s*(?:解(?:[：:\s]|$|[∫∬∭]|令|法|析|此|由|设|作|物|体|v|[A-Z]=)|答案[：:]|解析[：:])",re.I)
# Printed handouts may put citation and hints immediately after a
# question. These are layout markers, never sources of geometric conditions.
_SOURCE=re.compile(r"^\s*(?:出\s*处|来\s*源|参考(?:教材|文献)|答\s*案\s*[/／]\s*提\s*示|参考答案|解题提示)\s*(?:[:：]|$)")
_PRINTED_QUESTION=re.compile(r"^\s*\d{1,3}\s*[-－—–]\s*\d{1,4}\s*[【\[〔(（]?\s*(?:例题|习题|练习|试题)\s*[】\]〕)）]?\s*")
_INLINE_FOOTER=re.compile(r"(?:^|(?<=[\s。；;]))(?:出\s*处|来\s*源|答\s*案(?:\s*[/／]\s*提\s*示)?|解题提示|参考答案|解|解析)\s*[:：]")
_SECOND_PRINTED=re.compile(r"(?<![\dA-Za-z])\d{1,3}\s*[-－—–]\s*\d{1,4}\s*[【\[〔(（]?\s*(?:例题|习题|练习|试题)\s*[】\]〕)）]")
_ANCHOR=re.compile(r"[ΩΩD]\s*=\s*\{\s*\(|其中|(?:若|设)?\s*[ΩΩ]\s*[:：]|(?:是|为)?由(?:曲面|抛物面|平面|曲线|两个|两|[ xyzXYZ(（])|(?:球体|曲面|抛物面).{0,150}位于|的公共部分|(?:Σ|Γ)\s*(?:为|是|:)|所截得的部分|曲线段|的全表面")
_SHORT_REGION=re.compile(r"^[\s(]*[\u03a9\u2126]\s*(?:\u4e3a|\u662f|\u7531|[:\uff1a])")
_TAIL=re.compile(r"所?围成|所围(?!绕)|的?公共部分|之间的部分|所确定的区域|求该曲面|的面积|交线|所截(?:得|出)的部分|全表面|整个表面")
_SIDE=re.compile(r"\(\s*([a-zA-Z])\s*((?:<=|>=|<|>))\s*0\s*\)")
_CN_DASH=str.maketrans({'≤':'<=','≥':'>=','≠':'!=','＜':'<','＞':'>','﹤':'<','﹥':'>','－':'-','−':'-','﹣':'-','；':';','，':',','．':'.',
                       '、':',','＋':'+','＝':'=','（':'(','）':')','²':'^2','³':'^3','Ω':'Ω','π':'pi'})

@dataclass
class ReadRow:
    box: tuple
    text: str
    glyphs: tuple=()
    verified_baseline_division: bool=False

    @property
    def cy(self):return (self.box[1]+self.box[3])/2

    @property
    def h(self):return max(1,self.box[3]-self.box[1])

@dataclass
class Exercise:
    formula: str
    explanation: str
    stem: str
    geometry_evidence: str | None = None

def _row_box(poly):
    arr=np.asarray(poly)
    return tuple(map(int,(*np.min(arr,axis=0),*np.max(arr,axis=0))))

def _ordered(rows):
    groups=[]
    for row in sorted(rows,key=lambda r:r.cy):
        best=None
        for group in reversed(groups[-4:]):
            ref=max(group,key=lambda r:r.h)
            inter=min(ref.box[3],row.box[3])-max(ref.box[1],row.box[1])
            if (abs(ref.cy-row.cy)<=.38*max(ref.h,row.h)
                    or inter>=.60*min(ref.h,row.h)):
                best=group;break
        if best is None:groups.append([row])
        else:best.append(row)
    return [sorted(g,key=lambda r:r.box[0]) for g in groups]

def _row_raw(rows):
    return "\n".join(" ".join(r.text for r in g) for g in _ordered(rows))

def _handout_question(rows,width):
    """Delimit one printed question without using its number or its answer."""
    groups=_ordered(rows)
    left=lambda g:g[0].box[0]<width*.34
    banners=[]
    if sum(len(_SECOND_PRINTED.findall(" ".join(r.text for r in g))) for g in groups)>1:
        return [],True
    for g in groups:
        if not left(g):
            continue
        merged=" ".join(r.text for r in g)
        if match:=_PRINTED_QUESTION.match(merged):
            banners.append((g,match.end()))
    footers=[g for g in groups if _INLINE_FOOTER.match(" ".join(r.text for r in g))]
    # A generic “解:” is common on slides, which need their original
    # left-column/figure separation. Only dedicated handout markings
    # may select this paragraph-mode path without an explicit banner.
    if not banners and not any(_SOURCE.match(" ".join(r.text for r in g)) for g in footers):
        return None
    if len(banners)>1:
        return [],True
    origin,consumed=(banners[0] if banners else (None,0))
    if origin is None:
        before=[g for g in groups if left(g) and re.search(_CHN," ".join(r.text for r in g)) and
                any(f[0].cy>g[0].cy+.45*g[0].h for f in footers) and g not in footers]
        if not before:
            return [],False
        origin=before[0]
    start=groups.index(origin)
    end=min([groups.index(g) for g in footers if groups.index(g)>start] or [len(groups)])
    stem=[]
    for g in groups[start:end]:
        joined=" ".join(r.text for r in g)
        if _SOURCE.match(joined) or _ANS.match(joined):
            break
        remaining=consumed if g is origin else 0
        footer=_INLINE_FOOTER.search(joined)
        upto=footer.start() if footer else len(joined)
        pos=0
        for r in g:
            a=max(0,remaining-pos)
            b=max(0,min(len(r.text),upto-pos))
            text=r.text[a:b].strip()
            pos+=len(r.text)+1
            if text:
                stem.append(ReadRow(r.box,text,r.glyphs if text==r.text else ()))
        if footer:
            break
    return stem,False


def clean_question_text(text):
    """Drop clearly labelled metadata, without deleting uncertain math."""
    lines=[]
    for row in text.splitlines():
        if _SOURCE.match(row) or _ANS.match(row):
            break
        footer=_INLINE_FOOTER.search(row)
        row=_PRINTED_QUESTION.sub("",row[:footer.start()] if footer else row)
        if row.strip():
            lines.append(row.strip())
        if footer:
            break
    return "\n".join(lines)


def _explicitly_unspecified(text):
    # Only classify absence when the wording says the path/shape is
    # arbitrary or unknown, rather than assuming every failed parse is
    # missing data. An explicit relation takes precedence.
    if _REL.search(text.translate(_CN_DASH)) or re.search(r"连接|交线|半径|球心|所围成",text):
        return False
    return bool(re.search(r"(?:任意|未知|未指定|未给出|不指定)(?:一条|的|一个)?[\s]*(?:分段光滑)?(?:曲线|路径|曲面|区域)",text))


def _no_concrete_geometry_task(text):
    """Only direct symbolic/theory requests, never a merely failed parse."""
    s=clean_question_text(text).strip()
    s=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",s)
    if not s:return False
    if re.search(r"围成|球面|球体|柱面|锥面|抛物|沿|绕|三角形|圆周|区域|轨迹|作图|画|图像|曲面\s*[ΣS]\s*(?:是|为|:)|曲线\s*[LΓC]\s*(?:是|为|:)",s):
        return False
    # A problem can both request a function and name the surface used
    # to define one of its constants; diagnose the entire stem, not its last clause.
    if re.search(r"[ΣSΩΩDΓLC]\s*(?:是|为|[:：])\s*(?:曲面|平面|曲线|区域|立体|边界|[xyz]\s*[=<>≤≥])",s):
        return False
    exact=(re.search(r"全微分(?:方程)?|求[^。]{0,12}通解|让\s*du\s*=\s*w",s)
           and re.search(r"验证|确定|判别|求出|判断|全微分方程|求[^。]{0,40}函数",s))
    identities=(re.match(r"(?:试证|证明|验证)\s*[:：]?\s*[Δ∆∇]",s) and "=" in s)
    field_only=re.match(r"(?:计算|求)(?:下列|以下|给定|该)?(?:向量|矢量)场[^。;；]{0,32}的(?:散度|旋度|梯度)\s*[:：]?",s)
    return bool(exact or identities or field_only)


def _unselected_upper_sector(text):
    """Return both legitimate x-axis rays when the sole sector choice is absent."""
    from .text_conversion import _math, _out
    s=text.translate(_CN_DASH)
    if re.search(r"第一象限|第二象限|正半轴|负半轴|x\s*(?:>=|<=|>|<|≥|≤)\s*0|内角|较小|较大|不包含|外部",s):
        return ()
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:由)?\s*y\s*=\s*√\s*\(([^()]{4,72})\)\s*[,，、]\s*"
                r"y\s*=\s*([^;；,，、。]{1,36}?)\s*(?:及|和|与)\s*x\s*轴\s*所围成\s*(?:的)?\s*扇形(?:区域)?"
                r"(?:的)?(?:整个)?边界(?:曲线)?\s*[。.]?$",s)
    if not m:return ()
    try:
        from .math_parser import _expression
        radicand=_normalize_relation(m[1])
        if not re.fullmatch(r"[A-Za-z0-9.^*() +\-]{4,72}",radicand):return ()
        r2=sp.expand(_expression(radicand)+x*x);g=_math(m[2]);slope=sp.simplify(g/x)
        if slope.free_symbols or slope.is_nonzero is not True or sp.expand(g-slope*x)!=0:return ()
        if not r2.free_symbols and r2.is_positive is True:
            radius=sp.sqrt(r2);guard=""
        elif r2.is_Pow and r2.exp==2 and r2.base.is_Symbol and re.fullmatch(r"[A-Za-z]",str(r2.base)) and str(r2.base) not in "xyzuvt":
            radius=sp.Abs(r2.base);guard=f"; {r2.base}^2 > 0"
        else:return ()
        alpha=sp.atan(slope)
        if alpha.has(sp.atan):alpha=sp.Float(float(alpha),17)
        if slope.is_negative is True:
            # Of the two antipodal line rays only the upper one enters
            # the semicircle; its polar angle lies between pi/2 and pi.
            alpha=sp.pi+alpha
        t=sp.Symbol('t',real=True);rise=(t-1+sp.Abs(t-1))/2;fall=(t-2+sp.Abs(t-2))/2
        r=radius*(t-rise-fall)
        result=[]
        for lo,hi in ((sp.S.Zero,alpha),(alpha,sp.pi)):
            theta=lo+(hi-lo)*(rise-fall)
            result.append(f"x = {_out(r*sp.cos(theta))}; y = {_out(r*sp.sin(theta))}; z = 0; 0 <= t <= 3"+guard)
        return tuple(result)
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
        return ()


def _unbounded_parabolic_strip(text):
    """Certify an escape curve rather than inventing a finite clipping plane."""
    s=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"不等式|上界|下界|取到|限制为|部分|以及|另外|截去|投影",s):return ()
    m=re.search(r"[ΩΩ](?:是|为)?由曲面z=(\d*)y\^2[,，、]z=(\d*)y\^2\(y>0\)[,，]"
                r"平面z=(\d*)x[,，、]z=(\d*)x[,，、]z=0所[围国](?:成)?"
                r"(?:(?:的)?(?:闭区域|立体|区域))?[,，。](?:计算|求|$)",s)
    if not m:return ()
    a,b,al,be=[int(v or '1') for v in m.groups()]
    if min(a,b,al,be)<=0 or a==b or al==be:return ()
    c=sp.Rational(a+b,2);k=c*(sp.Rational(1,al)+sp.Rational(1,be))/2
    lo,hi=sorted((a,b));p,q=sorted((al,be))
    return (f"原题边界：{lo} y^2 <= z <= {hi} y^2；z/{q} <= x <= z/{p}；y > 0。",
            "若只想看有限一段，可复制下一行到公式栏，自行设置 ymin 和 ymax；这两个截取值不来自原题。",
            f"ymin <= y <= ymax; {lo}*y^2 <= z <= {hi}*y^2; z/{q} <= x <= z/{p}; ymin > 0; ymax > ymin",
            f"令 y=t、z={c}t²、x={k}t²。t 可以任意增大，题面没有给出有限的上界。")


def _exact_tangent_sphere_cone_previews(sphere_left,sphere_right,cone_left,cone_right):
    """Keep both exact chart choices separate when the side is unspecified."""
    from .text_conversion import _tangent_sphere_cone_charts
    charts=_tangent_sphere_cone_charts(sphere_left-sphere_right,cone_left-cone_right,True)
    if not charts:return ()
    return tuple(f"上半球面取锥面{label}侧：{f}" for label,f in zip(("内","外"),charts))


def _unselected_spherical_cut(text):
    """Find two feasible sides of a named cylinder or cone, without choosing one."""
    s=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"以内|以外|里面|外面|内部|外部|外侧|内侧|只取|仅取|第一卦限",s):return ()
    from .text_conversion import _math,_out
    arc=re.search(r"球面[ΣS][:=：]([^=，。，。]{4,85})=([^,，。的]{1,42})的密度[^。]{2,95}"
                  r"被柱面([^=,，。]{3,65})=([^截，。]{1,32})截下(?:的)?部分曲面",s)
    cone=re.search(r"[ΣS]为上半球面([^,，。=]{6,100})=([^,，。]{1,42})[,，]z>=0被锥面"
                   r"([^,，。=]{3,70})=([^,，。]{3,80}?)所截得(?:的)?部分[,，][ΣS]的法线方向向上",s)
    try:
        if arc:
            l,r,cl,cr=map(_math,arc.groups())
            if l!=x*x+y*y+z*z or not (r.is_Pow and r.exp==2 and r.base.is_Symbol):return ()
            a=r.base
            if cl!=x*x+y*y or sp.simplify(cr/(a*x))!=1:return ()
            return tuple(f"球面取柱面{'内' if sign=='<=' else '外'}侧：x^2+y^2+z^2 = {_out(r)}; x^2+y^2 {sign} {_out(cr)}; {a}^2 > 0"
                         for sign in ('<=','>='))
        if cone:
            return _exact_tangent_sphere_cone_previews(*map(_math,cone.groups()))
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
        return ()
    return ()


def _planar_rotation_with_undefined_outer_side(text):
    """A planar generating curve stays planar when revolved in that same plane."""
    s=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"空间曲线|与z=|以及|另外|上侧|下侧|外法向量|三维曲线",s):return ()
    m=re.search(r"[ΣS]为曲线x=e\^(?:y|\(?y\)?|\{y\})\(0<=y<=([A-Za-z])\)"
                r"绕z轴旋转而成的曲面的外侧[。.]?$",s)
    if not m or m[1] in 'xyzuvt':return ()
    v=m[1]
    radius=f"(1+(sqrt(exp(2*{v})+{v}^2)-1)*u)"
    return ("按字面，曲线位于 xOy 平面，绕 z 轴只得到平面圆环；“外侧”未指定法向。下面两行依次朝 +z、-z，可任选正确的一行复制到公式框。",)+tuple(
        f"x = {radius}*cos(v); y = {orient}{radius}*sin(v); z = 0; 0 <= u <= 1; 0 <= v <= 2*pi; {v}>0"
        for orient in ("","-"))


def _recover_planar_rotation_exponent(im,rows,f):
    """Protect the printed coordinate identity; do not swap y and z."""
    united=clean_question_text(_row_raw(rows))
    if not re.search(r"绕\s*z\s*轴旋转",united):return rows
    out=[]
    for row in rows:
        raw=''.join(row.text.split());gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        m=re.search(r"曲线(x=ey)(?=[(（]0[≤]y[≤][A-Za-z][)）])",raw)
        if not m or len(gs)!=len(raw) or ''.join(k for k,_ in gs)!=raw:
            out.append(row);continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(g) for _,g in gs[m.start(1):m.end(1)]]))
        votes=0
        for dl,dr,dt,db in ((.03,.16,.12,.09),(.13,.09,.17,.10),(.24,.05,.17,.09),(.15,.22,.20,.10),(.27,.14,.21,.11)):
            box=(max(0,round(l-dl*row.h)),max(0,round(t-dt*row.h)),min(im.width,round(r+dr*row.h)),min(im.height,round(b+db*row.h)))
            if box[2]-box[0]<12 or box[3]-box[1]<10:continue
            try:
                tex=f(im.crop(box))
                tex=re.sub(r"\\(?:mathrm|mathbf|underline|scriptstyle|displaystyle|b)\b","",tex)
                tex=re.sub(r"[\s{}~]",'',tex).rstrip(",.，")
                if tex=="x=e^y":votes+=1
            except (GeometryError,ValueError,TypeError,RuntimeError,ArithmeticError,SyntaxError):pass
        out.append(ReadRow(row.box,raw[:m.start(1)]+"x=e^y"+raw[m.end(1):]) if votes>=2 else row)
    return out


def _included_cotangent_pole(text):
    """A stated closed parameter endpoint cannot be silently opened or repaired."""
    q=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"除去|不包括|去掉|取极限|延拓|按连续定义|当t=0时规定",q):return ()
    if re.search(r"曲线[ΓCL](?:的)?(?:方程为|是|为|:)x=(?:e\^(?:t|\(t\))\*?)?cot\(?t\)?[,，、]"
                 r"[^。]{0,130}\(-∞<=t<=0\)",q):
        notes=("原图给的是 cot(t)。不仅 t=0 无定义，题面区间内 t=-π,-2π,… 也都是极点，因此不能生成一条贯通全区间的轨迹。",
               "按字面定义域：−∞ < t <= 0 且 sin(t) != 0。只在相邻极点之间才有连续的分支。",
               "请核对函数或参数上下限；没有把 cot(t) 改成 cos(t)，也没有把原式的缺点补成一条曲线。")
        # Offer a finite excerpt only if all three printed coordinate roles
        # agree. Equivalent cos(t)/sin(t) retains every pole.
        ep=r"e(?:\^\(?t\)?|t)\*?"
        exact=fr"x={ep}cot\(?t\)?[,，、]y={ep}sin\(?t\)?[,，、]z=√([1-9]\d?)\*?{ep}\(-∞<=t<=0\)"
        if m:=re.search(exact,q):
            return notes+(f"预览邻近零点的一支：x = exp(t)*cos(t)/sin(t); y = exp(t)*sin(t); z = sqrt({m[1]})*exp(t); tmin <= t <= tmax; -pi < tmin < tmax < 0",)
        return notes
    return ()


def _normalize_cot_crop_read(raw):
    """Strip typography, not coefficients or competing function names."""
    s=re.sub(r"\\(?:b|bf|mathrm|mathbf|underline|scriptstyle|textstyle|displaystyle|operatorname)\b","",raw)
    s=re.sub(r"\\(?:[,!; ]|quad\b|qquad\b)","",s)
    s=re.sub(r"^[\s{}~]*(?:\\(?:mid|jmath)\b|[|])","",s)
    s=re.sub(r"\\(?=cot\b|cos\b)","",s)
    return re.sub(r"[\s{}~]","",s).rstrip(",.，")


def _recover_polar_trig_literal(im,rows,read_formula):
    """Verify cot instead of guessing that an apparently broken trace meant cos."""
    out=[]
    for row in rows:
        raw=''.join(row.text.split())
        gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        # Some scans lose the superscript t in the text pass or put multiple
        # glyphs in one cell. Anchor the crop on the complete x-coordinate,
        # never promote a fuzzy character read without the formula votes.
        m=re.search(r"曲线[ΓCL](?:的)?(?:方程为|为|是|:)(x=e(?:t|['’^]t?)?cot[（(]?t[）)]?)(?=[,，、])",raw)
        if not m or ''.join(k for k,_ in gs)!=raw:
            out.append(row);continue
        bounds=[];offset=0
        for tok,poly in gs:
            end=offset+len(tok)
            if end>m.start(1) and offset<m.end(1):bounds.append(np.asarray(poly))
            offset=end
        if not bounds:
            out.append(row);continue
        l,t,r,b=_row_box(np.concatenate(bounds))
        votes=0;conflict=False
        for dl,dr,dt,db in ((.07,.03,.12,.06),(.11,.07,.16,.1),(.19,.12,.14,.09),(.24,.06,.20,.13),(.13,.21,.13,.1),(.27,.16,.20,.14)):
            box=(max(0,round(l-dl*row.h)),max(0,round(t-dt*row.h)),min(im.width,round(r+dr*row.h)),min(im.height,round(b+db*row.h)))
            try:
                value=_normalize_cot_crop_read(read_formula(im.crop(box)))
                if re.fullmatch(r"x=e\^tcot(?:t|\(t\))",value):votes+=1
                elif re.fullmatch(r"x=e\^tcos(?:t|\(t\))",value):conflict=True
            except (GeometryError,ValueError,RuntimeError,TypeError,SyntaxError,ArithmeticError):pass
        out.append(ReadRow(row.box,raw[:m.start(1)]+"x=e^t*cot(t)"+raw[m.end(1):])) if votes>=2 and not conflict else out.append(row)
    return out



def _closed_numeric_declaration(text):
    """Read every declared inequality, never trim a wrapped last boundary."""
    pattern=r"(?:空间)?(?:区域|立体)(?:[ΩD])?(?:是|为)?(?:由|满足)([^。!?？]{3,240}?)(?:所?确{1,2}定{1,2}|所?界定|给出)[。.]?"
    # A numeral immediately after a complete superscript may be a duplicate
    # OCR glyph; its gap is evidence, not permission to guess or multiply.
    line=text.translate(_CN_DASH)
    n=re.sub(r"\s+","",line)
    m=re.fullmatch(pattern,n)
    if not m:return None
    payload=re.sub(r"([,;])(?:以及|并且|且|与|和|及)",r"\1",m[1])
    parts=re.split(r",|;|以及|并且|且|与|和|及",payload)
    # This lane is only for literal numeric inequalities. Named surfaces,
    # symbols still awaiting user-supplied values, and prose belong to the
    # general intake. Never turn those into "OCR damaged" merely by matching
    # a heading that they happen to share.
    if (not 2<=len(parts)<=7 or
            any(x and (not re.fullmatch(r"[xyz0-9^*/.()+<>=-]+",x) or not re.search(r"[<>]",x)) for x in parts)):
        return None
    if re.search(r"[\d.]\s+[\d.]",line):
        return ('',())
    found=[];terms=[]
    try:
        for part in parts:
            p=re.fullmatch(r"([xyz0-9^*/.()+-]{1,80})(<=|>=|<|>)([xyz0-9^*/.()+-]{1,80})",part)
            if not p:return ('',())
            a,b=(_geo_expr(normalize_math(v)) for v in (p[1],p[3]))
            diff=sp.expand((b-a) if p[2].startswith('<') else (a-b))
            pp=sp.Poly(diff,*XYZ)
            if pp.total_degree()>4 or any(v.is_Rational is not True for v in pp.coeffs()):
                return ('',())
            found.append((diff,len(p[2])==1))
            terms.append(f"{_out(a)} {p[2]} {_out(b)}")
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError,sp.PolynomialError):
        return ('',())
    return ('; '.join(terms),tuple(found))


def _same_inequality(a,b):
    def signature(txt):
        clean=_normalize_relation(txt)
        parts=_REL.split(clean)
        ops=_REL.findall(clean)
        if len(parts)!=2 or ops not in (['<='],['>='],['<'],['>']):
            raise ValueError("not an inequality")
        l,r=map(_geo_expr,parts)
        return sp.expand(l-r),ops[0]
    return signature(a)==signature(b)


def _recover_overlapped_declaration_digit(groups,im,reader):
    """Recombine only duplicated OCR cells proven to be the same printed superscript."""
    for g in groups:
        for first,second in zip(g,g[1:]):
            left=first.text.rstrip()
            tail=re.search(r"([xyz][A-Za-z0-9²³^.*+()<>≤≥\-= ]{4,80})([²³])$",left)
            lead=re.match(r"^\s*([23])(?=\s*(?:且|及|与|和|、|,|，|;|；))",second.text)
            if not tail or not lead or tail[2].translate(str.maketrans({'²':'2','³':'3'}))!=lead[1]:
                continue
            lw=[(g[0].strip(),g[2]) for g in first.glyphs if g[0].strip()]
            rw=[(g[0].strip(),g[2]) for g in second.glyphs if g[0].strip()]
            if not lw or not rw or lw[-1][0]!=tail[2] or rw[0][0]!=lead[1]:
                continue
            aa,bb=map(lambda k:_row_box(np.asarray(k)),(lw[-1][1],rw[0][1]))
            sharedx=min(aa[2],bb[2])-max(aa[0],bb[0])
            sharedy=min(aa[3],bb[3])-max(aa[1],bb[1])
            if sharedx<.76*min(aa[2]-aa[0],bb[2]-bb[0]) or sharedy<.72*min(aa[3]-aa[1],bb[3]-bb[1]):
                continue
            wanted=''.join(tail[0].split())
            all_left=''.join(''.join(k.split()) for k,_ in lw)
            if not all_left.endswith(wanted):
                continue
            start=len(all_left)-len(wanted)
            pos=0;boxes=[]
            for token,poly in lw:
                nextpos=pos+len(''.join(token.split()))
                if nextpos>start:boxes.append(np.asarray(poly))
                pos=nextpos
            if not boxes:continue
            l,t,r,d=_row_box(np.concatenate(boxes+[np.asarray(rw[0][1])]))
            # Both expansions contain the *entire* duplicated cell, rather
            # than cropping away a genuine separate second exponent/digit.
            trials=((.02,.01,.10,.11),(.055,.035,.17,.18),(.025,.04,.15,.08))
            votes=0; conflicting=False
            for dl,dr,dt,dd in trials:
                crop=(max(0,round(l-dl*first.h)),max(0,round(t-dt*first.h)),
                      min(im.width,round(r+dr*first.h)),min(im.height,round(d+dd*first.h)))
                try:
                    visual=reader(im.crop(crop))
                    if _same_inequality(wanted,visual):votes+=1
                    else:conflicting=True
                except (GeometryError,ValueError,RuntimeError,TypeError,SyntaxError,ArithmeticError):pass
            if votes<2 or conflicting:continue
            altered=[ReadRow(r.box,r.text[lead.end():].lstrip()) if r is second else r for h in groups for r in h]
            new=clean_question_text(_row_raw(altered))
            valid=_closed_numeric_declaration(new)
            if valid and valid[0]:return new,valid
    return None


def _spaced_digits_in_literal_cutoff(groups,im):
    """Withhold a collapsed numeric cutoff if the original glyphs have a large gap."""
    gray=None
    for g in groups:
        for row in g:
            glyphs=[(q[0].strip(),q[2]) for q in row.glyphs if q[0].strip()]
            if len(glyphs)<4:continue
            # Only a contiguous-looking numeric right side of a relation.
            # Wider nonsignificant kerning elsewhere does not veto geometry.
            for i in range(1,len(glyphs)-1):
                h=i-2 if i>=2 and glyphs[i-1][0] in ('+','-','−') else i-1
                if glyphs[h][0] not in ('≤','≥','<','>','='):continue
                j=i
                while j<len(glyphs) and re.fullmatch(r"[0-9]",glyphs[j][0]):j+=1
                if not 2<=j-i<=4:continue
                for k in range(i,j-1):
                    if '1' in (glyphs[k][0],glyphs[k+1][0]):continue
                    a,b=(_row_box(np.asarray(glyphs[h][1])) for h in (k,k+1))
                    w0,w1=a[2]-a[0],b[2]-b[0]
                    pitch=(b[0]+b[2]-a[0]-a[2])/2
                    if not .72*max(w0,w1)<=pitch<=1.65*max(w0,w1):continue
                    l=max(0,math.ceil(a[0]));r=min(im.width,math.floor(b[2]))
                    y0=max(0,math.ceil(max(a[1],b[1])));y1=min(im.height,math.floor(min(a[3],b[3])))
                    if y1-y0<14 or r-l<15:continue
                    if gray is None:gray=np.asarray(im.convert('L'),dtype=np.uint8)
                    local=gray[y0:y1,l:r]
                    if local.size==0:continue
                    dark,back=np.percentile(local,[3,88])
                    if back-dark<90:continue
                    columns=(local<dark+.47*(back-dark)).sum(axis=0)>=max(2,int((y1-y0)*.027))
                    ink=np.flatnonzero(columns)+l
                    if len(ink)<10:continue
                    gaps=np.diff(ink)
                    boundary=(a[2]+b[0])/2
                    for left,right,gap in zip(ink[:-1],ink[1:],gaps):
                        if gap-1<max(7,.405*pitch) or abs((left+right)/2-boundary)>.24*pitch:continue
                        if min(left-ink[0]+1,ink[-1]-right+1)>=.44*pitch:
                            return True
    return False


def _complete_declaration_layout(rows):
    groups=_ordered(rows)
    if not 1<=len(groups)<=4:return ()
    for a,b in zip(groups,groups[1:]):
        u,v=a[0],b[0]
        if abs(v.box[0]-groups[0][0].box[0])>.95*max(u.h,v.h) or not .49*min(u.h,v.h)<=v.cy-u.cy<=2.08*max(u.h,v.h):
            return ()
    for g in groups:
        if any(b.box[0]-a.box[2]>1.1*max(a.h,b.h) for a,b in zip(g,g[1:])):return ()
    return groups


def _translated_axis_witness(signs):
    """Certify an eventual Cartesian ray, allowing declared finite offsets."""
    if not signs:return ()
    limits={}
    for axis in XYZ:
        lo=hi=None
        for expr,strict in signs:
            if expr.free_symbols!={axis}:continue
            q=sp.Poly(expr,axis)
            if q.degree()!=1:continue
            a=q.nth(1); b=-q.nth(0)/a
            if a>0:
                if lo is None or b>lo[0]:lo=b,strict
                elif b==lo[0]:lo=b,bool(lo[1] or strict)
            else:
                if hi is None or b<hi[0]:hi=b,strict
                elif b==hi[0]:hi=b,bool(hi[1] or strict)
        if lo and hi and (lo[0]>hi[0] or (lo[0]==hi[0] and (lo[1] or hi[1]))):
            return ()
        vals=[sp.S.Zero]
        if lo and hi:vals.append((lo[0]+hi[0])/2)
        elif lo:vals.append(lo[0]+int(lo[1]))
        elif hi:vals.append(hi[0]-int(hi[1]))
        limits[axis]=tuple(dict.fromkeys(vals))
    t=sp.Symbol('_ray_t',real=True)
    for axis in XYZ:
        others=[z0 for z0 in XYZ if z0!=axis]
        for aa,bb in itertools.product(*(limits[k] for k in others)):
            for direction in (1,-1):
                ss=dict(zip(others,(aa,bb)))
                ss[axis]=direction*t
                for expr,strict in signs:
                    f=sp.Poly(expr.subs(ss),t)
                    if f.LC().is_positive is not True and not (f.is_zero and not strict):break
                else:
                    xyz=','.join(str(ss[k]).replace('_ray_t','t') for k in XYZ)
                    return (f"所有明示不等式都允许沿 ({xyz}) 延伸；t 足够大时始终满足全部约束。",
                            "题面没有限定有限的实体。若只看其中一段，可手动补充明确的截取边界。")
    return ()


def _escape_axis_for_declared_inequalities(text):
    parsed=_closed_numeric_declaration(text)
    return _translated_axis_witness(parsed[1]) if parsed else ()


def _unselected_product_ratio_branches(text):
    """Two disconnected, valid CCW boundaries under a product/ratio substitution."""
    s=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"第一象限|第三象限|x>0|x<0|y>0|y<0|取全部|两块并取|连通分支|图中阴影",s):
        return ()
    m=re.search(r"(?:其中)?[LΓC](?:是|为)(?:由)?" +
                r"([^。;；]{9,145}?)所?围成(?:的)?(?:平面)?区域(?:[A-ZΩ])?的正向边界[。.]?$",s)
    if not m:return ()
    scalar=r"(?:\d{1,4}(?:\.\d{1,4})?|\d{1,4}/\d{1,4})"
    slopes=[];products=[]
    try:
        for a in re.split(r",|以及|与|和|及",m[1]):
            if a in ('y=x','y=+x'):
                slopes.append(sp.S.One)
            elif h:=re.fullmatch(r"y=("+scalar+r")\*?x",a):
                slopes.append(sp.Rational(h[1]))
            elif h:=re.fullmatch(r"x\*?y=("+scalar+r")",a):
                products.append(sp.Rational(h[1]))
            else:return ()
        if not len(slopes)==len(products)==2:return ()
        v0,v1=sorted(slopes);u0,u1=sorted(products)
        if not 0<v0<v1 or not 0<u0<u1:return ()
        # Work in logs of product and ratio, so the generated editable
        # formula has no large symbolic denominators or root singularities.
        u=f"(log({u0})+log({u1/u0})*(Min(Max(t,0),1)-Min(Max(t-2,0),1)))"
        v=f"(log({v0})+log({v1/v0})*(Min(Max(t-1,0),1)-Min(Max(t-3,0),1)))"
        r=f"exp(({u}-{v})/2)";d=f"exp(({u}+{v})/2)"
        return (f"x = {r}; y = {d}; z = 0; 0 <= t <= 4",
                f"x = -{r}; y = -{d}; z = 0; 0 <= t <= 4")
    except (ValueError, TypeError, ArithmeticError):
        return ()


def _continuous_rotation_family(q):
    """Return an exact symbolic domain, not placeholder values or a mesh."""
    m=re.search(r"由(?P<axis>[xy])=(?P<a>[A-Za-z]|[+-]?\d+(?:\.\d+)?)[,、]"
                r"(?P=axis)=(?P<b>[A-Za-z]|[+-]?\d+(?:\.\d+)?)(?:\((?P<guard>[^()]{3,25})\))?"
                r"[,、](?P<r>[xy])=(?P<f>[fgh])\((?P=axis)\)(?:及|和|与)(?P=axis)轴"
                r"所围(?:成)?的图形绕(?P=axis)轴旋转(?:一周)?所形成的立体",q)
    if not m or m['axis']==m['r']:return ()
    axis,a,b,g,r,f=m.group('axis','a','b','guard','r','f')
    if a==b or any(v in 'xyzuvt' for v in (a,b)):return ()
    scalar=f"{f}({axis})"
    if not re.search(r"其中"+re.escape(scalar)+r"(?:为|是)连续函数",q):return ()
    if re.search(re.escape(scalar)+r"=",q):return ()
    if re.search(r"另一|挖去|截去|仅取|补上|旋转半周|旋转半圈",q):return ()
    if g:
        if g==a+'<'+b or g==b+'>'+a:
            lo,hi=a,b
        elif g==b+'<'+a or g==a+'>'+b:
            lo,hi=b,a
        else:return ()
    else:
        try:
            numbers=list(map(sp.Rational,(a,b)))
            lo,hi=[v for _,v in sorted(zip(numbers,(a,b)))]
        except (ValueError,TypeError):
            lo,hi=f"Min({a},{b})",f"Max({a},{b})"
    formula=f"{lo} <= {axis} <= {hi}; {r}^2 + z^2 <= ({scalar})^2"
    return (f"根据题面可得到精确的积分区域（母线仍是未知函数）：{formula}。",
            f"建模只需把 {scalar} 换成实际母线，且为其余符号填入实际值。没有替题目猜测母线或密度。",
            f"补写实际母线：{formula}"+(f"; {lo} < {hi}" if g else ""))


def _worded_missing_geometry(text):
    """Distinguish an abstract object declaration from an unreadable equation."""
    q=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"如图|图中|(?:轨迹|边界|曲线|曲面|母线)(?:的)?(?:方程|规定|如下)|"
                 r"半径|球心|沿(?:圆|线段|直线段|抛物线)|顶点(?:坐标为|坐标是)|"
                 r"(?:其中)?(?:闭?区域[ΩD]?|[ΣSΩD])(?:是|为|由|:)(?:圆|球|柱|抛物|矩形|椭圆|三角|锥面|[xyz]=)|"
                 r"(?:闭曲线|闭区域|一段|闭合曲面)[,。][^。]{0,12}(?:其中|该).{0,8}(?:由|为|是)"
                 r"(?:圆|球|柱|矩形|x=|y=|z=)",q):
        return ()
    generic=re.match(r"^(?:设|假设|当)(?:曲面)?[ΣS](?:是|为)x[oO0]?y(?:平)?面(?:内的一个|上的?|内的?)"
                     r"闭区域(?:[DΩ])?(?=[,。时]|$)",q)
    if generic and re.search(r"二重积分有什么关系|曲面积分|取下侧|取上侧",q):
        if not re.search(r"边界(?:是|为|由|为圆)|在[^。]{0,38}(?:所围|范围|内部)|"
                         r"(?:且|其中|区域[ΩD])\s*[(（]?[xyz]\s*(?:<=|>=|=|<|>)",q):
            return ("只指定了所在平面或朝向，没有给出闭区域的边界。请补充区域不等式或一条闭合边界。",)
    arbitrary=re.match(r"^(?:设|假设)[LΓC](?:为|是)(?:平面上(?:一条)?|一条|一段|一个|一|的)?"
                        r"(?:(?:不经过|不通过)[^。]{1,45}|围绕原点的)(?:正向|分段|光滑|的|简单){0,6}"
                        r"(?:闭曲线|封闭曲线)[,。]",q)
    if arbitrary and re.search(r"曲线积|方向|试确定",q):
        if not re.search(r"(?:[LΓC]|路径|闭曲线)(?:的方程)?(?:=|:|为|是)(?:圆|椭圆|直线|[xyz]=)|"
                         r"(?:且|并且|其中[ΓL])(?:由|为|是)(?:圆|椭圆|直线|[xyz]=)",q[arbitrary.end():]):
            return ("题目给的是一类闭曲线的限制，不是具体轨迹。绕行方向或避开某点不足以确定形状。",)
    mass=re.match(r"^设(?:在x[oO0]?y(?:平)?面内)?有一分布着质量的(?:曲线(?:弧)?[LΓC]?|曲面[ΣS]?)[,。]",q)
    if mass and re.search(r"密度为",q) and re.search(r"曲线积分|曲面积分",q):
        if not re.search(r"[ΣSΓLC](?:=|:|为|是)(?:圆|椭圆|直线|[xyz]=)|(?:由|围成|限定|截得)|"
                         r"密度为[^。]{0,25}且[xyz](?:=|<=|>=)",q):
            return ("题目给的是质量分布和一般惯量/质心公式。密度不决定曲线或曲面的形状，请给出具体边界。",)
    if family:=_continuous_rotation_family(q):return family
    bare_function=re.search(r"y=([fg])\(x\)(?:及|和|与)x轴所围的图形绕x轴旋转",q)
    if bare_function and re.search(r"其中"+bare_function[1]+r"\(x\)为连续函数",q) and not re.search(
            r"(?:^|[,。;])"+bare_function[1]+r"\(x\)=",q):
        return (f"这是由母线 y={bare_function[1]}(x) 旋转得到的一族立体，题面没给母线的具体表达式。",
                "请补充母线函数与两个端点；不要把积分里的密度或被积函数当作母线。")
    plain_segment=re.match(r"^设[LΓC](?:为|是)x[oO0]?y(?:平)?面内直线[xy]=[A-Za-z0-9.^+-]{1,25}上的一段[,。]",q)
    if plain_segment and not re.search(r"端点|(?:从|自).{0,24}(?:到|至)|"
                                      r"(?:<=|>=|<|>)[xy]|[xy](?:<=|>=|<|>)|起止|长度|中点|起点|终点",q):
        return ("这一直线上的线段尚无端点；积分结论可对任意一段成立，但不能自动选择具体起终点。",)
    return ()


def _partial_metric_families(text):
    """Return witnessed alternatives, never turn a scalar constraint into a chosen shape."""
    q=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"对(?:于)?任意[^。]{0,30}(?:右端点|横坐标|b)|任取[^。]{0,25}(?:右端点|横坐标|点B)|"
                 r"每一个[^。]{0,18}(?:右端点|截面)|恒有|始终|指定曲线|仅取|给定参数方程|"
                 r"(?:线段|曲线|弧)[LΓC]的方程(?:为|是)|(?:抛物线|半圆|圆弧|椭圆弧|双曲线)",q):
        return ()
    m=re.search(r"(?:设|已知)[LΓC](?:为|是)连接(?P<a>[A-Z])\((?P<ax>-?\d+),(?P<ay>-?\d+)\),"
                r"(?P<b>[A-Z])\((?P<bx>-?\d+),(?P<by>-?\d+)\)的(?:某|一条)曲线弧[,。]"
                r"弧[LΓC]与其上方的直线(?P=a)(?P=b)所围成的面积为(?P<m>[A-Za-z])[,。]",q)
    if m and m['m'] not in 'xyztuv':
        x0,y0,x1,y1=map(int,m.group('ax','ay','bx','by'))
        w=x1-x0
        if w<=0 or max(abs(x0),abs(y0),abs(x1),abs(y1))>10000:return ()
        m0=m['m']
        return (
            f"x = ({x0}) + {w}*t; y = ({y0}) + ({y1-y0})*t - {m0}/{w}*6*t*(1-t); z = 0; 0 <= t <= 1; {m0} > 0",
            f"x = ({x0}) + {w}*t; y = ({y0}) + ({y1-y0})*t - {m0}/{w}*30*t^2*(1-t)^2; z = 0; 0 <= t <= 1; {m0} > 0")
    arc=re.search(r"曲线([A-Z])([A-Z])(?:为|是)y=[fgh]\(x\)的一段",q)
    if not arc:return ()
    a,b=arc.group(1,2)
    if a==b or not re.search(fr"{b}(?:为|是)该曲线[^。]{{0,12}}右端点",q):return ()
    base=re.search(fr"{b}([A-Z])(?:为|是)过{b}的竖直线段",q)
    if not base:return ()
    c=base[1]
    if (len({a,b,c})!=3 or not all(w in q for w in (a+'在y轴',c+'在x轴','绕x轴旋转','使'))
        or not re.search(fr"[O0]{a},曲线{a}{b},{b}{c},{c}[O0]围成",q)):return ()
    m=re.search(fr"使[^。]{{0,42}}绕x轴旋转[^。]{{0,37}}重心的横坐标等于{b}点横坐标的(\d{{1,2}})/(\d{{1,2}})[。.]?$",q)
    if not m or int(m[2])==0:return ()
    rho=sp.Rational(m[1],m[2])
    if not sp.Rational(1,2)<rho<1:return ()
    # These yield the same prescribed centroid for ONE endpoint. A
    # requirement for every truncation is a different inverse problem.
    ns=[k for k in range(1,35) if sp.Rational(k+1,k+2)>rho][:2]
    if len(ns)<2:return ()
    choices=[]
    for k in ns:
        c=(rho-sp.Rational(1,2))/(sp.Rational(1,k+2)-rho/(k+1))
        choices.append(f"x = b*t; y = r*sqrt(1+({c})*t^{k}); z = 0; 0 <= t <= 1; b > 0; r > 0")
    return tuple(choices)


def _abstract_formula_task(text):
    """Only named theorem/identity statements without a fixed geometric object."""
    q=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"如图|图中|半径为|坐标为\(\d|位于[^。]{0,30}之间|被(?:球面|柱面|平面|锥面)|"
                 r"(?:区域[ΩD]?|[ΣSΓLC])(?:是|为|由|:)(?:圆|球|柱|抛物|矩形|椭圆|三角|锥面|[xyz]=)|"
                 r"(?:给定|具体)[^。]{0,10}(?:边界|曲线方程|曲面方程)|"
                 r"x\^2\+y\^2(?:<=|>=|=)\d|[xyz]\^2[+-][xyz]\^2[+-][xyz]\^2(?:<=|>=|=)\d",q):
        return "",()
    if re.search(r"(?:第二类曲线积分|第二类曲面积分).{2,68}化成第一类(?:曲线|曲面)积分",q) and '方向角' in q:
        return 'no_geometry_object',()
    if re.search(r"(?:推证阿基米德原理|证明[:：]?物体在水中所受的浮力等于物体排开水的重力)",q):
        return 'no_geometry_object',()
    if re.match(r"^设\s*n边形的n个顶点",q) and re.search(r"利用曲线积分证明.{0,15}边形的面积",q):
        return 'insufficient_geometry',("只给了一般顶点的符号和排序，没有给定具体的顶点坐标。提供一组顶点后才有可画的多边形。",)
    if re.search(r"在(?:有界)?闭区域[ΩD]上.{0,20}二阶连续偏导数",q) and re.search(r"(?:[ΩD]的正向边界曲线|为[ΩD]的正向边界曲线)",q):
        return 'insufficient_geometry',("只规定了函数的光滑性和边界方向，没有给出这个区域的具体边界。",)
    if re.search(r"简单闭曲面[ΣS]上任一点处的径向",q) and re.search(r"试证[:：]?V=",q):
        return 'insufficient_geometry',("这是对一类简单闭曲面的体积公式证明，没有指定曲面形状或方程。",)
    return "",()


def _inconsistent_literal_cycloid_arch(text):
    """Keep the literal expression, but don't submit a contradictory arch as a model."""
    s=text.translate(_CN_DASH)
    if not re.search(r"摆线\s*x\s*=",s) or not re.search(r"的?一拱",s):
        return ()
    try:
        from .text_conversion import _explicit_named_parametric_trace
        literal=_explicit_named_parametric_trace(s)
        if not literal or "印的是 t−cos(t)" not in literal[1]:
            return ()
        return ("题名和坐标不一致：题面称摆线，原式横坐标是 a(t−sin t)，纵坐标却是 a(t−cos t)。原样保留，不擅自将 t 改成 1。",
                "若确认要画印出的轨迹，可复制下一行到公式栏并补上参数；这不代表已经按摆线题意建模。",
                literal[0])
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
        return ()


def _definition_only_shape_scope(text):
    """Preserve positive geometry declarations in otherwise theoretical problems."""
    q=re.sub(r"\s+","",text.translate(_CN_DASH))
    if re.search(r"(?:曲线|曲面|轨迹|路径|边界)(?:的)?方程(?:是|为|如下)|"
                 r"(?:[LΓCΣSΩD]|边界|曲线|曲面|区域)(?:为|是|由|取|沿|:)"
                 r"(?:圆周|圆弧|球面|抛物面|椭球|椭圆|线段|直线|柱面|锥面|矩形|三角形|[xyz]=)|"
                 r"(?:顶点分别|圆心|半径)(?:为|是)(?:点|原点|\(|\d)|"
                 r"如图|图中|沿(?:圆|抛物线|线段|直线)",q):
        return "",()
    if re.search(r"(?:其中)?[LΓC](?:是|为)任(?:一|意)(?:条|一条)?平面(?:曲线|路径)",q) or re.search(
          r"(?:围绕|绕)原点(?:\([^()]{1,16}\))?(?:一周|的)?的?任意(?:正向|分段|光滑|简单|单闭|闭合){0,8}(?:闭)?曲线"
          r"(?:[LΓC]|上|,|。|\s|$)",q):
        return 'insufficient_geometry',("只指定了一类路径的性质，或绕原点的次数，没有指定能唯一画出的曲线。",)
    if re.match(r"^(?:\([^)]*决赛题[^)]*\))?设[A-Z]1,[A-Z]2,",q) and re.search(
            r"空间R3中半径不为零的(?:\d+|n)个球",q,re.I) and re.search(r"交部分的体积[。,:]?[^。]{0,15}证明",q):
        return 'insufficient_geometry',("这是任意一组球的相交体积证明。要画这一组球，至少需逐个给出球心与半径。",)
    if re.match(r"^设函数[fgh]\(x,y\)在全平面具有一阶连续的偏导数",q) and re.search(
            r"求证[:：]?\|[fgh]\([^()]{1,25}\)\|(?:<=|>=|<|>)",q):
        return 'no_geometry_object',()
    if re.match(r"^设[fgh]\(x\),[fgh]\(x\)为连续可微函数",q) and re.search(
            r"若存在u,?使得du=w",q) and re.search(r"求u使得du=w",q):
        return 'no_geometry_object',()
    if re.match(r"^(?:填空题?)",q) and '下限' in q and '上限' in q and re.search(
            r"曲线(?:积分)?.{0,12}方向有关",q) and re.search(r"对应于[LΓC]的.?点",q):
        return 'no_geometry_object',()
    if (re.match(r"^填空题?[。.:(]",q) and re.search(r"闭区域[ΩD]由分段光滑的曲线[LΓC]围成",q)
            and re.search(r"单连通区域",q) and re.search(r"面积为[1-9]\d*[,。]",q)):
        return 'insufficient_geometry',("三个小问使用一般区域或只给面积。等面积的不同曲线都可能满足，不自动把区域画成某个圆或矩形。",)
    if (re.match(r"^设[ΣS]为一(?:个)?光滑曲面",q) and '外法向量' in q and
            re.search(r"[ΣS]不含原点",q) and re.search(r"[ΣS]包含原点",q)):
        return 'insufficient_geometry',("题目按是否围住原点讨论一般曲面；没有给出可建模的方程，也未规定具体边界。",)
    return "",()

def _crosses_declared_planar_pole(text):
    """Certify a singular crossing of a literal straight separator.

    Used only when a printed line integral has explicit coordinate endpoints
    and a rational differential with nonremovable pole. The ambient example
    region is not a substitute path or permission to swap endpoints.
    """
    q=re.sub(r"\s+","",text.translate(_CN_DASH)).replace("，",",").replace("（","(").replace("）",")")
    q=q.replace("≥",">=").replace("≤","<=").replace("²","^2").replace("³","^3")
    if len(q)>1200 or not any(v in q for v in ('全微分','路径无关','势函数')):
        return ()
    rel=re.search(r"在([xy0-9+*/.\-]{1,32})([<>])([xy0-9+*/.\-]{1,32})的开区域(?:内|上|中)",q)
    number=r"[+-]?(?:[0-9]{1,5}(?:\.[0-9]{1,5})?|\.[0-9]{1,5})"
    coord=r"\(("+number+r"),("+number+r")\)"
    # OCR often flattens the two printed limits. Preserve explicitly
    # encoded lower and upper limits when available as well.
    pairs=list(re.finditer(r"∫_"+r"\{"+coord+r"\}\^\{"+coord+r"\}",q))
    pairs.extend(re.finditer(r"∫\(?"+coord+r"\)?(?:至|到|→)?\(?"+coord+r"\)?",q))
    if rel is None or len(pairs)!=1:
        return ()
    # Limit the exact test to a numerator that actually exposes the
    # line-differential coefficients; do not treat any incidental divisor
    # as a proof of a nonremovable singularity.
    form=re.match(r"\(([xy+\-0-9.*^]+d[xy][xy+\-0-9.*^]+d[xy])\)"
                  r"/\(([xy+\-0-9.*]+)\)(?:\^\{?([12])\}?|([12]))",q[pairs[0].end():])
    if form is None:return ()
    xx,yy=XYZ[:2]
    try:
        sep=sp.expand(_expression(rel[1])-_expression(rel[3]))
        if sep.free_symbols-{xx,yy} or sp.Poly(sep,xx,yy).total_degree()!=1:
            return ()
        coords=list(map(sp.Rational,pairs[0].groups()))
        a,b=coords[:2],coords[2:]
        va,vb=(sep.subs(dict(zip((xx,yy),p)),simultaneous=True) for p in (a,b))
        if (va*vb).is_negative is not True:
            return ()
        # A rational coefficient that does not vanish identically on
        # the affine line cannot cancel the denominator factor. Even its
        # isolated zeros on that line do not give a continuous extension.
        pivot=xx if sep.coeff(xx)!=0 else yy
        zero=-sep.subs(pivot,0)/sep.coeff(pivot)
        numerator,denom,_,__=form.groups()
        scale=sp.cancel(_expression(denom)/sep)
        if scale.free_symbols or scale.is_nonzero is not True:return ()
        terms=re.fullmatch(r"(.+?)d([xy])([+-].*?)d([xy])",numerator)
        if not terms or terms[2]==terms[4]:return ()
        coefficients=[v.removesuffix('*') for v in (terms[1],terms[3])]
        coeff=[_expression(v if v not in ('+','-') else v+'1') for v in coefficients]
        if not any(sp.expand(v.subs(pivot,zero))!=0 for v in coeff):return ()
        combined=rel[1]+rel[2]+rel[3]
        endpoints="、".join("("+",".join(map(str,p))+")" for p in (a,b))
        return (f"积分端点 {endpoints} 分处 {combined} 的边界两侧，任何连续连接路径都必须离开所给开区域。",
                f"积分式的分母在 {sp.sstr(sep)}=0 上为零且不能整体约去；请核对端点或区域，不把半平面当成积分路径。")
    except (GeometryError,ValueError,TypeError,ArithmeticError,sp.PolynomialError):
        return ()
    return ()


def _semantic_abstention(text):
    """Diagnose genuinely missing choices without labelling OCR mistakes as absence."""
    s=clean_question_text(text)
    s=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",s)
    if not s.strip():return "",()
    if notes:=_crosses_declared_planar_pole(s):return 'source_formula_conflict',notes
    if '时针' in s and len(s)<800:
        from .text_conversion import _edge_on_observation_note
        try:
            if notes:=_edge_on_observation_note(_normalize_relation(s)):return 'ambiguous_geometry',notes
        except (GeometryError,ValueError,TypeError,ArithmeticError):
            pass
    if notes:=_worded_missing_geometry(s):return 'insufficient_geometry',notes
    if (abstract:=_abstract_formula_task(s))[0]:return abstract
    if (missing:=_definition_only_shape_scope(s))[0]:return missing
    if _no_concrete_geometry_task(s):return 'no_geometry_object',()
    if (re.search(r"在光滑曲线[ΓL]上可积",s) and re.search(r"[ΓL]的弧长",s)
            and re.search(r"试证|证明",s) and not re.search(r"[ΓL]\s*(?:是|为|:)\s*(?:圆周|椭圆|直线|曲线)|沿|连接|给定边界",s)):
        return 'insufficient_geometry',("这是一条对一般光滑曲线的积分估计，题面没有指定曲线方程或边界。",)

    if witness:=_unbounded_parabolic_strip(s) or _escape_axis_for_declared_inequalities(s):return 'unbounded_geometry',witness
    if notes:=_included_cotangent_pole(s) or _inconsistent_literal_cycloid_arch(s):return 'source_formula_conflict',notes
    if candidates:=_planar_rotation_with_undefined_outer_side(s):return 'ambiguous_geometry',candidates
    if alternatives:=_unselected_spherical_cut(s):return 'ambiguous_geometry',alternatives
    if alternatives:=_unselected_upper_sector(s) or _unselected_product_ratio_branches(s) or _partial_metric_families(s):return 'ambiguous_geometry',alternatives
    # A path-independent theorem/value has no specified trajectory even
    # when it gives a field, a half-plane or two endpoints.
    path_independent=bool(re.search(r"(?:与(?:所取的?|积分)?路径[^。]{0,8}无关|路径无关)",s))
    path_declared=bool(re.search(r"(?:沿\s*(?:圆周|圆弧|直线段|平面曲线|螺旋线|抛物线|曲线方程)|"
                                r"(?:其中|路径)\s*[LΓC]\s*(?:为|是|:)\s*(?:圆|线段|直线段|抛物线)|"
                                r"按(?:逆时针|顺时针)|轨迹\s*[LΓC]\s*[:：])",s))
    if path_independent and not path_declared:return 'arbitrary_trajectory',()
    if re.search(r"(?:半空间[^。]{0,30}内)?任意的(?:光滑)?(?:有向)?闭曲面|"
                 r"(?:闭区域\s*[ΩΩ]\s*的整个边界曲面|一般的闭曲面)",s) and not re.search(
                 r"球面|椭球面|平面[^，。]{0,13}[xyz]\s*=|柱面|锥面|抛物面|边界方程",s):
        return 'insufficient_geometry',()
    if not re.search(r'所围(?:成|起来)|所截得',s) or re.search(r"锥面以内|球外|底部|只取|上方|下方|内部|之内|外部|第一卦限",s):return '',()
    # These two closed-sublevel alternatives are both nonempty and
    # bounded; the unordered pair of equations alone does not pick one.
    try:
        normalized=_normalize_relation(s).replace("**","^").replace(" ","")
    except (GeometryError,ValueError,ArithmeticError,TypeError,SyntaxError):
        return '',()
    if re.search(r"x\^2/a\^2\+y\^2/b\^2\+z\^2/c\^2=1.*x\^2/a\^2\+y\^2/b\^2=z/c",normalized,re.S):
        core="x^2/a^2+y^2/b^2+z^2/c^2 <= 1"
        guards='; a^2 > 0; b^2 > 0; c^2 > 0'
        return 'ambiguous_geometry',(core+'; x^2/a^2+y^2/b^2 <= z/c'+guards,core+'; x^2/a^2+y^2/b^2 >= z/c'+guards)
    if re.search(r"抛物面z=x\^2\+y\^2和球面x\^2\+y\^2\+z\^2=t\^2",normalized,re.S):
        core="x^2+y^2+z^2 <= T^2; T > 0"
        return 'ambiguous_geometry',(core+'; z >= x^2+y^2',core+'; z <= x^2+y^2')
    return '',()


def _has_subproblems(text):
    # Explicit numbered subquestions at punctuation boundaries. A missing
    # operator in one labelled subquestion must not make us model the other.
    parts=re.split(r"(?:^|[：:；;。]|\n)\s*[(（]\s*[1-9]\d?\s*[)）]",text)
    if len(parts)<3:
        return False
    geoms=[_REL.search(part.translate(_CN_DASH)) or
           re.search(r"(?:由|为|是|介于|连接)\s*(?:平面|球面|曲面|圆柱|曲线|抛物|锥面)|\b[xyz]\s*[?？]|顶\s*点\s*(?:分\s*别|依\s*次)|(?:所围成|所围)的区\s*域|半径为[^。]{1,32}圆心为|从点[^。]{1,85}直线段",part)
           for part in parts[1:]]
    return sum(bool(x) for x in geoms)>1 or bool(any(geoms) and re.search(r"分别|各小问",parts[0]))


def _explicit_head_count(rows):
    conventional=re.compile(r"^\s*\d{1,3}\s*[.、．)）]\s*(?:已知|设|若|求|计算|将)")
    return sum(conventional.match(" ".join(r.text for r in g)) is not None for g in _ordered(rows))


def _operator_sequence(reading):
    reading=reading.translate(_CN_DASH)
    ops=(("leqslant","<="),("geqslant",">="),("leq","<="),("geq",">="),
         ("le","<="),("ge",">="),("lt","<"),("gt",">"))
    for token,op in ops:
        reading=re.sub(r"\\"+token+r"(?![A-Za-z])",lambda m:op,reading)
    return [m.group() for m in _REL.finditer(reading)]


def _certified_single_paragraph(rows,width):
    """Allow unnumbered, one-column text only with a known geometric certificate."""
    from .question_parts import convert_numbered
    from .text_conversion import explicit_text_conversion
    groups=_ordered(rows)
    stem=[]
    for line in groups:
        lead=" ".join(r.text for r in line)
        if _ANS.match(lead) or _SOURCE.match(lead):break
        if (not any(re.search(_CHN,r.text) for r in line) or any(r.box[0]<0 or r.box[2]>width for r in line)
                or any(b.box[0]-a.box[2]>max(a.h,b.h)*1.05 for a,b in zip(line,line[1:]))):
            return []
        stem.append(line)
    if not 1<=len(stem)<=5:return []
    anchor=stem[0][0]
    for a,b in zip(stem,stem[1:]):
        if abs(b[0].box[0]-anchor.box[0])>max(anchor.h,b[0].h)*.9 or not .55*min(a[0].h,b[0].h)<=b[0].cy-a[0].cy<=1.95*max(a[0].h,b[0].h):
            return []
    selected=[r for group in stem for r in group]
    text=clean_question_text(_row_raw(selected)).translate(_CN_DASH)
    if len(text)>540 or re.search(r"(?:^|\n)\s*(?:[二三四五]、|\d{1,3}[.．、]\s*(?:已知|设|求|计算)|[A-D]\.)",text):
        return []
    s=re.sub(r'(?<=[\u3400-\u9fffΩΩ])\s+(?=[\u3400-\u9fffΩΩ])','',text)
    if (_partial_metric_families(s) or _inconsistent_literal_cycloid_arch(s)
            or _definition_only_shape_scope(s)[0] or _abstract_formula_task(s)[0]
            or _no_concrete_geometry_task(s)):
        return selected
    from .text_conversion import _ordered_power_walls
    try:
        if _ordered_power_walls(s):
            return selected
    except (GeometryError,TypeError,ValueError,SyntaxError,ArithmeticError):
        pass
    if (len(_operator_sequence(s))==4 and re.search(r"[ΩΩ]|空间区域|立体",s)
            and re.search(r"围成.{0,7}(?:区域|立体)|所围.{0,7}(?:区域|立体)",s)
            and re.search(r"曲面|马鞍面",s) and "平面" in s):
        try:
            candidate=_decode_region(s)
            if candidate and candidate.explanation.startswith("比较两个面的交线"):
                return selected
        except (GeometryError,TypeError,ValueError,SyntaxError,ArithmeticError):
            pass
    if not re.search(r"圆周|球面|边界曲面|平面区域|平面矩形|线段|折线|沿直线|星形线|内摆线|曲线\s*x\s*=|抛物面|平面.{8,130}第一卦限立体",s.replace("\n"," ")):
        return []
    try:
        numeric_planes=bool(re.fullmatch(r"\s*求\s*(?:四个)?平面\s*[xyz0-9+*().\-=,;，、\s及和与平面]{8,140}(?:所)?围成的第一卦限立体\s*[。.]?\s*",s))
        if (explicit_text_conversion(s) or
                (numeric_planes and len(_REL.findall(s))==4 and _decode_region(s)) or
                any(p.formula for p in convert_numbered(s))):
            return selected
    except (GeometryError,TypeError,ValueError,SyntaxError,ArithmeticError):
        pass
    return []


def _closed_vertices_over_two_rows(rows,width):
    """Keep the numeric continuation tied to its explicit named vertex list."""
    from .text_conversion import _explicit_closed_polyline
    groups=_ordered(rows)
    if len(groups)!=2:return []
    a,b=groups
    combined=" ".join(r.text for r in a)
    if (not re.search(r"闭折线",combined) or not re.search(r"(?:依次|分别)(?:为|是)\s*点\s*$",combined)
            or abs(a[0].box[0]-b[0].box[0])>.7*max(a[0].h,b[0].h)
            or not .49*min(a[0].h,b[0].h)<=b[0].cy-a[0].cy<=1.9*max(a[0].h,b[0].h)):
        return []
    for g in (a,b):
        if any(q.box[2]>width for q in g) or any(y.box[0]-x.box[2]>.75*max(x.h,y.h) for x,y in zip(g,g[1:])):
            return []
    if not re.fullmatch(r"[0-9.,，、()\s+\-−。]+"," ".join(q.text for q in b)):return []
    try:
        if _explicit_closed_polyline(_row_raw(a+b).translate(_CN_DASH)):return a+b
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
        pass
    return []



def _certified_wrapped_endpoint_clause(rows,width):
    """An end line is attached only to a matching open destination clause."""
    groups=_ordered(rows)
    if len(groups)!=2:return []
    a,b=groups
    if len(a)!=1 or len(b)!=1:return []
    first,second=a[0],b[0]
    if (max(first.box[2],second.box[2])>width or abs(first.box[0]-second.box[0])>.6*max(first.h,second.h)
         or not .6*min(first.h,second.h)<=second.cy-first.cy<=2.0*max(first.h,second.h)):return []
    tup=r"\s*(?:点\s*)?(?:[A-Z]\s*)?\([0-9., +\-]{3,48}\)"
    u,v=(r.text.translate(_CN_DASH) for r in (first,second))
    if not re.fullmatch(r"\s*(?:设|令|其中)?\s*[LΓC]\s*(?:为|是|:)\s*(?:从|自|由)"+tup+r"\s*(?:到|至)\s*",u):return []
    if not re.fullmatch(tup+r"\s*的\s*(?:一段)?(?:有向)?(?:直线段|线段)\s*[。.]?\s*",v):return []
    try:
        if explicit_text_conversion(_row_raw([first,second]).translate(_CN_DASH)):
            return [first,second]
    except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
        pass
    return []

def _pick_stem(rows,width,height):
    if (handout:=_handout_question(rows,width)) is not None:
        return handout
    if endpoints:=_certified_wrapped_endpoint_clause(rows,width):return endpoints,False
    if vertices:=_closed_vertices_over_two_rows(rows,width):return vertices,False
    starts=[r for r in rows if _HEAD.search(r.text) and r.box[0]<width*.43]
    if not starts:
        starts=[r for r in rows if (_ANCHOR.search(r.text) or _SHORT_REGION.search(r.text)) and re.search(_CHN,r.text)
                and r.box[0]<width*.48]
    if not starts:
        # Unnumbered one-column statements use textual declaration rather
        # than a question-number banner. Do not rescue a crowded page.
        ordered=_ordered(rows)
        if 1<=len(ordered)<=5 and all(g[-1].box[2]<=width and
              all(b.box[0]-a.box[2]<max(a.h,b.h)*1.2 for a,b in zip(g,g[1:])) for g in ordered):
            first_line=" ".join(r.text for r in ordered[0])
            physically_named=bool(re.match(r"^\s*(?:求|设|有)?[^。]{0,26}半径\s*(?:为|是)\s*[^。]{1,32}(?:正圆柱体|圆柱体|球体)",first_line))
            if physically_named or re.match(r"^\s*(?:设\s*(?:[ΩΩD]\s*(?:为|是)|曲线\s*[LΓC]\s*(?:为|是|的极坐标方程(?:为|是)))|求(?:椭圆\s*x\s*=|上\s*[,，、]?\s*下\s*分别|由\s*(?:球面|曲面|锥面|椭球面)))",first_line):
                end=[]
                for group in ordered:
                    lead=" ".join(r.text for r in group)
                    if _ANS.match(lead) or _SOURCE.match(lead):break
                    end.extend(group)
                if end and (physically_named or len(_REL.findall(_row_raw(end).translate(_CN_DASH)))>=1):
                    return end,False
        return _certified_single_paragraph(rows,width),False
    first=min(starts,key=lambda r:r.cy)
    ans=[r for r in rows if r.cy>first.cy+.6*first.h and _ANS.search(r.text)
         and r.box[0]<width*.25]
    nextq=[r for r in starts if r.cy>first.cy+max(first.h*2.7,height*.12)
           and r.box[0]<width*.22]
    stop=min([r.box[1] for r in ans+nextq] or [height])
    # Paragraph text anchors delimit the left question column. Equation fragments
    # may straddle that column by at most one text height (e.g. a stacked pi/2).
    near=[r for r in rows if first.cy-first.h*.60<=r.cy<stop
          and re.search(_CHN,r.text) and r.box[0]<width*.56
          and not _ANS.search(r.text)]
    geometry_tail=lambda t: re.match(r"^\s*(?:在\s*第[一二三四五六七八][卦象]限|在\s*[xyz]\s*(?:>=|<=|>|<|≥|≤)|"
                                   r"且\s*[xyz]\s*(?:>=|<=|>|<|≥|≤)|的(?:上侧|下侧|外侧|内侧)|"
                                   r"只取|仅取|被(?:平面|球面|柱面)截)",t)
    related=[r for r in near if _ANCHOR.search(r.text) or _SHORT_REGION.search(r.text) or _TAIL.search(r.text)
             or _HEAD.search(r.text) or _REL.search(r.text) or geometry_tail(r.text)]
    if not related:return [],False
    if not ans:
        # Answer choices/illustrations may be below the question even without 解.
        ends=[r.cy for r in related if _TAIL.search(r.text)
              and not (r is first and len(related)>1 and not _REL.search(r.text.translate(_CN_DASH)))]
        last=min(ends or [max(r.cy for r in related)])
        later=[r for r in related if last<r.cy<=last+max(first.h, .10*height)
               and (geometry_tail(r.text) or re.search(r"之间|介于|的面积|的空间区域|之间的部分|所围|^[\W]*(?:Ω|x\s*=|y\s*=|z\s*=)",r.text))]
        if later:last=max(x.cy for x in later)
        stop=min(stop,last+max(first.h*.9,height*.035))
    semantic=[r for r in related if r.cy<=stop]
    rail=max(r.box[2] for r in semantic)+max(first.h*.85,width*.022)
    geom=[r for r in semantic if _ANCHOR.search(r.text) or _SHORT_REGION.search(r.text) or _TAIL.search(r.text) or _REL.search(r.text)]
    short_tail = []
    if _SHORT_REGION.search(first.text):
        short_tail = [r for r in rows if _TAIL.match(r.text) and
                      abs(r.cy-first.cy)<=.45*first.h and r.box[0]>first.box[2]]
        if short_tail:
            rail=max(rail,min(r.box[2] for r in short_tail))
    out=[]
    for r in rows:
        if r.cy<first.cy-first.h*.65 or r.cy>=stop or (r.box[0]>=rail and not re.search(r'绕\s*[xyz]\s*轴',r.text)):
            continue
        if _ANS.search(r.text) or re.match(r"^\s*[A-D][.．、]",r.text):
            continue
        if re.search(_CHN,r.text):
            closer = re.match(r"^\s*(?:\u6240\u56f4|\u56f4\u6210)", r.text)
            join_closer = closer and any(abs(q.cy-r.cy)<q.h*.45 and
                                        q.box[2]-q.h*.2<=r.box[0]<=q.box[2]+q.h*.95
                                        and _REL.search(q.text.translate(_CN_DASH)) for q in geom)
            if short_tail and r in short_tail or join_closer or r.box[0]<width*.63 or re.search(r"绕\s*[xyz]\s*轴",r.text):out.append(r)
        elif r.box[0]<width*.46 and _REL.search(r.text.translate(_CN_DASH)) and (
                re.search(r"[ΩΩ]\s*[:：]",r.text) or re.search(r"[xyz]",r.text)):
            out.append(r)
        elif any(abs(r.cy-q.cy)<=max(q.h*.72,r.h*.58) and r.box[0]<=q.box[2]+max(first.h,q.h*.58)
                 and r.box[2]>=q.box[0]-first.h*.86 for q in geom):
            if len(r.text.strip())>1 or r.text.strip() in ("Ω","π") or (
                    re.fullmatch(r"[0-9]",r.text.strip()) and any(q.text.rstrip().endswith("=")
                         and q.box[2]-q.h*.30<=r.box[0]<=q.box[2]+q.h*.72 for q in geom)):
                out.append(r)
        elif re.fullmatch(r"π|[0-9]",r.text.strip()) and any(
            q.text.rstrip().endswith("=") and q.box[2]-q.h*.30<=r.box[0]<=q.box[2]+q.h*.72
            and abs(q.cy-r.cy)<q.h for q in geom):
            out.append(r)
    return out,len(nextq)>0

def _normalize_relation(s):
    s=_strip_math_layout(s.strip().translate(_CN_DASH))
    s=re.sub(r"(?<=\d)\s+(?=\d)", "", s) if "\\" in s else s
    s=re.sub(r"\\(?:left|right)\s*", "", s)
    s=re.sub(r"(?<=[x-z])([²³])",lambda m: m[1].translate(_CN_DASH),s)
    # A printed √ followed by one unadorned symbol has an unambiguous extent.
    # Don't choose where an unbracketed multi-term radical ends.
    s=re.sub(r"√\s*([xyz])(?=\s*$|[,;<=≥>])",r"sqrt(\1)",s)
    s=s.replace('√','sqrt').replace('−','-')
    s=re.sub(r"[\s.。:：，,;；]+$","",s)
    s=normalize_math(s)
    # Printed products such as 2Rz and 2az use juxtaposition.
    s=re.sub(r'(?<![A-Za-z_])([Rhabkxyz]{2,4})(?![A-Za-z_])',
             lambda m:'*'.join(m[1]),s)
    return s

def _geo_expr(s):
    t=_expression(s)
    if t.has(sp.zoo,sp.nan,sp.oo,-sp.oo) or any(
            str(v) not in ("x","y","z","a","b","h","k","R","r") for v in t.free_symbols):
        raise ValueError("unrecognized variables")
    return t


def _strip_math_layout(s):
    s=re.sub(r"\\(?:left|right)\s*\\[{}()\[\]]"," ",s)
    s=re.sub(r"\\(?:lceil|rceil|lfloor|rfloor|colon)\b"," ",s)
    s=re.sub(r"\\(?:mathbf|mathrm|bf|it|rm)\b","",s)
    s=re.sub(r"\\ +"," ",s)
    # Ignore unsupported decorations at formula-crop edges, not variables
    # or known operators in the actual equation.
    s=re.sub(r"^\s*(?:(?:\\(?:ell|lvert|flat|Phi|ab|j|Omega|S)\b)(?:\s*\{\s*:\s*\})?\s*|[|:]\s*)+", "",s)
    s=re.sub(r"(?:\s*\\(?:Phi|ab|j|flat)\b|\s*\\[,;!])+\s*$","",s)
    return s.strip(" \n,.")


def _math_pairs(s):
    s=re.sub(r"\s+","",s.translate(_CN_DASH))
    return re.findall(r"([xyz](?:\+[xyz]){0,2})(?==|<=|>=)",s)


def _recover_set_exponents(im,row,formula):
    """A flattened digit is an exponent only if its actual pixels corroborate it."""
    if not row.glyphs or not re.search(r"[ΩΩD]\s*=\s*\{",row.text):
        return row
    raw="".join(row.text.split())
    bars=list(re.finditer(r"[|∣]",raw))
    stop=raw.rfind("}")
    if len(bars)!=1 or stop<bars[0].end():
        return row
    glyph_text="".join("".join(g[0].split()) for g in row.glyphs)
    if glyph_text!=raw or any(len("".join(g[0].split()))!=1 for g in row.glyphs):
        return row
    # Scope the repair to a single translated coordinate; never infer powers
    # in decimal products, delimiters, labels, or unrelated integral terms.
    matches=list(re.finditer(r"(\([xyz][+\-−]\d{1,3}\))([234])(?![\d.])",raw[bars[0].end():stop]))
    if not matches:
        return row
    patches=[]
    for m in matches:
        lidx,ridx=bars[0].end()+m.start(),bars[0].end()+m.end()
        l,t,r,b=_row_box(np.concatenate([np.asarray(g[2]) for g in row.glyphs[lidx:ridx]]))
        expected=_geo_expr(_normalize_relation(m[1]+"^"+m[2]))
        votes=0
        for lm,rm,vm in ((.09,-.07,.10),(.08,-.11,.16),(.12,-.04,.14),(.06,.02,.08)):
            crop=(max(0,int(l-lm*row.h)),max(0,int(t+vm*row.h)),
                  min(im.width,int(r+rm*row.h)),min(im.height,int(b+.09*row.h)))
            if crop[2]-crop[0]<15 or crop[3]-crop[1]<15:
                continue
            try:
                candidate=_normalize_relation(formula(im.crop(crop)))
                # An algebraic equality alone is insufficient; preserve the
                # printed exponent role rather than reading an equivalent number.
                if not re.search(r"\*\*\s*(?:"+m[2]+r"|\(\s*"+m[2]+r"\s*\))\s*$",candidate):
                    continue
                if sp.expand(_geo_expr(candidate)-expected)==0:
                    votes+=1
            except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError):
                continue
        if votes<2:
            return row
        patches.append((ridx-1,m[2]))
    for index,n in reversed(patches):
        raw=raw[:index]+"^"+n+raw[index+1:]
    # Geometry reading can change only confirmed math; the original OCR
    # transcript remains unchanged. Drop stale per-character attribution.
    return ReadRow(row.box,raw)


def _recover_scoped_reference_disk_radius(im,stem,formula,detected_rows=()):
    """Local exponent proof, not reuse of another object's radius by proximity."""
    if not stem or formula is None:return stem
    def compact(t):return ''.join(t.split()).replace('Ω','Ω')
    scope=compact(_row_raw(stem))
    m=re.search(r"[ΣS]是球面x(?:²|\^2)\+y(?:²|\^2)\+z(?:²|\^2)=([A-Za-z])(?:²|\^2)的(?:外|内)侧",scope)
    if not m or m[1] in 'xyzuvt':return stem
    radius=m[1]
    target=re.compile(r"D(?:_?xy|ₓᵧ)(?:是|为)x[0oO]y面上的(?:圆盘|圆域)x(?:²|\^2)\+y(?:²|\^2)(?:≤|<=)("+radius+r"2)(?=[,，])")
    out=[]
    for row in stem:
        raw=compact(row.text);q=target.search(raw)
        if not q:out.append(row);continue
        located=row
        # A numbered handout's heading gets stripped in the selected stem,
        # which intentionally clears its glyph offsets. Use the same
        # physical detection only when the selected text occurs uniquely.
        if not row.glyphs:
            picks=[r for r in detected_rows if r.box==row.box and r.glyphs and compact(r.text).count(raw)==1]
            if len(picks)!=1:out.append(row);continue
            located=picks[0]
        optical=compact(located.text);start=optical.find(raw)
        gs=[(compact(g[0]),g[2]) for g in located.glyphs if g[0].strip()]
        if start<0 or ''.join(t for t,_ in gs)!=optical or any(len(t)!=1 for t,_ in gs):
            out.append(row);continue
        l,top,r,bot=_row_box(np.vstack([p for _,p in gs[start+q.start(1):start+q.end(1)]]))
        h=bot-top
        if r-l<10 or h<12:out.append(row);continue
        exact=r"\s*(?:"+radius+r"|\(\s*"+radius+r"\s*\))\s*\*\*\s*(?:2|\(\s*2\s*\))\s*"
        mult=r"\s*(?:"+radius+r"|\(\s*"+radius+r"\s*\))\s*\*?\s*(?:2|\(\s*2\s*\))\s*"
        votes=other=0
        for lpad,rpad,tpad,bpad in ((.10,.04,.08,.09),(.06,.01,.14,.07),(.04,-.05,.06,.04),(.12,.08,.05,.02),(.04,.07,.17,.09),(.13,-.08,.12,.08)):
            crop=(max(0,round(l-lpad*h)),max(0,round(top-tpad*h)),min(im.width,round(r+rpad*h)),min(im.height,round(bot+bpad*h)))
            try:
                rhs=_normalize_relation(formula(im.crop(crop)))
                votes+=bool(re.fullmatch(exact,rhs))
                other+=bool(re.fullmatch(mult,rhs))
            except (GeometryError,ValueError,RuntimeError,ArithmeticError,TypeError):continue
        if votes<2 or other:out.append(row);continue
        recovered=raw[:q.start(1)]+radius+"^2"+raw[q.end(1):]
        out.append(ReadRow(row.box,recovered))
    return out


def _scoped_grouped_exponents(im,stem,formula):
    """Distinguish a square of a printed coordinate group from a product by 2."""
    if formula is None:return stem,None
    ordered=[r for g in _ordered(stem) for r in g]
    packed='';offset={}
    def compact(t):return ''.join(t.split()).replace('（','(').replace('）',')').replace('−','-')
    for r in ordered:
        offset[id(r)]=len(packed);packed+=compact(r.text)
    h=re.search(r"其中[ΣS][+＋-]?(?:是|为)",packed)
    if not h:return stem,None
    expr=packed[h.end():]
    if not re.match(r"[0-9+*/.z-]{3,34}=",expr):return stem,None
    if not re.search(r"([xyz])(?:>=|<=|≥|≤)[+-]?[0-9]+\)的(?:上侧|下侧)",expr):return stem,None
    if not re.search(r"\([xyz][+-][0-9]{1,3}\)(?:\^2|²)/[1-9][0-9]{0,2}",expr):return stem,None
    out=[]
    uncertain="括号后的 2 可能是指数，也可能是普通乘数。请对照原图确认曲面边界；未自动代选。"
    for r in stem:
        raw=compact(r.text)
        found=[m for m in re.finditer(r"(\(([xyz])([+-])([0-9]{1,3})\))2/([1-9][0-9]{0,2})(?=[(+\-,，。]|$)",raw)
               if offset[id(r)]+m.start()>h.end()]
        if not found:
            out.append(r);continue
        gs=[(compact(j[0]),j[2]) for j in r.glyphs if j[0].strip()]
        if ''.join(x for x,_ in gs)!=raw or any(len(x)!=1 for x,_ in gs):
            return stem,uncertain
        patches=[]
        for m in found:
            l,t,rr,b=_row_box(np.concatenate([np.asarray(x) for _,x in gs[m.start():m.end()]]))
            if rr-l<18 or b-t<11:return stem,uncertain
            h0=b-t
            expected=r"\s*\(\s*"+m[2]+r"\s*"+re.escape(m[3])+r"\s*"+m[4]+r"\s*\)"
            digit=r"(?:2|\(\s*2\s*\))"
            den=r'\s*'.join(m[5])
            suffix=r"\s*/\s*(?:"+den+r"|\(\s*"+den+r"\s*\))\s*"
            high=low=0
            for lft,rgt,up,dn in ((.05,.04,.10,.08),(.11,.1,.16,.10),(.00,-.02,.06,.02),
                                  (.02,.10,.11,.09),(.03,-.08,.13,.06),(.14,-.01,.05,.05),(.02,.02,.21,.12)):
                box=(max(0,round(l-lft*h0)),max(0,round(t-up*h0)),min(im.width,round(rr+rgt*h0)),min(im.height,round(b+dn*h0)))
                try:
                    read=_normalize_relation(formula(im.crop(box)))
                    if re.fullmatch(expected+r"\s*\*\*\s*"+digit+suffix,read):high+=1
                    elif re.fullmatch(expected+r"\s*\*?\s*"+digit+suffix,read):low+=1
                except (GeometryError,ValueError,RuntimeError,ArithmeticError,TypeError):continue
            if high>=2 and not low:patches.append(m.end(1))
            elif low>=2 and not high:continue
            else:return stem,uncertain
        for i in reversed(patches):raw=raw[:i]+"^"+raw[i:]
        out.append(ReadRow(r.box,raw) if patches else r)
    return out,None


def _stacked_plane_boundary_recheck(im, stem, formula):
    """A lowered sole integer can be only the denominator of the actual plane constant."""
    if formula is None:return stem,None
    pix=None
    revised=list(stem)
    for row in tuple(stem):
        c=''.join(row.text.split())
        tail=re.search(r"(?:^|[,，、])([xyz])\+([xyz])=$",c)
        if not tail or tail[1]==tail[2] or "平面" not in c[:tail.start()]:continue
        if re.search(r"投影|曲线|如下另有|两平面|另取",c):continue
        # The detected text-box edge can extend over the missing numerator.
        # Anchor on the actually transcribed equals sign when available.
        equals_box=None
        gs=[g for g in row.glyphs if g[0].strip()]
        if gs and gs[-1][0].strip()=='=':
            equals_box=_row_box(np.asarray(gs[-1][2]))
        anchor=equals_box[2] if equals_box is not None else row.box[2]
        candidates=[d for d in stem if re.fullmatch(r"[1-9]\d{0,2}",d.text.strip())
                    and anchor-.30*row.h<=d.box[0]<=anchor+.80*row.h
                    and .16*row.h<d.cy-row.cy<.85*row.h and d.h<.82*row.h]
        if len(candidates)!=1:continue
        d=candidates[0]
        if any(g is not d and re.fullmatch(r"π|pi|\\pi",g.text.strip())
               and g.cy<d.cy and abs((g.box[0]+g.box[2]-d.box[0]-d.box[2])/2)<.48*row.h for g in stem):
            continue
        if pix is None:pix=np.asarray(im.convert('L'),dtype=np.uint8)
        width=d.box[2]-d.box[0]
        if width<9:continue
        gl=max(0,round(d.box[0]-.14*width));gr=min(im.width,round(d.box[2]+.18*width))
        gt=max(0,round(d.box[1]-.68*row.h));gb=min(im.height,round(d.box[1]+.10*row.h))
        window=pix[gt:gb,gl:gr]
        if window.size==0:continue
        ink=window<145
        at=np.flatnonzero(ink.sum(axis=1)>=max(6,round(.63*width)))
        rules=[j for j in at if gt+j<=d.box[1]+.05*row.h and j>=5
               and np.max(ink[:max(1,j-3)].sum(axis=1),initial=0)>=3]
        if not rules:continue
        vote={}
        for lm,rm,tm,bm in ((.07,.10,.62,.06),(.13,.15,.70,.09),(.04,.07,.58,.08),(.11,.06,.75,.12)):
            crop=(max(0,round(d.box[0]-lm*width)),max(0,round(d.box[1]-tm*row.h)),
                  min(im.width,round(d.box[2]+rm*width)),min(im.height,round(d.box[3]+bm*row.h)))
            if crop[2]-crop[0]<9 or crop[3]-crop[1]<18:continue
            try:
                ans=re.sub(r"\s+","",formula(im.crop(crop))).strip("。，.,~")
                ans=re.sub(r"^\\(?:displaystyle|textstyle)|^=|(?:\\mid|\\vert|\|)$","",ans)
                ans=re.sub(r"\\(?:mathrm|mathbf|boldsymbol)\{(\\pi|[1-9]\d{0,2})\}",r"\1",ans)
                frac=re.fullmatch(r"\\(?:d|t)?frac\{(\\pi|[1-9]\d{0,2})\}\{([1-9]\d{0,2})\}",ans)
                if frac:
                    key=(frac[1],frac[2]);vote[key]=vote.get(key,0)+1
            except (GeometryError,ValueError,RuntimeError,ArithmeticError,TypeError):continue
        if len(vote)!=1:
            return stem,"截平面的整数读数下方有叠排分式的迹象；局部复读未能确认完整常数。请对照原图。"
        (num,den),count=next(iter(vote.items()))
        if den!=d.text.strip() or count<2:
            return stem,"截平面的整数可能只读到了分母；请核对原图中的分子和分母。"
        value=f'{num[1:] if num.startswith(chr(92)) else num}/{den}'
        revised=[ReadRow((row.box[0],min(row.box[1],gt),max(row.box[2],d.box[2]),max(row.box[3],d.box[3])),
                         row.text.rstrip()+" "+value) if u is row else u for u in revised if u is not d]
    return revised,None


def _recover_visual(im,stem,formula,text_line):
    if not stem or formula is None:return stem
    stem=[_recover_set_exponents(im,row,formula) for row in stem]
    def read(box):
        try:return formula(im.crop(tuple(map(int,box))))
        except (GeometryError,ValueError,RuntimeError):return ""
    for i, row in enumerate(tuple(stem)):
        if not row.text.rstrip().endswith("="):
            continue
        nums = [(j, r) for j, r in enumerate(stem)
                if re.fullmatch(r"\s*(?:\u03c0|pi)\s*", r.text)
                and row.box[2]-row.h*.35 <= r.box[0] <= row.box[2]+row.h*.75
                and r.cy < row.cy]
        for j, num in nums:
            den = [(k, r) for k, r in enumerate(stem) if re.fullmatch(r"\s*\d{1,3}\s*", r.text)
                   and num.cy + .30*row.h < r.cy < num.cy + 1.5*row.h
                   and abs((num.box[0]+num.box[2])-(r.box[0]+r.box[2]))<.45*row.h]
            if len(den) != 1:
                continue
            k, d = den[0]
            bounds = (max(0,min(num.box[0],d.box[0])-int(.12*row.h)),
                      max(0,num.box[1]-int(.09*row.h)),
                      min(im.width,max(num.box[2],d.box[2])+int(.12*row.h)),
                      min(im.height,d.box[3]+int(.08*row.h)))
            raw = re.sub(r"\s+","",read(bounds)).strip(".,")
            raw = re.sub(r"^[=:|]+|(?:\\mid|\\vert|\|)$", "", raw)
            raw = re.sub(r"\\(?:boldsymbol|mathbf|mathrm)\{\\pi\}", r"\\pi", raw)
            match = re.fullmatch(r"\\(?:d|t)?frac\{\\pi\}\{([1-9][0-9]{0,2})\}",raw)
            if match and match[1] == d.text.strip():
                joined = ReadRow((row.box[0],row.box[1],bounds[2],row.box[3]),row.text+" pi/"+match[1])
                return _recover_visual(im,[joined if n==i else r for n,r in enumerate(stem)
                                           if n not in (j,k)],formula,text_line)
    new=[]; skip=set()
    for i,r in enumerate(stem):
        if r.text.rstrip().endswith("="):
            narrow=[(j,k) for j,k in enumerate(stem) if j!=i and re.fullmatch(r"π\s*[-−_]?\s*\d*",k.text.strip())
                    and r.box[2]-r.h*.23<=k.box[0]<r.box[2]+r.h*.75 and abs(k.cy-r.cy)<r.h*.95]
            if narrow:
                j,k=min(narrow,key=lambda w:abs(w[1].box[0]-r.box[2]))
                l=max(0,k.box[0]-r.h*.16);t=max(0,min(r.box[1],k.box[1])-r.h*.12)
                rr=min(im.width,k.box[2]+r.h*.16);b=min(im.height,max(r.box[3]+r.h*.31,k.box[3])+r.h*.10)
                m=re.fullmatch(r"(?:=)?\\(?:d|t)?frac\{\\pi\}\{(\d+)\}",
                               re.sub(r"\s+","",read((l,t,rr,b)).strip(" .,")))
                if m and int(m[1])>0:
                    skip.add(j)
                    for u,g in enumerate(stem):
                        if g.text.strip()==m[1] and l<=g.box[0] and g.box[2]<=rr and t<=g.cy<=b:skip.add(u)
                    new.append((i,ReadRow((r.box[0],r.box[1],int(rr),r.box[3]),r.text+f" pi/{m[1]}")))
                    continue
        new.append((i,r))
    rows=[r for i,r in new if i not in skip]
    if text_line is None:return rows
    repaired=[]
    for row in rows:
        literal=re.fullmatch(r"\s*([xyz])\s*2\s*=\s*(\d+\s*[xyz])\s*[,，.]?\s*",row.text)
        if literal and row.box[2]-row.box[0]<row.h*4:
            l,t,r,b=row.box
            for grow,up,trim,shift in ((.09,.09,.30,.17),(.04,.02,.33,.13),(.07,.09,.28,.25)):
                crop=(max(0,int(l+row.h*grow)),max(0,int(t-row.h*up)),
                      min(im.width,int(r-row.h*trim)),min(im.height,int(b-row.h*shift)))
                if crop[2]-crop[0]<28 or crop[3]-crop[1]<28:continue
                try:flat=text_line(im.crop(crop)).replace(" ","")
                except (ValueError,RuntimeError):continue
                exact=literal[1]+"²="+literal[2].replace(" ","")
                if exact not in flat and exact.replace("²","^2") not in flat:continue
                raw=_strip_math_layout(read(crop))
                try:
                    parts=_REL.split(_normalize_relation(raw))
                    if len(parts)!=2 or _geo_expr(parts[0])!=XYZ["xyz".index(literal[1])]**2 or _geo_expr(parts[1])!=_geo_expr(literal[2]):continue
                except (GeometryError,ValueError,TypeError):continue
                row=ReadRow(row.box,exact+("," if "," in row.text else ""))
                break
        repaired.append(row)
    rows=repaired
    extra=[]
    for tail in tuple(rows):
        if not re.match(r"^\s*(?:所围成|之间的部分)",tail.text) or tail.box[0]<im.width*.35:
            continue
        l=int(max(0,min(x.box[0] for x in rows if re.search(_CHN,x.text))-tail.h*.1))
        t=int(max(0,tail.box[1]-tail.h*.37));r=int(tail.box[0]+tail.h*.03);b=int(min(im.height,tail.box[3]+tail.h*.58))
        if r-l<tail.h*3:continue
        try:flat=text_line(im.crop((l,t,r,b)))
        except (ValueError,RuntimeError):continue
        if not flat or not re.search(r"及平面|与平面|介于",flat):continue
        raw=_strip_math_layout(read((l,t,r,b)))
        anchor=re.search(r"(?<![A-Za-z])(?:y|z|x)\s*[=<>]",raw)
        if not anchor:continue
        raw=raw[anchor.start():]
        if "介于" in flat:
            if _math_pairs(flat)!=["x","x"]:continue
            values=re.findall(r"x\s*=\s*\\(?:d|t)?frac\s*\{\s*\\pi\s*\}\s*\{\s*(\d+)\s*\}",raw)
            if len(values)!=2 or any(int(i)==0 for i in values):continue
            found=f"介于 x=pi/{values[0]} 及 x=pi/{values[1]}"
        else:
            if len(_math_pairs(flat))<2 or _math_pairs(flat)!=_math_pairs(raw):continue
            try:
                for part in _split(_normalize_relation(raw)):
                    if not _REL.search(part):raise ValueError()
                    for term in _REL.split(part):_geo_expr(term)
            except (GeometryError,ValueError,TypeError,SyntaxError):continue
            found="及平面 "+raw
        if any(x.box[0]<tail.box[0] and abs(x.cy-tail.cy)<tail.h*.6 and
               len(_math_pairs(x.text))>=len(_math_pairs(found)) for x in rows):
            continue
        extra.append(ReadRow((l,tail.box[1],tail.box[0]-2,tail.box[3]),found))
        rows=[x for x in rows if x is tail or not (l<x.box[0]<r and t<x.cy<b and not re.search(_CHN,x.text))]
    return rows+extra


def _bounded_polyhedral_boundary(s):
    """Keep the entire outward shell of a uniquely enclosed numeric polyhedron."""
    m=re.search(r"(?:(?:其中|设|令)\s*)?(?:[ΣS]\s*(?:是|为|取)\s*(?:由)?\s*)平面\s*([^。;；]{1,270}?)"
                r"(?:所围成|所围|围成)\s*(?:的)?(?:空间区域|区域|空间立体|立体|几何体|四面体|多面体)\s*的?"
                r"(?:整个边界曲面|完整边界曲面|全表面|整个表面|边界曲面|表面)\s*(?:的)?"
                r"(外侧)?\s*[。.]?\s*$",s)
    if not m or re.search(r"内侧|去掉|除去|不含|开口|空心|另一|或|之间",m[0]):
        return None
    # A surface without an explicit whole-shell cue can instead be a named
    # face. "表面外侧" of the entire enclosed 3D object is unambiguous.
    if not m[2] and '整个' not in m[0] and '全表面' not in m[0] and '边界曲面' not in m[0]:
        return None
    raw=m[1].strip()
    has_coordinate=re.search(r"(?:及|和|与|,)\s*(?:三|三个)坐标(?:平)?面\s*$",raw)
    if has_coordinate:
        raw=raw[:has_coordinate.start()]
    raw=re.sub(r"(?:及|和|与)(?:平面)?\s*(?=[xyz0-9+\-(])",",",raw)
    fields=list(XYZ) if has_coordinate else []
    for piece in raw.split(','):
        piece=re.sub(r"^\s*平面\s*","",piece.strip())
        if not piece or _REL.findall(piece)!=["="]:
            return None
        try:
            left,right=map(_geo_expr,_normalize_relation(piece).split("="))
        except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError):
            return None
        residual=sp.expand(left-right)
        if residual.free_symbols-set(XYZ) or _poly(residual) is None or _poly(residual).total_degree()!=1:
            return None
        fields.append(residual)
    if len(fields)!=len(set(fields)) or not 4<=len(fields)<=6:
        return None
    certified=_oriented_planes(fields,XYZ)
    if certified is None:
        return None
    signs,_=certified
    formula="边界曲面: "+_join((_condition(e,"<=" if sign>0 else ">=",0)
                          for e,sign in zip(fields,signs)),[])
    from .problem_parser import parse_problem
    try:
        if parse_problem(formula).kind!="surface":
            return None
    except GeometryError:
        return None
    return Exercise(formula,"根据平面确定唯一有界的立体，只提取它的整个外表面，不把内部当做曲面。",s)


def _decode_region(text,diagnostics=None):
    text=clean_question_text(text)
    if not text or _has_subproblems(text):
        return None
    text=text.translate(_CN_DASH)
    # A parenthesized arithmetic continuation belongs to the same equation,
    # not a fresh constraint. Require a final enclosure phrase and only
    # replace a line break already anchored by the relation on its left.
    if re.search(r"所?围成.{0,7}(?:区域|立体)",text):
        text=re.sub(r"([xyz]\s*=\s*[^=。;\n]{0,90}?[xyz0-9)])[^\S\n]*\n[^\S\n]*"
                    r"(?=[+*/-]\s*\([^=。;\n]{1,80}\))",r"\1",text)
    # Never let a general fallback reinterpret an ambiguous digit after a
    # coordinate group in a declared set. Visual recovery precedes this step.
    for body in re.findall(r"[ΩΩD]\s*=\s*\{[^{}|∣]*[|∣]([^{}]{1,420})\}",text):
        if re.search(r"\([xyz][+\-]\d{1,3}\)\s*[234](?![\d.])",body):
            if diagnostics is not None:
                diagnostics['status']='formula_read_incomplete'
                diagnostics.setdefault('unresolved_math',[]).append(body)
            return None
    # Terminal printed figure numbers are references, not equation grouping.
    # Do not remove "如图" prose or any non-reference parenthesis.
    text=re.sub(r"\(\s*图\s*\d{1,3}(?:[-.–—]\d{1,4})+\s*\)(?=\s*[。.]?\s*$)", "", text)
    for raw,op in ((r"\leqslant","<="),(r"\geqslant",">="),(r"\leq","<="),
                   (r"\geq",">="),(r"\le","<="),(r"\ge",">="),(r"\lt","<"),(r"\gt",">")):
        text=re.sub(re.escape(raw)+r"(?![A-Za-z])",lambda m:op,text)
    text=re.sub(r'(?<=[\u3400-\u9fffΩΩ])\s+(?=[\u3400-\u9fffΩΩ])','',text)
    text=re.sub(r'(?<=[ΩΩ])\s*(?:\\colon|[:：])',':',text)
    text=re.sub(r'\\(?:bf|it|mathrm|mathbf)\b','',text)
    text=re.sub(r'\\ +',' ',text)
    # Keep separate regions distinct; don't intersect Omega and Omega_1.
    if re.search(r"[ΩΩ](?:[_₁₂]|\d)",text):
        return None
    text=text.replace("三个坐标面","三个坐标平面")
    text=re.sub(r"∑\s*(?=(?:为|是|取)[\s]*(?:平面|球面|圆柱面|曲面|抛物面|锥面|椭球面))","Σ",text)
    text=re.sub(r"曲线\s*[「Г]\s*(?=是|为|:)","曲线 Γ ",text)
    # A printed Gamma can be read as an opening corner. Repair only its
    # grammatical role in a declared plane/surface intersection, never inside math.
    if re.search(r"其中\s*[「Г]\s*(?:是|为)\s*(?:平面|球面|锥面|曲面|立方体|长方体|空间区域)[^。]{0,220}(?:交线|三角形的(?:整个)?边界|(?:所)?截(?:出|得|成)?的曲线)",text):
        text=re.sub(r"(其中\s*)[「Г](?=\s*(?:是|为))",r"\1Γ",text,count=1)
        text=re.sub(r"(z\s*轴正向\s*(?:看去|看)[,，]?)\s*[「Г](?=\s*(?:是|为|取))",r"\1Γ",text,count=1)
    # A left-corner glyph sometimes replaces a one-letter named path at
    # the start of a sentence. The explicit circle clause still fixes shape.
    text=re.sub(r"(设\s*)[「Г]\s*(?=(?:是|为)\s*圆周\s*[(xy])",r"\1L",text)
    # OCR may mistake a one-letter path label for a corner glyph. A
    # declared straight move with both printed endpoint tuples supplies
    # the missing semantic role; the segment converter still verifies it.
    if re.search(r"其中\s*[「Г]\s*(?:是|为)\s*从\s*(?:点\s*)?\([^()]{3,70}\)\s*"
                 r"(?:到|至)\s*(?:点\s*)?\([^()]{3,70}\)\s*的\s*(?:一段直线|直线段|线段)",text):
        text=re.sub(r"(其中\s*)[「Г](?=\s*(?:是|为))",r"\1Γ",text,count=1)
    if converted:=explicit_text_conversion(text):
        formula,explanation,*evidence=converted
        return Exercise(formula,explanation,text,evidence[0] if evidence else None)
    if shell:=_bounded_polyhedral_boundary(text):
        return shell
    if re.search(r"全表面|整个表面|整个边界曲面",text):
        return None
    if re.search(r"绕|旋转",text):
        return _rotation(text)
    if "交线" in text and "球面" in text and "平面" in text:
        stem=text[:text.index("交线")]
        match=re.search(r"球面\s*(.*?)\s*(?:与|和)\s*平面\s*(.*?)\s*的?$",stem,re.S)
        if match:
            equations=[]
            for item in match.groups():
                try:
                    parts=_REL.split(_normalize_relation(item))
                    if len(parts)!=2 or len(_REL.findall(item))!=1:raise ValueError()
                    lhs,rhs=map(_geo_expr,parts);equations.append(sp.expand(lhs-rhs))
                except (ValueError,GeometryError,TypeError,SyntaxError):
                    return None
            sphere,plane=equations
            radial=sphere.coeff(x,2)
            if (radial.is_positive is not True or
                    not all(_poly(q) is not None for q in equations) or
                    _poly(sp.expand(sphere-radial*XYZ2)).total_degree()>1 or
                    _poly(plane).total_degree()!=1):
                return None
            return Exercise(_join([_condition(equations[0],"=",0),_condition(equations[1],"=",0)]),
                            "仅提取球面和平面的几何交线，不改变题目给出的积分方向。",text)
    # The integrand is not a geometry condition. Start at the first shown region.
    marker=re.search(r"其中[^\n]{0,8}(?:Ω|由|为|是|:)|Ω\s*[:：]|(?:设|若)?\s*[ΩΩV]\s*(?:为|由|是由|是)|(?:球体|曲面|抛物面|圆柱)[^。\n]{0,90}位于",text)
    if marker:
        if "位于" not in marker[0]:text=text[marker.start():]
    elif (point:=re.search(r"(?:是由|由)(?=(?:平面|曲面|抛物面|球面|[xyz]))",text)):
        text=text[point.start():]
    if re.search(r"(?<![A-Za-z])[Iⅈ]\s*=.*[∫∬∭]",text):
        text=re.split(r"(?<![A-Za-z])[Iⅈ]\s*=.*[∫∬∭]",text,maxsplit=1)[0]
    if re.search(r"(?:\u03c0|\\pi|(?<![A-Za-z])pi)\s+\d+(?![\w.^])", text):
        return None
    contextual=text
    answer=re.search(r"则(?:三重积分|此区域|该区域|V\s*=|I\s*=)|化为(?:球面?|柱面?)坐标系",text)
    if answer and _REL.search(text[:answer.start()]):
        # "then compute I" and coordinate-change instructions are not constraints.
        text=text[:answer.start()]
    tail=re.search(r"(?:所确定的区域|所?围(?:成)?(?:的(?:闭)?区域|的立体)?|的公共部分)(?=.{0,7}(?:[,.。]|$|的|则))",text)
    if tail and not any(k in text[tail.start():] for k in ('介于','之间')):
        rest=text[tail.end():]
        if not re.search(r"(?<![A-Za-z])[xyzRabhk]\s*(?:[<>=!])",rest):
            text=text[:tail.end()]
    side=[]
    def guard(m):
        side.append(f'{m[1]} {m[2]} 0')
        return ' '
    text=_SIDE.sub(guard,text)
    text=re.sub(r"(?:在|位于)?[\u3400-\u9fffΩΩ]+",";",text)
    text=re.sub(r"(\d+)\s*°",r"\1",text)
    text=re.sub(r"(?<![A-Za-z])(?:dv|dxdydz)\b",";",text)
    text=re.sub(r"[A-D]\.?\s*$","",text.strip())
    text=text.replace(r'\,',' ').replace(r'\;',' ').replace(r'\!',' ')
    items=[]
    output_source=[]
    for candidate in re.split(r"[,;\n]",text):
        # Retain the closing groups of algebraic expressions.
        s=candidate.strip().strip(" :：!?.。~")
        if not _REL.search(s):continue
        if not re.search(r"(?<![A-Za-z])[xyz](?![A-Za-z])",s):
            if re.fullmatch(r'[ahrbRkH]\s*(?:<=|>=|<|>)\s*(?:[+-]?\d+(?:\.\d+)?)',s):
                side.append(s)
                continue
            # Unattached I= expressions belong to the question's integrand.
            if re.match(r"^[IV]\s*=",s):continue
            if not re.search(r"x|y|z",s):continue
        s=s.lstrip(' :').rstrip(' .。')
        if re.search(r"∫|∬|∭|\\int|[IV]\s*=",s):continue
        # The colon denotes a region name, never a term in an expression.
        s=re.sub(r"^(?:\(\s*)?[\s.:]*(?:[ΩΩV]\s*[:：]|\([^()]{1,2}\)\s*)","",s)
        try:
            s=_normalize_relation(s)
            clauses=_REL.split(s)
            terms=[_geo_expr(f) for f in clauses]
        except (GeometryError,ValueError,SyntaxError,TypeError):
            if diagnostics is not None:
                diagnostics.setdefault('unresolved_math',[]).append(candidate.strip()[:180])
                diagnostics['status']='formula_read_incomplete'
            return None
        if len(terms)<2 or not any(t.free_symbols&set(XYZ) for t in terms):
            continue
        rels=[(l,op,r) for l,op,r in zip(terms,_REL.findall(s),terms[1:])]
        if any(op=="!=" for _,op,_ in rels):return None
        items.extend(rels);output_source.append((s,rels))
    return _propose(items,side,contextual,output_source)

def _fmt(a):
    return sp.sstr(a).replace("**","^")

def _join(clauses,side=()):
    return "; ".join(dict.fromkeys([*clauses,*side]))

def _condition(left,op,right):
    return f'{_fmt(left)} {op} {_fmt(right)}'

def _eq_kind(e):
    return sp.expand(e[0]-e[2])

def _poly(e):
    try:return sp.Poly(e,*XYZ)
    except sp.PolynomialError:return None

def _axis_value(e,s):
    e=sp.expand(e)
    k=e.coeff(s)
    if k==0 or k.free_symbols:return None
    rest=sp.expand(e-k*s)
    if rest.free_symbols&set(XYZ):return None
    return sp.simplify(-rest/k)

def _height(e,s=z):
    e=sp.expand(e)
    k=e.coeff(s)
    if not k or k.free_symbols:return None
    rest=sp.expand(e-k*s)
    if s in rest.free_symbols:return None
    return sp.simplify(-rest/k)

def _positive_param(expr,side):
    s=sp.sympify(expr)
    if s.is_positive is True:return True
    words={a.split()[0] for a in side if re.fullmatch(r'\w+\s*>\s*0',a)}
    return bool(s.is_Symbol and str(s) in words)

def _oriented_planes(fields,axes):
    n=len(axes)
    if not (n+1<=len(fields)<=6):return None
    A=[];B=[]
    for expr in fields:
        row=np.array([float(sp.diff(expr,s)) for s in axes])
        if np.linalg.norm(row)==0:return None
        A.append(row);B.append(float(expr.subs({s:0 for s in axes})))
    A=np.array(A);B=np.array(B)
    norms=np.linalg.norm(A,axis=1)
    A/=norms[:,None];B/=norms
    intersect=[]
    for ix in itertools.combinations(range(len(fields)),n):
        s=A[list(ix)]
        if abs(np.linalg.det(s))>1e-9:
            intersect.append(np.linalg.solve(s,-B[list(ix)]))
    if len(intersect)<n+1:return None
    v=np.array(intersect)
    vals=v@A.T+B
    sign=[]
    for bits in itertools.product((1.,-1.),repeat=len(fields)):
        bits=np.array(bits)
        # A full-rank polyhedral recession cone is pointed. If it is
        # nontrivial it has an extreme ray at an intersection of n-1 planes.
        signed=A*bits[:,None]
        if np.linalg.matrix_rank(signed)!=n:continue
        rays=[]
        for ix in itertools.combinations(range(len(fields)),n-1):
            u=A[ix[0]]
            ray=np.array((-u[1],u[0])) if n==2 else np.cross(u,A[ix[1]])
            length=np.linalg.norm(ray)
            if length>1e-8:rays.append(ray/length)
        if any(np.max(signed@ray)<1e-9 or np.max(signed@(-ray))<1e-9 for ray in rays):continue
        keep=np.all(vals*bits[None]<=1e-8,axis=1)
        points=np.unique(np.round(v[keep],12),axis=0)
        if len(points)<n+1 or np.linalg.matrix_rank(points-points[0])!=n:continue
        if any(np.linalg.matrix_rank(q-q[0])<n-1 if len(q) else True
               for q in (points[np.abs(points@row+b)<1e-7] for row,b in zip(A,B))):
            continue
        sign.append((bits,points))
    if len(sign)!=1:return None
    return sign[0]

def _radial_level(e,q=XY2):
    e=sp.expand(e)
    k=e.coeff(x,2)
    if not k or k.free_symbols:return None
    rest=sp.expand(e-k*q)
    if rest.free_symbols&set(XYZ):return None
    return sp.simplify(-rest/k)

def _paraboloid_cap(fields,side):
    if len(fields)!=2:return None
    for curved,plane in (fields,fields[::-1]):
        level=_axis_value(plane,z)
        graph=_height(curved,z)
        if level is None or graph is None:continue
        poly=_poly(graph)
        if poly is None:continue
        k=graph.coeff(x,2)
        apex=sp.expand(graph-k*XY2)
        if k.is_real is not True or not k or k.free_symbols or apex.free_symbols&set(XYZ):continue
        if k.is_positive is True and _positive_param(level-apex,side):
            return [_condition(z,">=",graph),_condition(z,"<=",level)]
        if k.is_negative is True and _positive_param(apex-level,side):
            return [_condition(z,"<=",graph),_condition(z,">=",level)]
    return None

def _xy_between(fields):
    vertical=[e for e in fields if z not in e.free_symbols]
    caps=[e for e in fields if z in e.free_symbols]
    if len(caps)!=2:return None
    if vertical and all(_poly(e) is not None and _poly(e).total_degree()==1 and
                        not(e.free_symbols-set(XYZ)) for e in vertical):
        poly=_oriented_planes(vertical,(x,y))
        if poly is None:return None
        bits,v=poly
        heights=[_height(e) for e in caps]
        if None in heights:return None
        for low,high in (heights,heights[::-1]):
            if low!=0:continue
            g=sp.Poly(high,x,y)
            if (np.min(v)<-1e-8 or any(c.is_nonnegative is not True for c in g.coeffs())
                    or not any(c.is_positive is True for c in g.coeffs())):continue
            return [_condition(e,"<=" if sign>0 else ">=",0) for e,sign in zip(vertical,bits)]+[
                _condition(z,">=",low),_condition(z,"<=",high)]
    if len(vertical)==1:
        value=_radial_level(vertical[0])
        heights=[_height(e) for e in caps]
        if value is None or value.is_positive is not True or None in heights:return None
        for low,high in (heights,heights[::-1]):
            gap=sp.expand(high-low)
            poly=_poly(gap)
            if poly is not None and poly.total_degree()<=1:
                c=gap.subs({x:0,y:0})
                slope=sp.sqrt(sp.diff(gap,x)**2+sp.diff(gap,y)**2)
                nonnegative=(c-sp.sqrt(value)*slope).is_nonnegative is True and c.is_positive is True
            else:
                nonnegative=gap in (XY2,sp.sqrt(XY2))
            if nonnegative:
                return [_condition(XY2,"<=",value),_condition(z,">=",low),_condition(z,"<=",high)]
    return None

def _saddle_triangle(fields,context):
    """The bounded component of a saddle, flat cap and vertical plane.

    The graph meets the cap in two perpendicular lines. A nonparallel
    vertical plane cuts both of those lines away from their crossing. The
    only bounded planar component is the triangle of the three lines;
    the graph/cap order follows from the saddle's sign inside that triangle.
    """
    if len(fields)!=3 or re.search(r"外部|外侧|空心|扣除|去掉|第一卦限|公共部分|交线|边界曲面|全表面|对称|(?:x|y|z)轴.{0,4}正",context):
        return None
    wall=[e for e in fields if not e.has(z)]
    if len(wall)!=1 or wall[0].free_symbols-{x,y}:
        return None
    wall=wall[0]
    if _poly(wall) is None or _poly(wall).total_degree()!=1:
        return None
    a,b=wall.coeff(x),wall.coeff(y)
    if not a or not b:
        return None
    caps=[e for e in fields if e.has(z)]
    levels=[_axis_value(e,z) for e in caps]
    fixed=[i for i,l in enumerate(levels) if l is not None]
    if len(fixed)!=1:
        return None
    level=levels[fixed[0]]
    graph=_height(caps[1-fixed[0]],z)
    if graph is None or (graph-level).free_symbols-{x,y}:
        return None
    gap=sp.expand(graph-level)
    mixed=gap.coeff(x,1).coeff(y,1)
    if mixed.is_real is not True or not mixed:
        return None
    cx=-gap.coeff(y,1).subs(x,0)/mixed
    cy=-gap.coeff(x,1).subs(y,0)/mixed
    if sp.expand(gap-mixed*(x-cx)*(y-cy))!=0:
        return None
    offset=sp.simplify(-wall.subs({x:cx,y:cy}))
    dx,dy=offset/a,offset/b
    if dx.is_nonzero is not True or dy.is_nonzero is not True or any(q.is_real is not True for q in (dx,dy)):
        return None
    direction=mixed*dx*dy
    low,high=(level,graph) if direction.is_positive is True else (graph,level)
    return [_condition(x,">=" if dx.is_positive else "<=",cx),
            _condition(y,">=" if dy.is_positive else "<=",cy),
            _condition(wall,"<=" if offset.is_positive else ">=",0),
            _condition(z,">=",low),_condition(z,"<=",high)]


def _two_walls_crossing_graphs(fields):
    """Certify a unique bounded chamber between two graphs and two vertical planes.

    The height difference must factor into two distinct rational lines.
    Enumerate exact planar arrangement cells and reject an unbounded cell,
    a lower-dimensional contact, or a candidate missing a named wall.
    """
    if len(fields)!=4 or any(e.free_symbols-set(XYZ) for e in fields):
        return None
    answers=[]
    for h in XYZ:
        xy=tuple(v for v in XYZ if v!=h)
        walls=[e for e in fields if not e.has(h)]
        heights=[_height(e,h) for e in fields if e.has(h)]
        if len(walls)!=2 or len(heights)!=2 or None in heights:
            continue
        def coeffs(e):
            try:
                q=sp.Poly(e,*xy,domain=sp.QQ)
            except (sp.PolynomialError,sp.polys.polyerrors.CoercionFailed):
                return None
            if q.total_degree()!=1:return None
            a,b,c=[q.coeff_monomial(t) for t in (*xy,1)]
            k=a or b
            return a/k,b/k,c/k
        try:
            delta=sp.Poly(heights[1]-heights[0],*xy,domain=sp.QQ)
        except (sp.PolynomialError,sp.polys.polyerrors.CoercionFailed):
            continue
        if delta.total_degree()!=2:
            continue
        _,factors=delta.factor_list()
        if len(factors)!=2 or any(mult!=1 for _,mult in factors):
            continue
        lines=[coeffs(e) for e in walls]+[coeffs(f.as_expr()) for f,_ in factors]
        if None in lines or len(set(lines))!=4:
            continue
        if lines[2][0]*lines[3][1]==lines[3][0]*lines[2][1]:
            continue
        def at(line,point):
            return line[0]*point[0]+line[1]*point[1]+line[2]
        crossings=set()
        for (a,b,c),(d,e,f) in itertools.combinations(lines,2):
            det=a*e-b*d
            if det:
                crossings.add(((b*f-c*e)/det,(c*d-a*f)/det))
        rays={(s*b,-s*a) for a,b,_ in lines for s in (-1,1)}
        for signs in itertools.product((-1,1),repeat=4):
            # A nontrivial planar recession cone has a ray on one
            # of its supporting lines. No viewport cutoff can certify it.
            if any(all(s*(a*u+b*v)>=0 for s,(a,b,_) in zip(signs,lines))
                   for u,v in rays):
                continue
            points=[point for point in crossings
                    if all(s*at(line,point)>=0 for s,line in zip(signs,lines))]
            if len(points)<3 or any(sum(at(wall,pt)==0 for pt in points)<2 for wall in lines[:2]):
                continue
            center=tuple(sum(pt[i] for pt in points)/len(points) for i in (0,1))
            if not all(s*at(line,center)>0 for s,line in zip(signs,lines)):
                continue
            lower,upper=heights
            if delta.eval(dict(zip(xy,center)))<0:lower,upper=upper,lower
            edges=[_condition(a*xy[0]+b*xy[1]+c,">=" if s>0 else "<=",0)
                   for s,line in zip(signs,lines)
                   for a,b,c in (line,)
                   # A factor meeting only a corner is redundant in this bounded cell.
                   if sum(at(line,pt)==0 for pt in points)>=2]
            answers.append([*edges,_condition(h,">=",lower),_condition(h,"<=",upper)])
    if len(answers)==1:return answers[0]
    return None


def _root_side(fields):
    if len(fields) not in (4,6):return None
    goal=y-sp.sqrt(x)
    target=[e for e in fields if sp.expand(e-goal)==0 or sp.expand(e+goal)==0]
    if len(target)!=1:return None
    other=[e for e in fields if e!=target[0]]
    ty=[e for e in other if _axis_value(e,y)==0]
    tz=[e for e in other if _axis_value(e,z)==0]
    slope=[e for e in other if _height(e)==-x or (_height(e) is not None and sp.simplify(_height(e)+x).is_positive is True)]
    if len(ty)!=1 or len(tz)!=1 or len(slope)!=1:return None
    cap=sp.simplify(_height(slope[0])+x)
    xf=[e for e in other if e not in ty+tz+slope]
    if not xf and cap.is_positive is True:lo,hi=sp.S.Zero,cap
    elif len(xf)==2:
        values=[_axis_value(e,x) for e in xf]
        if None in values:return None
        lo,hi=sorted(values,key=float)
        if lo.is_nonnegative is not True or (hi-lo).is_positive is not True or (cap-hi).is_nonnegative is not True:return None
    else:return None
    return [f'{_fmt(lo)} <= x <= {_fmt(hi)}','0 <= y <= sqrt(x)',f'0 <= z <= {_fmt(cap-x)}']

def _partial_surface(fields,context):
    if '位于' not in context:return None
    if len(fields)==2 and '内部' in context and '球' in context and '抛物面' in context:
        e0,e1=fields
        s=_poly(e0)
        if s is not None and e0.coeff(x,2)==e0.coeff(y,2)==e0.coeff(z,2)!=0 and _height(e1)==XY2:
            return [_condition(e0,"=",0),_condition(z,">=",XY2)]
    if len(fields)==3 and '圆柱' in context and '之间' in context:
        q,r=(_radial_level(e) for e in fields[1:])
        if q is not None and r is not None and q!=r and all(v.is_positive for v in (q,r)):
            a,b=sorted((q,r),key=float)
            return [_condition(fields[0],"=",0),_condition(XY2,">=",a),_condition(XY2,"<=",b)]
    return None

def _rotation(s):
    # Existing rotation certificate handles the generating meridian and both caps.
    from .problem_parser import parse_problem
    if not re.search(r"绕\s*[xyz]\s*轴",s,re.I) or "一周" not in s or not re.search(r"围成|所围",s):
        return None
    start=s.find('其中')
    if start>=0:s=s[start:]
    else:
        i=re.search(r"Ω\s*[:：]?|由曲线",s)
        if not i:return None
        s=s[i.start():]
    s=re.sub(r"(\u66f2\u7ebf\s*)[{}](?=\s*[xyz]\s*(?:\^\s*2|=))",r"\1",s)
    s=re.sub(r"\s+"," ",s).strip()
    try:
        spec=parse_problem(s)
        if spec.kind!="solid":return None
    except (ValueError,TypeError,ArithmeticError):return None
    return Exercise(spec.normalized.replace("**","^"),"按题干明确的一周旋转与截平面提取。",s)

def _radial_cone_closure(fields,side,context):
    if len(fields)!=2 or re.search(r"外|空心|挖去|第一卦限|之间的部分|交线",context):
        return None
    for cone,other in (fields,fields[::-1]):
        g=_height(cone,z)
        if g is None or not g.is_Pow or g.exp!=sp.S.Half:
            continue
        base=sp.expand(g.base)
        k=base.coeff(x,2)
        if k.is_positive is not True or k.free_symbols or sp.expand(base-k*XY2)!=0:
            continue
        level=_axis_value(other,z)
        if level is not None and _positive_param(level,side):
            return [_condition(z,">=",g),_condition(z,"<=",level)]
        top=_height(other,z)
        if top is not None and top.is_Pow and top.exp==sp.S.Half:
            # The printed upper hemisphere graph is equivalent to the sphere
            # only after the conical lower wall has proved nonnegative height.
            radius=sp.expand(top.base+XY2)
            if radius.is_positive is True and not radius.free_symbols:
                return [_condition(XYZ2,"<=",radius),_condition(z,">=",g)]
        radial=_radial_level(other,XYZ2)
        if radial is not None and (radial.is_positive is True or
                                   radial.is_Pow and radial.exp==2 and _positive_param(radial.base,side)):
            return [_condition(XYZ2,"<=",radial),_condition(z,">=",g)]
    return None


def _numeric_root_level_closure(fields, context):
    if len(fields)!=2 or re.search(r"外侧|外部|空心|另|去掉|交线|挖去|部分之外",context):
        return None
    for axis in XYZ:
        uv=[q for q in XYZ if q!=axis]
        for eq,plane in (fields,fields[::-1]):
            graph=_height(eq,axis)
            h=_axis_value(plane,axis)
            if graph is None or h is None or h.free_symbols or h.is_real is not True:continue
            sign,root=graph.as_coeff_Mul()
            if sign not in (1,-1) or not root.is_Pow or root.exp!=sp.S.Half:continue
            p=sp.expand(root.base)
            q=-p.coeff(uv[0],2)
            r=-p.coeff(uv[1],2)
            if not(q.is_positive is True and r.is_positive is True and (sign*h).is_nonnegative is True):continue
            level=sp.expand(p+q*uv[0]**2+r*uv[1]**2)
            if level.free_symbols or (level-h*h).is_positive is not True:continue
            ellipsoid=axis*axis+q*uv[0]**2+r*uv[1]**2
            return [_condition(ellipsoid,"<=",level),_condition(axis,">=" if sign>0 else "<=",h)]
    return None


def _coaxial_numeric_graph_closure(fields,context):
    """Prove a unique bounded component between two radial graphs."""
    if len(fields)!=2 or re.search(r"外|空心|去掉|挖|分别|公共部分|交线|部分之外",context):
        return None
    pair=[_height(e,z) for e in fields]
    if any(g is None or g.free_symbols-set((x,y)) for g in pair):return None
    rr=sp.Symbol('_r',nonnegative=True,real=True)
    prof=[]
    for g in pair:
        h=sp.simplify(g.subs({x:rr,y:0}))
        if sp.simplify(g-h.subs(rr,sp.sqrt(XY2)))!=0:return None
        prof.append(h)
    low,top=prof
    if low==top:return None
    # Start from polynomials in radial distance, and handle a single positive
    # sphere-root cap only with a provably nonnegative lower function.
    if all(h.is_polynomial(rr) and sp.degree(h,rr)<=2 for h in prof):
        gap=sp.Poly(sp.expand(top-low),rr,domain=sp.QQ)
        roots=sp.roots(gap)
        if sum(roots.values())!=gap.degree():return None
        rr_pos=[q for q in roots if q.is_positive is True]
        if len(rr_pos)!=1 or any(q.is_real is True and q.is_nonnegative is None for q in roots):return None
        R=rr_pos[0]
        test=(top-low).subs(rr,R/2)
        if (test.is_positive is not True and test.is_negative is not True):return None
        a,b=pair if test.is_positive is True else pair[::-1]
        return [_condition(XY2,"<=",R**2),_condition(z,">=",a),_condition(z,"<=",b)]
    for cap,lower in (list(zip(prof,pair)),list(zip(prof,pair))[::-1]):
        root,unused=cap; poly,boundary=lower
        if (not root.is_Pow or root.exp!=sp.S.Half or not poly.is_polynomial(rr) or
                sp.degree(poly,rr)>2 or poly.coeff(rr,2).is_nonnegative is not True or
                poly.coeff(rr,1).is_nonnegative is not True or poly.subs(rr,0).is_nonnegative is not True):
            continue
        level=sp.expand(root.base+rr*rr)
        if level.free_symbols or level.is_positive is not True or (level-poly.subs(rr,0)**2).is_positive is not True:
            continue
        # sqrt(level-r²) strictly falls; the nonnegative lower graph does not
        # fall. There is exactly one intersection, and the axis side is bounded.
        return [_condition(XYZ2,"<=",level),_condition(z,">=",boundary)]
    return None

def _first_octant_cylinder(fields,context):
    if len(fields)!=5 or "第一卦限" not in context or re.search(r"外|空心|除了|去掉|投影",context):
        return None
    radial=[(e,_radial_level(e)) for e in fields]
    good=[(e,k) for e,k in radial if k is not None and k.is_positive is True]
    if len(good)!=1:
        return None
    cylinder,radius=good[0]
    remaining=[e for e in fields if e!=cylinder]
    walls=[e for e in remaining if _axis_value(e,x)==0 or _axis_value(e,y)==0]
    if len(walls)!=2 or not any(_axis_value(e,x)==0 for e in walls) or not any(_axis_value(e,y)==0 for e in walls):
        return None
    heights=[_axis_value(e,z) for e in remaining if e not in walls]
    if len(heights)!=2 or any(h is None or h.is_nonnegative is not True or h.free_symbols for h in heights) or heights[0]==heights[1]:
        return None
    lo,hi=sorted(heights,key=float)
    return [_condition(XY2,"<=",radius),f"{_fmt(lo)} <= z <= {_fmt(hi)}","x >= 0","y >= 0"]


def _propose(items,side,context,source):
    if not items:return None
    if "公共部分" in context and len(items)<2:return None
    if "空心" in context and sum(1 for l,_,r in items if sp.expand(l-r).has(x,y))<2:return None
    if all(op!="=" for _,op,_ in items):
        formula=_join((original for original,_ in source),side)
        return Exercise(formula,"提取题干里已写明的不等式，不把被积函数当边界。",context)
    if "之间的部分" in context or "位于" in context:
        if all(op=="=" for _,op,_ in items):
            fields=[_eq_kind(e) for e in items]
            if options:=_partial_surface(fields,context):
                return Exercise(_join(options,side),"按题目指定的位置裁剪曲面，不将其填成立体。",context)
    if not re.search(r"所?围成|围成|所围|闭区域|围住|之间的部分|四面体",context):
        return None
    fields=list(dict.fromkeys(_eq_kind(e) for e in items if e[1]=="="))
    if any(op!="=" for _,op,_ in items):return None
    if '三个坐标平面' in context:
        fields=list(dict.fromkeys([*fields,*XYZ]))
    if len(fields)==1:
        e=fields[0]
        if re.search(r"球面|椭球面",context) and not re.search(r"外|部分|截|半球|挖|空心|去掉",context):
            q=sp.hessian(e,XYZ)/2
            if (not(e.free_symbols-set(XYZ)) and _poly(e) is not None and
                    _poly(e).total_degree()==2 and (q.is_positive_definite is True or
                                                    (-q).is_positive_definite is True)):
                k=e if q.is_positive_definite is True else -e
                q=sp.hessian(k,XYZ)/2
                center=-q.inv()*sp.Matrix([sp.diff(k,v).subs(dict.fromkeys(XYZ,0)) for v in XYZ])/2
                if sp.simplify(k.subs(dict(zip(XYZ,center)),simultaneous=True)).is_negative is True:
                    return Exercise(_join([_condition(k,"<=",0)],side),
                                    "配方验证这个二次曲面封闭，仅取椭球内部。",context)
        rad=_radial_level(e,XYZ2)
        if rad is not None and (rad.is_positive is True or rad.is_Pow and rad.exp==2):
            return Exercise(_join([_condition(XYZ2,"<=",rad)],side),"球面围成的闭区域取球内。",context)
    if fields and all(_poly(e) is not None and _poly(e).total_degree()==1 and
                      not(e.free_symbols-set(XYZ)) for e in fields):
        group=_oriented_planes(fields,XYZ)
        if group is not None:
            bits,_=group
            return Exercise(_join((_condition(e,"<=" if b>0 else ">=",0) for e,b in zip(fields,bits)),side),
                            "平面围成的唯一有界立体，逐个半空间核对。",context)
    options=(_paraboloid_cap(fields,side) or _root_side(fields) or _xy_between(fields)
             or _radial_cone_closure(fields,side,context) or _numeric_root_level_closure(fields,context) or _coaxial_numeric_graph_closure(fields,context) or _first_octant_cylinder(fields,context)
             or _saddle_triangle(fields,context))
    if options is None and not re.search(r"外部|外侧|空心|扣除|去掉|第一卦限|在.{0,3}之间|各取|分别|公共部分|交线|整个边界|全表面",context):
        options=bounded_quadratic_graph_pair(fields) or parabolic_strip_cap(fields)
        if (options is None and not re.search(r"除去|挖去|去掉|切去|对称|投影|定向|旋转|上半|下半|第一象限|边界曲面|另取|或者",context)):
            if chamber:=_two_walls_crossing_graphs(fields):
                return Exercise(_join(chamber,side),"比较两个面的交线，把投影分成不同区域；只取唯一有界、且两道题设平面都构成边界的部分。",context)
    if options:
        return Exercise(_join(options,side),"按识别出的实际边界选取有界区域；请对照题图。",context)
    return None

def _replace_math(row,im,recognize_formula):
    if not row.glyphs or not _REL.search(row.text.translate(_CN_DASH)):return row.text
    if _REL.match(row.text.strip().translate(_CN_DASH)) or _SIDE.search(row.text.translate(_CN_DASH)):
        return row.text
    out=[];tokens=[]
    def emit():
        if not tokens:return
        txt="".join(t[0] for t in tokens)
        base=txt.translate(_CN_DASH)
        # Never send prose, a missing operand, coordinate declarations or an
        # isolated integrand to the single-formula model.
        if not _REL.search(base) or not re.search(r"[xyz]",base) or not re.search(r"[xyz0-9πRh)²³]\s*[\.,;]?\s*$",txt):
            out.append(txt);tokens.clear();return
        # Keep mathematical bounds next to the CJK text (e.g. 与平面 / 所围成).
        a=np.concatenate([np.asarray(t[2]) for t in tokens])
        left,top,right,bottom=_row_box(a)
        pad=max(2,int(row.h*.13))
        box=(max(0,left-pad),max(0,top-pad//2),min(im.width,right+pad),min(im.height,bottom+pad//2))
        if box[2]-box[0]>20 and box[3]-box[1]>15:
            try:
                new=_strip_math_layout(recognize_formula(im.crop(box)))
                if txt.lstrip().startswith((':','：')):
                    new=': '+re.sub(r'^\s*(?:\d+\s*)?[:：]\s*','',new)
                # Preserve optional attached parameter hypotheses and don't
                # replace well-formed, differing comparisons automatically.
                if new and _REL.search(normalize_math(new)) and not re.search(r"\\(?:int|text|begin|mathbf|mathrm)|[∫∬∭]",new):
                    if len(_REL.findall(normalize_math(new)))==len(_REL.findall(base)):
                        # The clipped edge of a preceding CJK glyph can be
                        # decoded as an extra leading variable or coefficient.
                        # Tighten that edge and require a corroborating read.
                        def head(value):
                            value=_normalize_relation(value)
                            m=re.match(r'^[\s(:\[\{]*([xyzRahk]|[+\-]?\d+)',value)
                            return m[1] if m else None
                        original_head=head(txt)
                        if original_head and original_head!=head(new):
                            for margin in (0.0,.045,.085,.13):
                                tight=_strip_math_layout(recognize_formula(im.crop((
                                    max(0,int(left+row.h*margin)),box[1],box[2],box[3]))))
                                if head(tight)==original_head and len(_REL.findall(normalize_math(tight)))==len(_REL.findall(base)):
                                    new=tight
                                    break
                        out.append(new);tokens.clear();return
            except (GeometryError,ValueError,RuntimeError):pass
        out.append(txt);tokens.clear()
    for g in row.glyphs:
        t=g[0]
        if re.search(_CHN,t) or t in ('Ω','Ω'):
            emit();out.append(t)
        else:tokens.append(g)
    emit()
    return ' '.join(out)

def _recover_rotation_profile(im, rows, recognize_formula):
    """Re-read a split meridian formula when whole-row text could not parse."""
    text = _row_raw(rows)
    axis_match = re.search(r"\u7ed5\s*([xyz])\s*\u8f74", text)
    if not axis_match or not re.search(r"\u66f2\s*\u7ebf", text):
        return None
    axis = axis_match[1]
    transverse = set("xyz") - {axis}
    markers = [r for r in rows if (m := re.fullmatch(
        r"\s*[\{\}\[\|]?\s*([xyz])\s*=\s*0\s*[,;]?\s*", r.text)) and m[1] in transverse]
    if len(markers) != 1:
        return None
    marker = markers[0]
    meridian = next(iter(transverse - set(re.findall(r"[xyz]", marker.text))))
    preceding = re.compile(r"\u66f2\s*\u7ebf\s*$")
    proposals = []
    for i, row in enumerate(rows):
        m = re.fullmatch(r"\s*(?:[{}\[\]|]\s*)?([xyz]?)\s*(?:\^?\s*2|\u00b2)"
                         r"\s*=\s*([+\-]?\s*\d*\s*\*?\s*[xyz])\s*[,;\uff0c]?\s*", row.text)
        if not m or (m[1] and m[1] != meridian):
            continue
        l,t,r,b = row.box
        if not (0 < marker.cy-row.cy < row.h*1.15 and
                l-row.h*.4 < marker.box[0] < r and
                any(preceding.search(q.text) and abs(q.cy-row.cy)<q.h*.8
                    and q.box[0]<l<=q.box[2]+q.h*.7 for q in rows)):
            continue
        cols = [_row_box(g[2])[0] for g in row.glyphs if g[0] == meridian]
        # If the OCR dropped the base, look to the left of the detected exponent.
        base = min(cols) if cols else l
        prefix = (0,-.16,.10) if cols else (-.46,-.28,-.64,0)
        hits = set()
        try:
            rhs_expected = _geo_expr(m[2])
        except (GeometryError, ValueError, TypeError, SyntaxError):
            continue
        for margin in prefix:
            for trim, lower in ((.07,.83),(-.10,.91),(.23,.75)):
                crop = (max(0,int(base+margin*row.h)), max(0,int(t-.06*row.h)),
                        min(im.width,int(r-trim*row.h)), min(im.height,int(t+lower*row.h)))
                if crop[2]-crop[0] < 20 or crop[3]-crop[1] < 15:
                    continue
                try:
                    raw = _normalize_relation(recognize_formula(im.crop(crop))).strip(" ,;")
                    if len(_REL.findall(raw)) != 1 or "=" not in raw:
                        continue
                    a,c = raw.split("=", 1)
                    if (_geo_expr(a) != XYZ["xyz".index(meridian)]**2 or
                            _geo_expr(c) != rhs_expected):
                        continue
                except (GeometryError, ValueError, RuntimeError, TypeError, SyntaxError):
                    continue
                hits.add(crop)
                if len(hits) >= (1 if m[1] else 2):
                    break
            if len(hits) >= (1 if m[1] else 2):
                break
        if len(hits) >= (1 if m[1] else 2):
            replacement = ReadRow(row.box, f"{meridian}^2 = {m[2]},")
            candidate = _decode_region(_row_raw([*rows[:i], replacement, *rows[i+1:]]))
            if candidate is not None:
                proposals.append(candidate)
    return proposals[0] if len(proposals) == 1 else None


def _restore_set_tail(rows,stem):
    """Restore a detector-split literal set on the same printed line only."""
    if not stem or not re.search(r"[ΩΩD]\s*=\s*\{[^{}]*[|∣][^{}]*$",_row_raw(stem)):
        return stem
    groups=_ordered(rows)
    old={id(r) for r in stem}
    for group in groups:
        for i,row in enumerate(group):
            if id(row) not in old or not re.search(r"[ΩΩD]\s*=\s*\{",row.text):
                continue
            visible=_row_raw(stem)
            if "}" in visible[visible.rfind("{"):]:
                return stem
            more=[]
            prev=row
            for following in group[i+1:]:
                if id(following) in old:
                    prev=following
                    continue
                # Same baseline and adjacent math only, not a second column.
                if (following.box[0]-prev.box[2]>.85*max(row.h,following.h)
                        or abs(following.cy-row.cy)>.42*max(row.h,following.h)):
                    return stem
                read=following.text
                chunk=read.split("}",1)[0]
                if not re.fullmatch(r"[ xyzA-Za-z0-9<>=≤≥+−*/.()〔〕\[\]^²³π√;；,，、。\-–]*",chunk):
                    return stem
                more.append(following)
                if "}" in read:
                    trial=sorted([*stem,*more],key=lambda r:(r.cy,r.box[0]))
                    return trial
                prev=following
    return stem


def _recover_numbered_circle_power(im,rows,formula):
    if formula is None:return rows
    restored=[]
    ordered=[r for group in _ordered(rows) for r in group]
    for index,row in enumerate(ordered):
        raw=''.join(row.text.split())
        start=re.search(r'(?:上半|下半)圆(?:弧|周)',raw)
        prev=ordered[index-1] if index else None
        continuation=bool(prev and not start and re.search(r'(?:上半|下半)圆(?:弧|周)\s*$',prev.text)
            and 0<row.cy-prev.cy<2.25*max(prev.h,row.h) and re.match(r'[xy]2*[+\-−=²]',raw))
        if (not start and not continuation) or not row.glyphs:
            restored.append(row);continue
        offset=start.end() if start else 0
        end=re.search(r'从|由|到|；|;|。',raw[offset:])
        if not end:
            restored.append(row);continue
        span=raw[offset:offset+end.start()]
        compact=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if (not re.search(r'[xy](?:²|\^2)',span) or ''.join(g for g,_ in compact)!=raw
                or any(len(g)!=1 for g,_ in compact)):
            restored.append(row);continue
        changes=[]
        for m in re.finditer(r'(?<![A-Za-z0-9])([xy])2(?=[+=\-−])',span):
            i=offset+m.start();j=i+2
            l,t,r,b=_row_box(np.concatenate([np.asarray(p) for _,p in compact[i:j]]))
            expected=XYZ['xyz'.index(m[1])]**2
            ok=0
            for lm,rm,vm in ((.13,-.08,.10),(.08,-.10,.16),(.21,-.02,.14),(.10,.03,.08)):
                crop=(max(0,int(l-lm*row.h)),max(0,int(t+vm*row.h)),
                      min(im.width,int(r+rm*row.h)),min(im.height,int(b+.05*row.h)))
                if crop[2]-crop[0]<16 or crop[3]-crop[1]<16:
                    continue
                try:
                    proof=_normalize_relation(formula(im.crop(crop)))
                    if re.search(r'\*\*\s*(?:2|\(\s*2\s*\))\s*$',proof) and _geo_expr(proof)==expected:
                        ok+=1
                except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError):
                    continue
            if ok>=2:
                changes.append(j-1)
        for idx in reversed(changes):
            raw=raw[:idx]+'^'+raw[idx:]
        restored.append(ReadRow(row.box,raw) if changes else row)
    return restored


def _canonicalize_fully_contained_exponent_fractions(latex):
    """Normalize only a literal fraction occupying the whole exponent."""
    return re.sub(r"\^\s*\{\s*\\(?:d|t)?frac\s*\{\s*([0-9])\s*\}\s*\{\s*([1-9])\s*\}\s*\}",
                  lambda m: "^{" + m[1] + "/" + m[2] + "}",latex)


def _isolated_positive_integer(text):
    """Remove redundant font grouping only; never evaluate a different read."""
    m=re.fullmatch(r"(?P<opens>(?:\s*\(\s*)*)\s*(?P<value>[1-9][0-9]{0,3})\s*(?P<ends>(?:\s*\)\s*)*)",text)
    if not m or m["opens"].count("(")!=m["ends"].count(")"):
        return ""
    return m["value"]


def _coherent_digit_ink(gray, boxes, im, *, prefer_nearest=False):
    """Evidence for actual adjacent digit shapes; OCR slot boxes alone aren't enough."""
    for a,c in zip(boxes,boxes[1:]):
        ca,cc=(a[0]+a[2])/2,(c[0]+c[2])/2
        pitch=cc-ca
        if pitch<10:return False
        l=max(0,round(ca-.65*pitch));r=min(im.width,round(cc+.65*pitch))
        t=max(0,round(max(a[1],c[1])));b=min(im.height,round(min(a[3],c[3])))
        if r-l<20 or b-t<14:return False
        patch=gray[t:b,l:r]
        dark,light=np.percentile(patch,[4,88])
        if light-dark<90:return False
        ink=np.flatnonzero((patch<dark+.47*(light-dark)).sum(axis=0)>=2)+l
        if len(ink)<6:return False
        groups=np.split(ink,np.flatnonzero(np.diff(ink)>1)+1)
        significant=[g for g in groups if len(g)>=max(4,.28*pitch)]
        left=[j for j in significant if abs((j[0]+j[-1])/2-ca)<.54*pitch]
        right=[j for j in significant if abs((j[0]+j[-1])/2-cc)<.54*pitch]
        if prefer_nearest:
            # In prose a neighboring CJK glyph may enter the crop. If the
            # correct component is distinctly the nearest, use that one.
            def nearest(groups,center):
                ranked=sorted((abs((g[0]+g[-1])/2-center),i) for i,g in enumerate(groups))
                if not ranked or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<.14*pitch):
                    return []
                return [groups[ranked[0][1]]]
            left,right=nearest(left,ca),nearest(right,cc)
        if len(left)!=1 or len(right)!=1 or left[0][-1]>=right[0][0]:
            return False
        if right[0][0]-left[0][-1]-1>.50*pitch:return False
    return True


def _contiguous_scoped_denominators(im,row,glyphs,hit):
    """Approve only contiguous, separated ink glyphs within a printed numeral."""
    delta=hit.start(1)
    gray=None
    for token in re.finditer(r"/([1-9]\d{1,2})",hit[1]):
        literal=token[1]
        if not re.search(r"/\s*"+literal+r"(?![0-9])",row.text):
            return False
        start=delta+token.start(1)
        boxes=[_row_box(np.asarray(box)) for _,box in glyphs[start:start+len(literal)]]
        if gray is None:gray=np.asarray(im.convert('L'),dtype=np.uint8)
        if not _coherent_digit_ink(gray,boxes,im): return False
    return True


def _validated_numeric_chain_spacing(im, rows):
    gray=None
    for row in rows:
        compact=''.join(row.text.split())
        tokens=list(re.finditer(r"[0-9]{2,}",compact))
        if not tokens:continue
        g=[(''.join(j[0].split()),j[2]) for j in row.glyphs if j[0].strip()]
        if ''.join(t for t,_ in g)!=compact or any(len(t)!=1 for t,_ in g):return False
        if gray is None:gray=np.asarray(im.convert('L'),dtype=np.uint8)
        for m in tokens:
            boxes=[_row_box(np.asarray(a)) for _,a in g[m.start():m.end()]]
            if not _coherent_digit_ink(gray,boxes,im):return False
    return True



def numeral_spacing_for_parsed_statement(im, ocr_out, stem):
    """Verify numeric layout when the converter selected an explicit statement."""
    from .text_conversion import _explicit_axis_chain_task,_explicit_verbal_dimension_task
    if not (_explicit_axis_chain_task(stem) or _explicit_verbal_dimension_task(stem)):return True
    intended=re.findall(r"[0-9]+",stem)
    if not any(len(v)>1 for v in intended):return True
    rows=[ReadRow(_row_box(np.asarray(poly)),txt,tuple(g))
          for poly,txt,g in zip(ocr_out.boxes,ocr_out.txts,ocr_out.word_results or ()) if g]
    nums=[]
    for group in _ordered(rows):
        if _SOURCE.match(' '.join(r.text for r in group)):break
        for row in group:
            line=''.join(row.text.split())
            gs=[(''.join(u[0].split()),u[2]) for u in row.glyphs if u[0].strip()]
            positional=''.join(t for t,_ in gs)==line and all(len(t)==1 for t,_ in gs)
            for m in re.finditer(r"[0-9]+",line):
                boxes=[_row_box(np.asarray(g)) for _,g in gs[m.start():m.end()]] if positional else []
                nums.append((m[0],boxes))
    matches=[nums[i:i+len(intended)] for i in range(len(nums)-len(intended)+1)
             if [q for q,_ in nums[i:i+len(intended)]]==intended]
    if len(matches)!=1:return False
    gray=np.asarray(im.convert('L'),dtype=np.uint8)
    return all(len(q)==1 or (len(coords)==len(q) and _coherent_digit_ink(gray,coords,im,prefer_nearest=True))
               for q,coords in matches[0])


def _recover_general_even_cylinder_scope(im,rows,formula):
    """An optical rule for explicit whole fractions, not near-baseline division."""
    if len(rows)==1:
        row=rows[0]
    elif len(rows)==2:
        groups=_ordered(rows)
        if len(groups)!=1:return rows
        first,last=groups[0]
        if not re.fullmatch(r"\s*(?:求|计算)(?:圆)?柱面\s*",first.text):return rows
        if not 0<=last.box[0]-first.box[2]<=.95*max(first.h,last.h):return rows
        row=ReadRow((first.box[0],min(first.box[1],last.box[1]),last.box[2],max(first.box[3],last.box[3])),
                    first.text+" "+last.text,first.glyphs+last.glyphs)
    else:return rows
    if not row.glyphs:return rows
    raw=''.join(row.text.split())
    cue=raw.translate(str.maketrans('²⁴⁶⁸¹³⁵⁷⁹','246813579'))
    term=r"([xyz])(?:\^)?([2468])/([13579])"
    m=re.match(r"(?:求|计算)(?:圆)?柱面("+term+r"\+"+term+r"=([1-9]\d{0,2}))(?=在平面|在曲面|介于)",cue)
    if not m or (m[3]=='2' and m[6]=='2') or m[2]==m[5]:return rows
    g=[(''.join(c[0].split()),c[2]) for c in row.glyphs]
    if ''.join(c for c,_ in g)!=raw or any(len(c)!=1 for c,_ in g):return rows
    l,t,r,b=_row_box(np.concatenate([np.asarray(a) for _,a in g[m.start(1):m.end(1)]]))
    votes=0
    term=r"\s*(?:\(\s*{a}\s*\)|{a})\s*\*\*\s*\(\s*{n}\s*/\s*{d}\s*\)"
    expected=term.format(a=m[2],n=m[3],d=m[4])+r"\s*\+"+term.format(a=m[5],n=m[6],d=m[7])+r"\s*"
    for left,right,up,down in ((.05,.02,.15,.09),(.13,.05,.23,.15),(.00,-.02,.09,.03),
                               (.09,.00,.17,.13),(.12,-.05,.22,.06),(.10,-.10,.19,.09),(.19,-.07,.20,.03)):
        crop=(max(0,round(l-left*row.h)),max(0,round(t-up*row.h)),
              min(im.width,round(r+right*row.h)),min(im.height,round(b+down*row.h)))
        if crop[2]-crop[0]<row.h*2.5 or crop[3]-crop[1]<12:continue
        try:
            latex=_canonicalize_fully_contained_exponent_fractions(formula(im.crop(crop)))
            if len(re.findall(r"\^\s*\{\s*[2468]\s*/\s*[13579]\s*\}",latex))!=2:continue
            latex=re.sub(r"\\(?:scriptstyle|displaystyle|textstyle)\b","",latex).replace("~"," ")
            latex=re.sub(r"\{\s*=\s*\}","=",latex)
            latex=re.sub(r"(?:\s*\\[,;!]?|\s*[,.；;。])+\s*$","",latex)
            value=_normalize_relation(latex)
            if _operator_sequence(value)!=['=']:continue
            phase,level=value.split('=')
            if (re.fullmatch(expected,phase) or re.fullmatch(r"\s*\("+expected+r"\)\s*",phase)) and _isolated_positive_integer(level)==m[8]:
                votes+=1
        except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError):continue
    if votes<2:return rows
    replacement=f"{m[2]}^({m[3]}/{m[4]})+{m[5]}^({m[6]}/{m[7]})={m[8]}"
    return [ReadRow(row.box,raw[:m.start(1)]+replacement+raw[m.end(1):])]


def _recover_fractional_power(im,rows,formula):
    """Repair exponents only in scoped equations with agreeing cropped reads."""
    repaired=[]
    for row in rows:
        raw=''.join(row.text.split())
        hit=re.search(r'(?:[LΓ][:：]沿曲线|[LΓ](?:为|是)(?:曲线|星形线))(.{11,110}?)(?=逆时针|顺时针)',raw)
        astroid=False
        cylinder=False
        if not hit:
            # A Unicode superscript denominator in raw OCR is only a cue
            # to re-read exactly those pixels. Same lengths preserve indices.
            cue=re.sub(r"/([³⁵⁷])",lambda m:"/"+m[1].translate(str.maketrans("³⁵⁷","357")),raw)
            hit=re.search(r"(?:圆)?柱面(([xyz])(?:²|\^2|2)/[1-9]\d{0,2}\+([xyz])(?:²|\^2|2)/[1-9]\d{0,2}=[1-9]\d{0,3})(?=在平面|在曲面|介于)",cue)
            cylinder=bool(hit and hit[2]!=hit[3])
            if not cylinder:hit=None
        if not hit:
            hit=re.search(r"[LΓC](?:为|是)(?:正向|负向)(?:内摆线|星形线)(.{11,110}?)(?=[（(]\s*[a-zA-Z]\s*>\s*0\s*[)）])",raw)
            astroid=bool(hit)
        if not hit and re.search(r"(?<![A-Za-z])ds",raw) and not re.search(r"部分|象限|卦限|另一|截去|围成的图形",raw):
            hit=re.search(r"[LΓ](?:为|是)(?:内摆线|星形线)(.{11,110}?)(?=[。.;；]?$)",raw)
            astroid=bool(hit)
        if not hit or not row.glyphs or (not cylinder and not all(c in hit[1] for c in 'xy=')) or hit[1].count('/')<2:
            repaired.append(row);continue
        if re.search(r'[,，、;；]|另|一段|部分|上方|下方',hit[1]):
            repaired.append(row);continue
        gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(t for t,_ in gs)!=raw or any(len(t)!=1 for t,_ in gs):
            repaired.append(row);continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(q) for _,q in gs[hit.start(1):hit.end(1)]]))
        candidates={}
        margins=((.05,.02,.15,.09),(.13,.05,.23,.15),(.00,-.02,.09,.03),(.09,.00,.17,.13))
        if astroid or cylinder:
            # Chinese sentence punctuation is often blended with the last
            # superscript; independent tight boundaries avoid its glyph.
            margins+=((.12,-.05,.22,.06),(.10,-.10,.19,.09),(.19,-.07,.20,.03))
        for left,right,up,down in margins:
            crop=(max(0,round(l-left*row.h)),max(0,round(t-up*row.h)),
                  min(im.width,round(r+right*row.h)),min(im.height,round(b+down*row.h)))
            if crop[2]-crop[0]<row.h*2.5 or crop[3]-crop[1]<12:continue
            try:
                latex=_canonicalize_fully_contained_exponent_fractions(formula(im.crop(crop)))
                raised=len(re.findall(r"\^\s*\{\s*[0-9]+\s*/\s*[0-9]+\s*\}",latex))>=2
                if not raised and not cylinder:
                    continue
                raw2=re.sub(r"\\(?:scriptstyle|displaystyle|textstyle)\b","",latex)
                raw2=re.sub(r"\{\s*(=)\s*\}",r"\1",raw2)
                raw2=re.sub(r"(?:\s*\\[,;!]?|\s*[,.；;。])+\s*$","",raw2)
                clean=_normalize_relation(raw2)
                if _operator_sequence(clean)!=['=']:
                    continue
                left_eq,right_eq=clean.split('=')
                if not raised:
                    # Do not turn an unverified flat OCR read into a cylinder.
                    # A LaTeX division must be OUTSIDE each fixed square.
                    # Compare token, axis, denominators and RHS to the plain
                    # scoped reading; vote against conflicting raised reads.
                    def term(axis):
                        a=r"(?:\(\s*"+axis+r"\s*\)|"+axis+r")"
                        sq=a+r"\s*\*\*\s*(?:2|\(\s*2\s*\))"
                        return r"(?:"+sq+r"|\(\s*"+sq+r"\s*\))\s*/\s*([1-9](?:\s*[0-9]){0,2})"
                    literal=re.fullmatch(r"\s*"+term(hit[2])+r"\s*\+\s*"+term(hit[3])+r"\s*",left_eq)
                    flat=re.findall(r"/([1-9]\d{0,2})",hit[1]);level=hit[1].split('=')[1]
                    exact_digits=[''.join(x.split()) for x in literal.groups()] if literal else []
                    if (exact_digits==flat and _isolated_positive_integer(right_eq)==level
                        and _contiguous_scoped_denominators(im,row,gs,hit)):
                        d0,d1=exact_digits
                        key=('baseline',d0,d1,level)
                        q=f"({hit[2]}^2)/{d0}+({hit[3]}^2)/{d1}={level}"
                        candidates.setdefault(key,[0,q])[0]+=1
                    continue
                if not re.search(r"\*\*\s*\(\s*\d+\s*/\s*\d+\s*\)",clean):
                    continue
                if cylinder:
                    # An ordinary printed x²/3 has the 3 on the baseline;
                    # require the two full fractions to be inside OCR exponent
                    # groups and preserve both variable identities and level.
                    expected=r"\s*\(?\s*"+hit[2]+r"\s*\)?\s*\*\*\s*\(\s*2\s*/\s*([357])\s*\)\s*\+\s*\(?\s*"+hit[3]+r"\s*\)?\s*\*\*\s*\(\s*2\s*/\s*([357])\s*\)\s*"
                    proof=re.fullmatch(expected,left_eq)
                    level=hit[1].split('=')[1]
                    flat=re.findall(r"/([1-9]\d{0,2})",hit[1])
                    if not proof or list(proof.groups())!=flat or _isolated_positive_integer(right_eq)!=level:
                        continue
                    d0,d1=proof.groups()
                    rep=f"{hit[2]}^(2/{d0})+{hit[3]}^(2/{d1})={level}"
                    key=(d0,d1,level)
                    if key not in candidates:candidates[key]=[0,rep]
                    candidates[key][0]+=1
                    continue
                real_left=re.sub(r'(?<![A-Za-z])([xy])\s*\*\*\s*(?=\(\s*2\s*/\s*[357]\s*\))',r'Abs(\1)**',left_eq)
                if astroid:
                    # Vote only for an equation with a complete isolated even
                    # power of the named size, not a possible trailing glyph.
                    if not re.fullmatch(r"\s*(?:\(\s*[A-Za-z]\s*\)|[A-Za-z])\s*\*\*\s*\(\s*2\s*/\s*[357]\s*\)\s*",right_eq):
                        continue
                    right_eq=re.sub(r"\(\s*([A-Za-z])\s*\)(?=\s*\*\*)",r"\1",right_eq)
                    rr=re.sub(r'(?<![A-Za-z])([a-zA-Z])\s*\*\*\s*(?=\(\s*2\s*/\s*[357]\s*\))',r'Abs(\1)**',right_eq)
                else:rr=right_eq
                proof=(_geo_expr(real_left),_geo_expr(rr))
                if proof[0].free_symbols!={x,y} or (proof[1].free_symbols and
                     (not astroid or len(proof[1].free_symbols)!=1 or proof[1].free_symbols&{x,y,z})):continue
                if proof not in candidates:candidates[proof]=[0,clean]
                candidates[proof][0]+=1
            except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):continue
        if len(candidates)==1:
            key,(votes,rep)=next(iter(candidates.items()))
            baseline=isinstance(key,tuple) and key[0]=='baseline'
            if votes>=2 and (not baseline or (len(rows)==1 and re.match(r"^(?:求|计算)柱面",raw))):
                repaired.append(ReadRow(row.box,raw[:hit.start(1)]+rep+raw[hit.end(1):],
                                        verified_baseline_division=baseline));continue
        repaired.append(row)
    return repaired


def _recover_paired_parabolas(im,rows,read_formula):
    """Restore only powers that two local formula readings actually corroborate."""
    out=[]
    for row in rows:
        raw=''.join(row.text.split());gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if not row.glyphs or len(gs)!=len(raw) or ''.join(k for k,_ in gs)!=raw:
            out.append(row);continue
        match=re.search(r"曲面(z=\d*y[²2])[,，、](z=\d*y[²2])\s*[（(]y>0[）)]",raw)
        if not match or not re.search(r"[ΩΩ]|Z",raw[:match.start()]):out.append(row);continue
        edits=[]
        for group in (1,2):
            if raw[match.end(group)-1]!='2':continue
            correct=match[group][:-1]+'^2'
            expect=tuple(map(_geo_expr,_REL.split(_normalize_relation(correct))))
            l,t,r,b=_row_box(np.concatenate([np.asarray(q) for _,q in gs[match.start(group):match.end(group)]]))
            votes=0
            for dl,dr,dt,db in ((.06,.08,.11,.08),(.13,.025,.14,.09),(.02,.045,.13,.04),(.22,.07,.10,.05),(.10,.17,.18,.10),(.16,.22,.14,.10)):
                box=(max(0,round(l-dl*row.h)),max(0,round(t-dt*row.h)),
                     min(im.width,round(r+dr*row.h)),min(im.height,round(b+db*row.h)))
                if box[2]-box[0]<18 or box[3]-box[1]<15:continue
                try:
                    tex=read_formula(im.crop(box))
                    # Strip only math artwork wrappers in this individual
                    # equation; any extra term still fails the exact grammar.
                    tex=re.sub(r"\\(?:b|bf|mathrm|mathbf|underline|scriptstyle|textstyle|displaystyle)(?![A-Za-z])","",tex)
                    compact=re.sub(r"[\s{}~]","",tex).rstrip(",.，")
                    if not re.fullmatch(r"z=(\d*)y\^2",compact):continue
                    clean=_normalize_relation(compact)
                    if _operator_sequence(clean)==['='] and tuple(map(_geo_expr,_REL.split(clean)))==expect:
                        votes+=1
                except (GeometryError,ValueError,RuntimeError,TypeError,SyntaxError,ArithmeticError):pass
            if votes>=2:edits.append((match.start(group),match.end(group),correct))
        for a,b,c in reversed(edits):raw=raw[:a]+c+raw[b:]
        out.append(ReadRow(row.box,raw) if edits else row)
    return out


def _recover_numeric_hollow_quadric_squares(im,rows,read_formula):
    """Read flattened powers in a numeric hollow body's explicitly named bounds only."""
    gathered=clean_question_text(_row_raw(rows))
    if not re.search(r"空心立体|空心区域|空心实体",gathered):return rows
    result=[]
    for row in rows:
        raw=''.join(row.text.split())
        gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if not row.glyphs or len(gs)!=len(raw) or ''.join(k for k,_ in gs)!=raw:
            result.append(row);continue
        m=re.search(r"[ΩΩ](?:是|为)?由([xyz][²2]\+[xyz][²2]\+\([xyz][+−-]\d+(?:\.\d+)?\)[²2])"
                    r"([≥≤])([0-9]+(?:\.[0-9]+)?)(?=[,，、;；。]|$)",raw)
        if not m or set(re.findall(r'[xyz]',m[1]))!={'x','y','z'} or not re.search(r"(?:[xyz]|\))2(?=\+|$)",m[1]):
            result.append(row);continue
        expected=m[1].replace('−','-')
        expected=re.sub(r'([xyz]|\))2(?=[+]|$)',r'\1^2',expected).replace('²','^2')
        op='>=' if m[2]=='≥' else '<='
        proposed=expected+op+m[3]
        a,b=map(_geo_expr,_REL.split(_normalize_relation(proposed)))
        if a.free_symbols!={x,y,z} or b.is_positive is not True:
            result.append(row);continue
        l,t,r,bottom=_row_box(np.concatenate([np.asarray(q) for _,q in gs[m.start(1):m.end(3)]]))
        votes=0
        for dl,dr,dt,db in ((.55,.0,.08,.03),(.52,-.01,.06,.06),(.62,.02,.12,.055),(.53,.04,.13,.07),(.49,-.035,.1,.03)):
            crop=(max(0,round(l-dl*row.h)),max(0,round(t-dt*row.h)),
                  min(im.width,round(r+dr*row.h)),min(im.height,round(bottom+db*row.h)))
            if crop[2]-crop[0]<30 or crop[3]-crop[1]<16:continue
            try:
                candidate=read_formula(im.crop(crop))
                norm=_normalize_relation(candidate)
                if _operator_sequence(norm)!=[op]:continue
                got=tuple(map(_geo_expr,_REL.split(norm)))
                if len(got)==2 and sp.simplify(got[0]-a)==0 and sp.simplify(got[1]-b)==0:
                    votes+=1
            except (GeometryError,ValueError,RuntimeError,TypeError,SyntaxError,ArithmeticError):pass
        if votes>=2:
            result.append(ReadRow(row.box,raw[:m.start(1)]+proposed+raw[m.end(3):]))
        else:result.append(row)
    return result


def _recover_dropped_power_bases(im,rows,formula):
    """Restore a missing coordinate only under two exact cropped readings."""
    out=[]
    for row in rows:
        raw=''.join(row.text.split())
        claim=re.search(r'(?:抛物线|抛物面|椭圆|圆柱面|柱面|球面)([²³](?:[+=\-−][a-zA-Z0-9.²³]+){1,4})(?=[(（,，、上在被和与及]|$)',raw)
        if not claim or not row.glyphs:
            out.append(row);continue
        glyphs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(t for t,_ in glyphs)!=raw or any(len(k)!=1 for k,_ in glyphs):
            out.append(row);continue
        expected={}
        for a in 'xyz':
            f=_normalize_relation(a+claim[1])
            parts=f.split('=')
            if len(parts)==2:
                try:expected[tuple(_geo_expr(q) for q in parts)]=a+claim[1]
                except (ValueError,TypeError,ArithmeticError):pass
        if len(expected)!=3:
            out.append(row);continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(x) for _,x in glyphs[claim.start(1):claim.end(1)]]))
        votes={}
        for ml,mr,mt,mb in ((.30,.04,.10,.04),(.26,.07,.15,.02),(.36,.09,.20,.11),(.22,.04,.09,.08)):
            crop=(max(0,round(l-ml*row.h)),max(0,round(t-mt*row.h)),
                  min(im.width,round(r+mr*row.h)),min(im.height,round(b+mb*row.h)))
            if crop[2]-crop[0]<17 or crop[3]-crop[1]<12:continue
            try:
                heard=re.sub(r"\\(?:scriptstyle|displaystyle)\b","",formula(im.crop(crop)))
                heard=re.sub(r"(?:\s*\\[,;!]?|\s*[,.；;。])+\s*$","",heard)
                standard=_normalize_relation(heard)
                if not re.match(r"\s*\(?\s*[xyz]\s*\*\*",standard):continue
                eq=tuple(_geo_expr(q) for q in standard.split('='))
                if eq in expected:votes[eq]=votes.get(eq,0)+1
            except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
        if len(votes)==1:
            e,n=next(iter(votes.items()))
            if n>=2:
                out.append(ReadRow(row.box,raw[:claim.start(1)]+expected[e]+raw[claim.end(1):]));continue
        out.append(row)
    return out

def _recover_symbolic_box_letters(im,rows,formula):
    """Distinguish a printed ell from a digit only within a named box."""
    out=[]
    claim=r'([A-Za-z1])([≤≥])([xyz])([≤≥])([A-Za-z1])'
    for row in rows:
        raw=''.join(row.text.split())
        decl=re.search(r'[ΩΩD]=\{\(x,y,z\)[|∣]([^{}]{10,120})\}',raw)
        if not decl or not row.glyphs:
            out.append(row);continue
        cols=list(re.finditer(claim,decl[1]))
        names={t for q in cols for t in (q[1],q[5]) if t!='1'}
        if len(cols)!=3 or len(names)<5 or {q[3] for q in cols}!=set('xyz'):
            out.append(row);continue
        flat=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(t for t,_ in flat)!=raw or any(len(q)!=1 for q,_ in flat):
            out.append(row);continue
        changes=[]
        for part in cols:
            if '1' not in (part[1],part[5]):continue
            low=decl.start(1)+part.start();end=decl.start(1)+part.end()
            l,t,r,b=_row_box(np.concatenate([np.asarray(g) for _,g in flat[low:end]]))
            start='l' if part[1]=='1' else part[1]; stop='l' if part[5]=='1' else part[5]
            target=(start,part[2].translate(_CN_DASH),part[3],part[4].translate(_CN_DASH),stop)
            other=(part[1],target[1],part[3],target[3],part[5])
            votes={target:0,other:0}
            for ml,mr,mt,mb in ((.07,.07,.12,.13),(.12,.09,.16,.09),(.04,.06,.08,.08),(.09,.11,.19,.10)):
                crop=(max(0,round(l-ml*row.h)),max(0,round(t-mt*row.h)),
                      min(im.width,round(r+mr*row.h)),min(im.height,round(b+mb*row.h)))
                if crop[2]-crop[0]<22 or crop[3]-crop[1]<12:continue
                try:
                    got=formula(im.crop(crop)).replace(r"\ell","l")
                    got=_normalize_relation(got).replace(" ","").strip("()")
                    match=re.fullmatch(r"([A-Za-z1])(<=|>=)([xyz])(<=|>=)([A-Za-z1])",got)
                    if match and match.groups() in votes:votes[match.groups()]+=1
                except (GeometryError,ValueError,RuntimeError,TypeError):pass
            if votes[target]>=2 and not votes[other]:
                changes.append((low,end,start+part[2]+part[3]+part[4]+stop))
            elif votes[other]>=2 and not votes[target]:
                # Decimal notation records a confirmed numeric role; the
                # conservative fallback still refuses an ambiguous OCR “1”.
                d0='1.0' if part[1]=='1' else part[1]
                d1='1.0' if part[5]=='1' else part[5]
                changes.append((low,end,d0+part[2]+part[3]+part[4]+d1))
        for i,j,value in reversed(changes):raw=raw[:i]+value+raw[j:]
        out.append(ReadRow(row.box,raw) if changes else row)
    return out

def _recover_ordered_simplex_identity(im,rows):
    """Recover three conventional nested bounds in either printed layout."""
    ink=np.asarray(im.convert("L"))<145
    detected=[]
    for row in rows:
        raw="".join(row.text.split())
        if not row.glyphs or raw.count("∫")!=4 or not re.search(r"证明|试证|验证",raw) or _SOURCE.search(row.text) or _ANS.search(row.text):continue
        gs=[("".join(g[0].split()),g[2]) for g in row.glyphs]
        if "".join(t for t,_ in gs)!=raw or any(len(t)!=1 for t,_ in gs):continue
        # Scope to the left-hand side only. The one-dimensional expression
        # on the right is not a second region or a missing bound.
        begin=raw.find("∫")
        stem=raw[begin:].split("=",1)[0]
        over=r"∫[₀0]([A-Za-z])"
        match=re.fullmatch(over+r"[\[(]"+over+r"[\[(]"+over+
                           r"[A-Za-z]\(([A-Za-z])\)d([A-Za-z])[\])]d([A-Za-z])[\])]d([A-Za-z])",stem)
        if match:
            cap,outer,middle,integrand,innerv,midv,outerv=match.groups()
            if integrand!=innerv or midv!=middle or outerv!=outer:continue
        else:
            match=re.fullmatch(over+r"d([A-Za-z])"+over+r"d([A-Za-z])"+over+
                               r"[A-Za-z]\(([A-Za-z])\)d([A-Za-z])",stem)
            if not match:continue
            cap,outer,a,middle,b,integrand,innerv=match.groups()
            if a!=outer or b!=middle or integrand!=innerv:continue
        if len({cap,outer,middle,innerv})!=4 or any(c not in 'xyzuvtars' for c in (cap,outer,middle,innerv)):
            continue
        def center(j):
            l,t,r,b=_row_box(np.asarray(gs[begin+j][1]))
            l=max(0,l);t=max(0,t);r=min(im.width,r);b=min(im.height,b)
            yy,_=np.where(ink[t:b,l:r])
            return float(np.median(yy)+t) if len(yy)>=5 else math.nan
        gaps=[(stem[j+1],center(j+1)-center(j+2)) for j,v in enumerate(stem) if v=='∫']
        if (len(gaps)!=3 or not all(math.isfinite(g) and g>max(1.5, (.038 if glyph=='₀' else .075)*row.h)
                for glyph,g in gaps) or float(np.median([g for _,g in gaps]))<.075*row.h):
            continue
        q=cap.upper()
        f=f"0 <= x/{q} <= y/{q} <= z/{q} <= 1; {q}^2 > 0"
        msg=(f"三重积分的上下标均在原图独立核对。令 x、y、z 分别对应原题的 {innerv}、{middle}、{outer}；"
             f"原题上限 {cap} 在参数栏记为 {q}。正负上限都保留区域，积分换向的符号不改变几何。")
        detected.append(Exercise(f,msg,row.text,stem))
    return detected[0] if len(detected)==1 else None


def _recover_annotated_iterated_integral(im,rows):
    """Read three flattened bounds only if their script roles remain visible."""
    from .problem_parser import parse_problem
    uppermap=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹','0123456789')
    lowmap=str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789')
    dark=np.asarray(im.convert('L'))<145
    verified=[]
    for row in rows:
        if (not row.glyphs or row.text.count('∫')!=3 or _SOURCE.search(row.text) or _ANS.search(row.text)):
            continue
        compact=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        raw=''.join(row.text.split()); index=raw.find('∫')
        if ''.join(t for t,_ in compact)!=raw or any(len(t)!=1 for t,_ in compact) or not 0<=index<160:
            continue
        if (not re.search(r'计算|(?:下列|三重|给定|表示).{0,6}积分|化为|I=',raw[:index]) or
                re.search(r'柱坐标|球坐标|齐次|两个积分|另外|题\([2-9]\)',raw)):
            continue
        decl=re.fullmatch(r"∫(?P<L0>[₀₁₂₃₄₅₆₇₈₉])(?P<U0>[⁰¹²³⁴⁵⁶⁷⁸⁹])d(?P<X>[xyz])"
             r"∫(?P<L1>[₀₁₂₃₄₅₆₇₈₉])(?P<U1>[⁰¹²³⁴⁵⁶⁷⁸⁹]|[xyz0-9]+(?:[+\-−][xyz0-9]+){0,5})d(?P<Y>[xyz])"
             r"∫(?P<L2>[₀₁₂₃₄₅₆₇₈₉])(?P<U2>[⁰¹²³⁴⁵⁶⁷⁸⁹]|[xyz0-9]+(?:[+\-−][xyz0-9]+){0,5})"
             r"(?P<body>(?:f\([xyz,]{1,5}\)|\([0-9xyze+\-−.]+\)[A-Za-z0-9+\-−²³⁴()^]+))"
             r"d(?P<Z>[xyz])(?P<tail>[。.;；]?)",raw[index:])
        if not decl:
            continue
        axes=[decl[i] for i in 'XYZ']
        if set(axes)!={'x','y','z'}:
            continue
        def ink(i):
            l,t,r,b=_row_box(np.asarray(compact[index+i][1]))
            l=max(0,l);t=max(0,t);r=min(im.width,r);b=min(im.height,b)
            y,_=np.where(dark[t:b,l:r])
            return (float(np.median(y)+t) if y.size>=4 else math.nan)
        measure=[ink(decl.start(k)) for k in 'XYZ']
        if not np.isfinite(measure).all():continue
        center=float(np.median(measure))
        entries=[];valid=True; endpoints=[]
        for n,axis in enumerate(axes):
            low,up=f'L{n}',f'U{n}'
            lo=decl[low].translate(lowmap)
            hi=decl[up].translate(uppermap).replace('−','-')
            py=ink(decl.start(low))
            ys=np.array([ink(j) for j in range(decl.start(up),decl.end(up))])
            # A retained Unicode superscript is a second source of layout
            # evidence for a numeric limit. Ink-only variable limits must
            # still be a clear offset from the baseline of the differentials.
            explicit_upper=bool(re.fullmatch(r'[⁰¹²³⁴⁵⁶⁷⁸⁹]',decl[up]))
            if (not np.isfinite(py) or not np.isfinite(ys).all() or
                    py-float(np.median(ys))<.07*row.h or
                    not explicit_upper and center-float(np.median(ys))<.045*row.h):
                valid=False;break
            try:
                a,b=_geo_expr(lo),_geo_expr(hi)
                if a.free_symbols or b.free_symbols-set(v for v in XYZ if str(v) in axes[:n]):
                    valid=False;break
                if any(q.free_symbols for q in (a,b)):
                    if sp.Poly(b-a,*XYZ).total_degree()>1:
                        valid=False;break
                    variables=[next(v for v in XYZ if str(v)==q) for q in axes[:n]]
                    vertices=[{}]
                    for coord,(c0,c1) in zip(variables,endpoints):
                        vertices=[{**assignment,coord:bound.subs(assignment,simultaneous=True)}
                                  for assignment in vertices for bound in (c0,c1)]
                    gaps=[sp.simplify((b-a).subs(pt,simultaneous=True)) for pt in vertices]
                    if not all(g.is_nonnegative is True for g in gaps) or not any(g.is_positive is True for g in gaps):
                        valid=False;break
                elif (b-a).is_positive is not True:
                    valid=False;break
                endpoints.append((a,b))
                entries.append(f"{lo} <= {axis} <= {hi}")
            except (GeometryError,ValueError,ArithmeticError,TypeError):valid=False;break
        if not valid:continue
        candidate="; ".join(entries)
        try:spec=parse_problem(candidate)
        except GeometryError:continue
        if spec.kind=='solid':
            verified.append(Exercise(candidate,"图上三层积分都有明确上下标和三个不同微分；只按上下限建模，不采用被积函数。",row.text,raw[index:]))
    return verified[0] if len(verified)==1 else None


def _recover_nested_radial_limits(im,rows,formula):
    """Restore non-affine printed limits only with visible roles and a proof."""
    from .problem_parser import parse_problem
    ink_image=np.asarray(im.convert('L'))<145
    found=[]
    whole=clean_question_text(_row_raw(rows))
    shell=bool(re.search(r"积\s*分\s*区域\s*[ΩΩ]\s*的\s*(?:整个)?\s*边界曲面\s*[SΣ]\s*上",whole))
    for row in rows:
        if not row.glyphs or row.text.count('∫')!=3 or _SOURCE.search(row.text) or _ANS.search(row.text):continue
        raw=''.join(row.text.split())
        gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(t for t,_ in gs)!=raw or any(len(t)!=1 for t,_ in gs):continue
        start=raw.find('∫')
        if not re.search(r"积分|计算|^.*I=|设.{1,75}连续.{0,10}且",raw[:start]) or re.search(r"柱坐标|球坐标|任意",raw):continue
        match=re.match(r"∫(?P<b0>[^∫]{2,65})d(?P<a0>[xyz])∫(?P<b1>[^∫]{2,65})d(?P<a1>[xyz])"
                       r"∫(?P<b2>[^∫]{2,65})f\([xyz,]{1,7}\)d(?P<a2>[xyz])(?P<after>.*)$",raw[start:])
        if not match:continue
        letters=[match[f'a{i}'] for i in range(3)]
        if set(letters)!={'x','y','z'}:continue
        after=match['after']
        if after and not re.match(r"化为先对|改换|化成|=∬|=∭|[。.]$",after):continue
        def middle(j):
            l,t,r,b=_row_box(np.asarray(gs[start+j][1]))
            l=max(l,0);t=max(t,0);r=min(r,im.width);b=min(b,im.height)
            ys,_=np.where(ink_image[t:b,l:r])
            return float(np.median(ys)+t) if len(ys)>=4 else math.nan
        def read_token(t,s0,s1):
            if re.fullmatch(r'[₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹]+',t):
                t=t.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹","01234567890123456789"))
            # Preserve a Unicode squared power inside an expression. Flattening
            # that glyph first loses clear evidence and makes a false conflict.
            patch=re.search(r'(?<![A-Za-z])[xyz]2(?!\d)',t)
            try:
                clean=_normalize_relation(t)
                if re.search(r'[;,=<>]|[A-Z]',clean):return None
                if not patch:return _geo_expr(clean)
                corrected=_geo_expr(_normalize_relation(re.sub(r'([xyz])2',r'\1^2',t)))
            except (TypeError,ValueError,ArithmeticError,SyntaxError):return None
            l,top,r,b=_row_box(np.concatenate([np.asarray(g) for _,g in gs[start+s0:start+s1]]))
            vv,_=np.where(ink_image[max(0,top):min(im.height,b),max(0,l):min(im.width,r)])
            if len(vv)<12:return None
            paint0,paint1=np.quantile(vv+max(0,top),(.045,.995))
            votes=0
            script_votes=0
            patched_var=patch[0][0]
            one_flat_square=len(re.findall(r'(?<![a-zA-Z])[xyz]2(?!\d)',t))==1 and t.count(patched_var)==1
            symbol_mid,power_mid=middle(s0+patch.start()),middle(s0+patch.start()+1)
            separable_script=one_flat_square and np.isfinite([symbol_mid,power_mid]).all() and symbol_mid-power_mid>=.085*row.h
            for dl,dt,dr,db in ((.00,.045,.00,.04),(.025,.07,.015,.08),(.00,.10,-.02,.03),(.04,.035,.02,.06)):
                crop=(max(0,round(l-dl*row.h)),max(0,round(paint0-dt*row.h)),
                      min(im.width,round(r+dr*row.h)),min(im.height,round(paint1+db*row.h)))
                if crop[2]-crop[0]<20 or crop[3]-crop[1]<15:continue
                try:
                    s=formula(im.crop(crop))
                    s=re.sub(r"\\(?:scriptstyle|displaystyle|textstyle)\b","",s)
                    if separable_script:
                        clean_s=re.sub(r"\\(?:mathrm|mathbf|mathit|operatorname|left|right)\b|\\[!,; ]","",s)
                        clean_s=re.sub(r"[\s{}]","",clean_s)
                        if re.search(r"(?<![A-Za-z0-9])"+patched_var+r"\^2(?![0-9])",clean_s):
                            script_votes+=1
                    try_expr=_geo_expr(_normalize_relation(s))
                    if sp.simplify(try_expr-corrected)==0 and re.search(r"\^\s*\{?\s*2",s):votes+=1
                except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
            return corrected if votes>=2 or script_votes>=2 else None
        pairs=[]
        for j in range(3):
            name=f'b{j}'; word=match[name]; l=match.start(name); r=match.end(name)
            choices=set()
            for cut in range(1,len(word)):
                if word[cut-1] in '+-−*/(' or word[cut] in ')²³' or word[:cut].count('(')!=word[:cut].count(')'):continue
                # A numeral and its adjoining parenthesized factor are not
                # two limits just because the factor contains small powers.
                # Only split at that junction if the local ink also jumps up.
                if word[cut]=='(' and word[cut-1].isdecimal():
                    prev,next_=middle(l+cut-1),middle(l+cut)
                    if not np.isfinite([prev,next_]).all() or prev-next_<.105*row.h:continue
                # Glyph boxes for minus signs and parentheses can overlap
                # the slanted integral sign. Require separated operand ink.
                is_atom=lambda j:raw[start+j] not in '+-−*/()'
                y1=np.array([middle(w) for w in range(l,l+cut) if is_atom(w)])
                y2=np.array([middle(w) for w in range(l+cut,r) if is_atom(w)])
                if not len(y1) or not len(y2):continue
                # Old inline styles still put the limits over/under the
                # baseline; comparison uses actual ink rather than guessed OCR boxes.
                # A retained subscript digit provides independent lexical roles,
                # permitting a slightly smaller separation in compact print.
                marked_lower=bool(re.fullmatch(r'[₀₁₂₃₄₅₆₇₈₉]',word[:cut]))
                min_separation=(.075 if marked_lower else .115)*row.h
                if not (np.isfinite(y1).all() and np.isfinite(y2).all() and np.median(y1)-np.median(y2)>=min_separation):continue
                aa=read_token(word[:cut],l,l+cut);bb=read_token(word[cut:],l+cut,r)
                permitted={v for v in XYZ if str(v) in letters[:j]}
                if aa is None or bb is None or not (aa.free_symbols|bb.free_symbols)<=permitted:continue
                if any(v.is_real is False for v in (aa,bb)):continue
                choices.add((aa,bb))
            if len(choices)!=1:break
            pairs.append(next(iter(choices)))
        if len(pairs)!=3:continue
        X,Y,Z=[next(v for v in XYZ if str(v)==a) for a in letters]
        (a,b),(c,d),(e,f)=pairs
        if (b-a).is_positive is not True or not d.is_Pow or d.exp!=sp.S.Half or c not in (0,-d):continue
        R2=sp.expand(d.base+X*X)
        if R2.free_symbols or R2.is_positive is not True or any((R2-r*r).is_nonnegative is not True for r in (a,b)):continue
        R=sp.sqrt(R2)
        if f.free_symbols or f.is_positive is not True:continue
        s0=sp.Symbol('_rho',nonnegative=True,real=True)
        lower=sp.simplify(e.subs({X:s0,Y:sp.S.Zero}))
        if sp.simplify(e-lower.subs(s0,sp.sqrt(X*X+Y*Y)))!=0:continue
        if not lower.is_polynomial(s0) or sp.degree(lower,s0)>2:continue
        if any(lower.coeff(s0,i).is_nonnegative is not True for i in (0,1,2)):continue
        if (f-lower.subs(s0,R)).is_nonnegative is not True:continue
        # The geometry is bounded by a disk sector, and ordering holds for all r.
        # Replace a principal-root interval by its mathematically
        # equivalent disk predicate; interval clipping no longer tries to
        # evaluate sqrt outside its domain. Drop only provably redundant walls.
        radial=X**2+Y**2
        outside=f"{_fmt(a)} <= {X} <= {_fmt(b)}"
        parts=[] if a==-R and b==R else [outside]
        if c==0:parts.append(f"{Y} >= 0")
        if (lower-s0).is_zero is not True or (f-R).is_nonpositive is not True:
            parts.append(f"{_fmt(radial)} <= {_fmt(R2)}")
        parts.extend([f"{Z} >= {_fmt(e)}",f"{Z} <= {_fmt(f)}"])
        raw_formula=('边界曲面: ' if shell else '')+'; '.join(parts)
        try: mesh_spec=parse_problem(raw_formula)
        except GeometryError:continue
        if mesh_spec.kind==('surface' if shell else 'solid'):
            found.append(Exercise(raw_formula,"从原图定位上下标，再证明柱形投影内上下限不反转。被积函数不决定边界。",row.text,match[0]))
    return found[0] if len(found)==1 else None

def _recover_log_spiral_exponent(im,rows,read_formula):
    """A lost polar angle is restored only with independent visual agreement."""
    out=[]
    for row in rows:
        raw=''.join(row.text.split());gs=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        m=re.search(r"对数螺线([ρr]=([A-Za-z])e([A-Za-z])θ?)(?=[(（]\3>0[)）]在圆[ρr]=\2)",raw)
        if not m or len(gs)!=len(raw) or ''.join(k for k,_ in gs)!=raw:
            out.append(row);continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(v) for _,v in gs[m.start(1):m.end(1)]]))
        votes=strong=0;conflict=False
        for dl,dr,dt,db in ((.05,.14,.17,.11),(.13,.025,.14,.09),(.02,.045,.13,.04),(.22,.07,.10,.05),(.10,.17,.18,.10),(.16,.27,.14,.10)):
            c=(max(0,round(l-dl*row.h)),max(0,round(t-dt*row.h)),min(im.width,round(r+dr*row.h)),min(im.height,round(b+db*row.h)))
            if c[2]-c[0]<20 or c[3]-c[1]<12:continue
            try:
                latex=read_formula(im.crop(c))
                tex=re.sub(r"\\(?:mathrm|mathbf|underline|scriptstyle|textstyle|displaystyle)\b","",latex)
                tex=re.sub(r"[\s{}~]",'',tex).rstrip(",.，")
                tail=re.search(r"([A-Za-z])e\^([A-Za-z])\\theta$",tex)
                if not tail:continue
                explicit=tex[:tail.start()].endswith(r"\rho=")
                if tail.groups()==m.group(2,3):
                    votes+=1;strong+=int(explicit)
                elif explicit:conflict=True
            except (GeometryError,ValueError,RuntimeError,TypeError,SyntaxError,ArithmeticError):pass
        if votes>=2 and strong>=1 and not conflict:
            substitution=f"ρ={m[2]}e^({m[3]}θ)"
            out.append(ReadRow(row.box,raw[:m.start(1)]+substitution+raw[m.end(1):]))
        else:out.append(row)
    return out


def _recover_parametric_exponential(im,rows,formula):
    """Do not read flattened e^t as a product (or vice versa)."""
    out=[]
    from .math_parser import _expression
    for i,row in enumerate(rows):
        expr=''.join(row.text.split())
        if not row.glyphs or not re.search(r"[xyz]=et(?:cos|sin|[,，、上]|$)",expr):
            out.append(row);continue
        vicinity=' '.join(r.text for r in rows[max(0,i-1):i+2])
        if not re.search(r"曲线|螺旋线|参数方程",vicinity):
            out.append(row);continue
        boxes=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(a for a,_ in boxes)!=expr or any(len(a)!=1 for a,_ in boxes):
            out.append(row);continue
        edits=[]
        for m in re.finditer(r"([xyz])=et((?:cos|sin)t)?(?=[,，、上。]|$)",expr):
            t=sp.Symbol('t',real=True)
            e=sp.exp(t)
            trig=m[2]
            if trig:e*=sp.cos(t) if trig.startswith('cos') else sp.sin(t)
            l,top,r,b=_row_box(np.concatenate([np.asarray(q) for _,q in boxes[m.start():m.end()]]))
            votes=[]
            for dl,dt,dr,db in ((.06,.09,.04,.04),(.11,.13,.06,.09),(.04,.08,-.03,.07)):
                crop=(max(0,round(l-dl*row.h)),max(0,round(top-dt*row.h)),
                      min(im.width,round(r+dr*row.h)),min(im.height,round(b+db*row.h)))
                if crop[2]-crop[0]<22 or crop[3]-crop[1]<12:continue
                try:
                    s=formula(im.crop(crop))
                    if not re.search(r"e\s*\^\s*\{?\s*t",s):continue
                    # These small coordinate crops contain only e^t and an
                    # optional named elementary trig factor. Layout commands
                    # may separate its letters, but not change either token.
                    s=re.sub(r"\\(?:mathbf|mathrm|scriptstyle|displaystyle|textstyle|operatorname)\b","",s)
                    s=re.sub(r"\\(sin|cos)\b",r"\1",s)
                    bare=re.sub(r"[\s{}~]|\\[,;! ]","",s).rstrip(".,;")
                    if bare==m[1]+"=e^t"+(trig or ""):
                        votes.append(True)
                except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
            if len(votes)>=2:
                edits.append((m.start(),m.end(),m[1]+"="+_fmt(e)))
        for l,r,val in reversed(edits):expr=expr[:l]+val+expr[r:]
        out.append(ReadRow(row.box,expr) if edits else row)
    return out

def _recover_named_radius_glyph(im,rows,formula):
    """Confirm a flattened or duplicate squared glyph in a declared radius."""
    result=[];ink=np.asarray(im.convert('L'))<145
    for row in rows:
        if not row.glyphs or _SOURCE.search(row.text) or _ANS.search(row.text):
            result.append(row);continue
        word=''.join(row.text.split());g=[(''.join(line[0].split()),line[2]) for line in row.glyphs]
        if ''.join(q for q,_ in g)!=word or any(len(q)!=1 for q,_ in g):
            result.append(row);continue
        target=re.search(r"(?:Ω(?:[tₜ])?[:：]|[ΣS](?:t|ₜ)(?:是|为)圆柱体)"
                         r"[xyz][²2]\+[xyz][²2](?:\+[xyz][²2])?(?:≤|<=)(t(?:²2|2))(?![23456789x-z])",word)
        if not target:result.append(row);continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(shape) for _,shape in g[target.start(1):target.end(1)]]))
        if r-l<7:result.append(row);continue
        y,_=np.where(ink[max(0,t):min(im.height,b),max(0,l):min(im.width,r)])
        if y.size<8:result.append(row);continue
        p0,p1=np.quantile(y+max(0,t),(.02,.99));votes=0
        for dl,dr,dt,db in ((.05,.04,.12,.10),(.08,.00,.20,.13),(.015,.02,.16,.16),(.1,.05,.24,.18)):
            crop=(max(0,round(l-dl*row.h)),max(0,round(p0-dt*row.h)),min(im.width,round(r+dr*row.h)),min(im.height,round(p1+db*row.h)))
            if crop[2]-crop[0]<16 or crop[3]-crop[1]<15:continue
            try:
                tex=formula(im.crop(crop))
                raw=re.sub(r"\\(?:mathit|mathrm|mathbf|scriptstyle|displaystyle)\b|\\[!,; ]","",tex)
                raw=re.sub(r"[\s{}]","",raw).strip("。，、,:;.")
                if raw=='t^2':votes+=1
            except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
        if votes>=2:
            # A token in the OCR text is replaced only if it occurs in the
            # scoped domain phrase, never in the surrounding limit/integrand.
            positions=[i for i,c in enumerate(row.text) if not c.isspace()]
            result.append(ReadRow(row.box,row.text[:positions[target.start(1)]]+'t²'+row.text[positions[target.end(1)-1]+1:]))
        else:result.append(row)
    return result


def _recover_paired_intrinsic_radius_domains(im,rows):
    """Two separately named domains read from uninterrupted integral scripts."""
    from .question_parts import QuestionPart
    ink=np.asarray(im.convert('L'))<145
    safe_rows=[r for r in rows if r.glyphs and not _SOURCE.search(r.text) and not _ANS.search(r.text)]
    def tokens(row):
        text=''.join(row.text.split())
        g=[(''.join(q[0].split()),q[2]) for q in row.glyphs]
        return (text,g) if ''.join(x for x,_ in g)==text and all(len(x)==1 for x,_ in g) else ('',[])
    def y_at(g,k):
        l,a,r,b=_row_box(np.asarray(g[k][1]))
        y,_=np.where(ink[max(0,a):min(im.height,b),max(0,l):min(im.width,r)])
        return float(np.median(y)+max(0,a)) if y.size>=4 else math.nan
    other=None
    for prev,nxt in zip(safe_rows,safe_rows[1:]):
        if nxt.box[1]-prev.box[3]>1.1*prev.h or nxt.box[0]-prev.box[0]>.18*im.width:continue
        a,ga=tokens(prev);b,gb=tokens(nxt)
        if not a or not b:continue
        if len(re.findall(r"[A-Z]\(t\)=(?:∬|∭)",a+b))!=2:continue
        if re.search(r"下半|上方|边界|外侧|另一区域|挖去|无界|投影",a+b):continue
        q=re.search(r"([A-Z])\(t\)=(?:∬+|∭+)(x²\+y²\+z²)≤$",a)
        w=re.search(r"^t²f\(.{3,80}?\)(?:dV|dv|dxdydz)[,，]([A-Z])\(t\)=∬(x²\+y²)≤t²f\(.{3,80}?\)d[σS]",b)
        if not q or not w or q[1]==w[1]:continue
        readings=[
            ([y_at(ga,q.start(2)+j) for j in (0,3,6)],y_at(ga,q.start(1)),prev.h),
            ([y_at(gb,w.start(2)+j) for j in (0,3)],y_at(gb,w.start(1)),nxt.h),
            ([y_at(gb,0)],y_at(gb,2),nxt.h)]
        if not all(np.isfinite(points+[base]).all() and float(np.median(points))-base>=.055*h
                   for points,base,h in readings):continue
        result=(
            QuestionPart(1,f'{q[1]}(t) 使用的球域',"x^2+y^2+z^2 <= T^2; T > 0",
                         "原图积分符号下写的是球域，保留半径作为参数 T。",label=q[1]+"(t) 的积分域"),
            QuestionPart(2,f'{w[1]}(t) 使用的平面圆盘',"z = 0; x^2+y^2 <= T^2; T > 0",
                         "积分符号下写的是两个坐标的圆盘；与球域分别选择。",label=w[1]+"(t) 的积分域"),
        )
        if other:return ()
        other=result
    return other or ()


def _recover_split_ball_radius_limit(im,rows,formula):
    """When a printed volume integral wraps, verify the continuation of its radius."""
    ink=np.asarray(im.convert('L'))<145
    available=sorted((q for q in rows if q.glyphs and not _SOURCE.search(q.text) and not _ANS.search(q.text)),
                     key=lambda r:(r.cy,r.box[0]))
    ready=[]
    for first,second in zip(available,available[1:]):
        if second.box[1]-first.box[3]>.9*first.h or abs(second.box[0]-first.box[0])>.1*im.width:continue
        a=''.join(first.text.split());b=''.join(second.text.split())
        if re.search(r"下半|上半|取小于|挖去|空心|额外|另外|交集|并集|边界",a+b):continue
        m=re.search(r"limt(?:→|->)0\+[^∬∭]{0,26}(?:∬+|∭+)x²\+y²\+z²≤$",a)
        n=re.match(r"t(?:²|2)?(?=f\(.{2,100}?[dD][Vv])",b)
        if not m or not n:continue
        glyph=[(''.join(k[0].split()),k[2]) for k in second.glyphs]
        if ''.join(v for v,_ in glyph)!=b or any(len(v)!=1 for v,_ in glyph):continue
        l,t,r,bot=_row_box(np.concatenate([np.asarray(v) for _,v in glyph[:len(n[0])]]))
        # The contiguous integrand starts next; do not use it as evidence of
        # the power. Crops differ by offsets, but always exclude body pixels
        # below the location of the lower-script radius.
        l2,t2,r2,b2=_row_box(np.asarray(glyph[len(n[0])][1]))
        yy,_=np.where(ink[max(0,t):min(im.height,bot),max(0,l):min(im.width,max(r,l2))])
        if yy.size<7:continue
        low,high=np.quantile(yy+max(0,t),(.03,.997))
        if len(n[0])==1:
            # A small superscript can have been merged into the neighbouring
            # glyph box; read the local pair rather than spelling it in.
            r=max(r, min(l2+round(.12*second.h),r2))
        else:r=max(r,l2)
        votes=0
        for dl,dr,du,dd in ((.07,0,.14,.09),(.05,.03,.19,.10),(.07,-.025,.22,.11),(.02,.015,.15,.15)):
            crop=(max(0,round(l-dl*second.h)),max(0,round(low-du*second.h)),
                  min(im.width,round(r+dr*second.h)),min(im.height,round(high+dd*second.h)))
            if crop[2]-crop[0]<12 or crop[3]-crop[1]<15:continue
            try:
                out=formula(im.crop(crop))
                out=re.sub(r"\\(?:mathrm|mathbf|mathit|scriptstyle|displaystyle)\b|\\[!,; ]","",out)
                out=re.sub(r"[\s{}]","",out).strip(",;.")
                if out=='t^2':votes+=1
            except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
        if votes>=2:
            ready.append(Exercise("x^2+y^2+z^2 <= T^2; T > 0",
                                  "逐行核对后读出下标半径是 t；在参数栏以 T 保留这个随极限变化的量。",
                                  _row_raw(rows),"∭ 下标 x²+y²+z²≤t²"))
    return ready[0] if len(ready)==1 else None


def _recover_symbolic_radial_subscript(im,rows,formula):
    """A symbolic-radius circle or sphere in the integral subscript."""
    ink=np.asarray(im.convert('L'))<145
    found=[]
    for row in rows:
        if (not row.glyphs or _SOURCE.search(row.text) or _ANS.search(row.text)
                or re.search(r"方向|截取|部分|另一路径|轨迹",row.text)):continue
        raw=''.join(row.text.split())
        g=[(''.join(h[0].split()),h[2]) for h in row.glyphs]
        if ''.join(v for v,_ in g)!=raw or any(len(v)!=1 for v,_ in g):continue
        sub=re.search(r"(?:∮|∬+∫?|∫{2,3})([xyz][2²]\+[xyz][2²](?:\+[xyz][2²])?)=([A-Za-z])([2²])(?=[+\-\[({0-9xyz])",raw)
        if not sub or sub[2] in 'xyzuvtEe':continue
        variables=sub[1][::3]
        sphere=set(variables)==set('xyz') and len(variables)==3
        circle=set(variables)==set('xy') and len(variables)==2
        if not (sphere or circle):continue
        if sphere and not (raw[sub.start()] in '∬∫' and re.search(r"d[Sσ][。. ]?$",raw)):continue
        if circle and not (raw[sub.start()]=='∮' and re.search(r"ds[。. ]?$",raw)):continue
        s0,e0=sub.start(1),sub.end(3)
        def glyph_height(n):
            l,t,r,b=_row_box(np.asarray(g[n][1]))
            y,_=np.where(ink[max(t,0):min(b,im.height),max(l,0):min(r,im.width)])
            return float(np.median(y)+max(t,0)) if y.size>=4 else math.nan
        math_ys=[glyph_height(s0+3*i) for i in range(len(variables))]+[glyph_height(sub.start(2))]
        body_ys=[glyph_height(i) for i in range(e0,min(e0+9,len(raw))) if raw[i].isalpha() and raw[i] not in 'ds']
        if not np.isfinite(math_ys+body_ys).all() or len(body_ys)<2 or np.median(math_ys)-np.median(body_ys)<.06*row.h:continue
        l,t,r,b=_row_box(np.concatenate([np.asarray(p) for _,p in g[s0:e0]]))
        yy,_=np.where(ink[max(0,t):min(im.height,b),max(0,l):min(im.width,r)])
        if yy.size<18:continue
        y0,y1=np.quantile(yy+max(0,t),(.02,.996));proof=0
        expected=lambda read: sp.expand(_geo_expr(read.split('=')[0])-_geo_expr(read.split('=')[1]))
        declared='+'.join(v+'^2' for v in variables)
        goal=expected(_normalize_relation(f"{declared}={sub[2]}^2"))
        for dl,dr,du,dd in ((.015,0,.10,.055),(.02,.02,.14,.075),(.00,-.01,.16,.05),(.035,.03,.12,.12),(-.045,-.055,.06,.055),(-.032,-.038,.08,.045)):
            crop=(max(0,round(l-dl*row.h)),max(0,round(y0-du*row.h)),min(im.width,round(r+dr*row.h)),min(im.height,round(y1+dd*row.h)))
            if crop[2]-crop[0]<24 or crop[3]-crop[1]<15:continue
            try:
                f=formula(im.crop(crop))
                f=re.sub(r"\\(?:scriptstyle|displaystyle|textstyle)\b","",f)
                cropped=re.sub(r"\\(?:mathbf|mathrm|mathit|left|right|hat)\b|\\[!,; ]","",f)
                cropped=re.sub(r"[\s{}]","",cropped)
                compact=re.fullmatch(r"(?:\\(?:lambda|Pi)\^\\prime)?(?:x\^2\+y\^2|y\^2\+x\^2)="
                                     +re.escape(sub[2])+r"\^2(?:\\Pi\^2)?",cropped)
                q=_normalize_relation(f)
                if compact or q.count('=')==1 and expected(q)==goal:proof+=1
            except (GeometryError,ValueError,ArithmeticError,RuntimeError,TypeError,SyntaxError):pass
        if proof<2:continue
        param=sub[2]
        out=(f"{declared} = {param}^2; {param}^2 > 0" if sphere else
             f"x = Abs({param})*cos(t); y = Abs({param})*sin(t); z = 0; 0 <= t <= 2*pi; {param}^2 > 0")
        found.append(Exercise(out,"只保留经字形位置与原图裁片共同确认的积分域；后跟的被积函数不参加几何转换。",
                              _row_raw(rows),raw[s0:e0]))
    return found[0] if len(found)==1 else None


def _recover_literal_integral_subscript(im,rows,formula):
    """An explicit domain under a multi-integral sign is itself geometry."""
    read=[];failed=False
    for row in rows:
        if not row.glyphs or _SOURCE.search(row.text) or _ANS.search(row.text):continue
        raw=''.join(row.text.split())
        boxes=[(''.join(g[0].split()),g[2]) for g in row.glyphs]
        if ''.join(k for k,_ in boxes)!=raw or any(len(k)!=1 for k,_ in boxes):continue
        for m in re.finditer(r"(?:∬+|∭+|∫{2,3})([xyz][²2]\+[xyz][²2]\+[xyz][²2])([≤=])([0-9]+)"
                         r"(?=(?:f\(|\(|[A-Za-z]\())",raw):
            if set(m[1][::3])!={'x','y','z'}:continue
            if re.search(r"外侧|内侧|上侧|下侧|包围|截取|边界",raw):
                return None
            suffix=raw[m.end():]
            if m[2]=='=' and not re.search(r"dS|ds|dσ",suffix):continue
            if m[2]=='≤' and not re.search(r"dV|dv|dxdydz|dydzdx|dzdxdy",suffix):continue
            if int(m[3])<=0:continue
            relation=m[1].replace('2','^2').replace('²','^2')+(' <= ' if m[2]=='≤' else ' = ')+m[3]
            if '2' in m[1]:
                l,t,r,b=_row_box(np.concatenate([np.asarray(z) for _,z in boxes[m.start(1):m.end(3)]]))
                target=tuple(_geo_expr(u) for u in _REL.split(_normalize_relation(relation)))
                votes=0
                arr=np.asarray(im.convert('L'))<145
                iy,_=np.where(arr[max(0,t):min(im.height,b),max(0,l):min(im.width,r)])
                if len(iy)<15:failed=True;continue
                pp0,pp1=np.quantile(iy+max(0,t),(.035,.995))
                for a,c,d,e in ((.03,.01,.14,.05),(.08,.03,.10,.18),(.005,-.035,.11,.05),(.035,-.015,.14,.14)):
                    crop=(max(0,round(l-a*row.h)),max(0,round(pp0-d*row.h)),
                          min(im.width,round(r+c*row.h)),min(im.height,round(pp1+e*row.h)))
                    if crop[2]-crop[0]<25 or crop[3]-crop[1]<15:continue
                    try:
                        latex=formula(im.crop(crop))
                        tex=re.sub(r"\\(?:scriptstyle|textstyle|displaystyle)\b","",latex)
                        rr0=_normalize_relation(tex)
                        if _operator_sequence(rr0)!=['<=' if m[2]=='≤' else '=']:continue
                        proof=tuple(_geo_expr(v) for v in _REL.split(rr0))
                        if proof==target:votes+=1
                    except (GeometryError,ValueError,RuntimeError,TypeError,ArithmeticError,SyntaxError):pass
                if votes<2:failed=True;continue
            read.append((m[2],m[3],relation,m[0]))
    if failed or not read or len({(x[0],x[1]) for x in read})!=1:return None
    return Exercise(read[0][2],"只提取多重积分符号下明写的几何等式或不等式；后面的被积函数不是区域。",_row_raw(rows),read[0][3])

def _plain_numbered_stem(rows):
    # Start from a printed task heading that can occupy its own line. A
    # single-column paragraph can continue after a valid first subproblem.
    # Never use the whole image transcript for columns, figures or headings
    # unrelated to a numbered group.
    from .question_parts import split_numbered
    groups=_ordered(rows)
    if groups and 2<=len(groups)<=5 and re.match(r"^\s*填空题",groups[0][0].text):
        compact=all(all(b.box[0]-a.box[2]<=.7*max(a.h,b.h) for a,b in zip(g,g[1:])) for g in groups)
        tight=all(abs(g[0].box[0]-groups[0][0].box[0])<=.8*max(g[0].h,groups[0][0].h)
                  for g in groups)
        tight &= all(.45*min(g[0].h,h[0].h)<=h[0].cy-g[0].cy<=2*max(g[0].h,h[0].h)
                     for g,h in zip(groups,groups[1:]))
        all_rows=[r for g in groups for r in g]
        if compact and tight and not any(_SOURCE.match(r.text) or _ANS.match(r.text) for r in all_rows):
            reading=_row_raw(all_rows)
            split=split_numbered(reading)
            if split and any(re.search(r"[ΣSΩΩD]\s*(?:为|是|:)\s*(?:球面|柱面|锥面|抛物面|区域|曲面)",p)
                             for p in split[1]):
                return reading
    if not groups or any(len(g)!=1 for g in groups):
        return None
    lines=[g[0] for g in groups]
    if not re.search(r"^\s*(?:计算|求|利用|选用|选择|化三重|把对|填空题)",lines[0].text):
        return None
    semantic=[]
    for r in lines:
        if _ANS.match(r.text) or _SOURCE.match(r.text) or _INLINE_FOOTER.match(r.text):
            break
        semantic.append(r)
    if len(semantic)<2:
        return None
    if any(abs(r.box[0]-semantic[0].box[0])>1.4*semantic[0].h for r in semantic):
        return None
    if any((b.cy-a.cy)>2.6*max(a.h,b.h) for a,b in zip(semantic,semantic[1:])):
        return None
    reading=_row_raw(semantic)
    split=split_numbered(reading)
    if not split:return None
    if _has_subproblems(reading):return reading
    if re.match(r"^\s*填空题",split[0]) and any(re.search(
           r"[ΣSΩΩD]\s*(?:为|是|:)\s*(?:球面|柱面|锥面|抛物面|区域|曲面)",p) for p in split[1]):
        # A genuinely numbered abstract sibling does not license parsing the
        # sole concrete sibling as if it represented the entire screenshot.
        return reading
    return None


def _restore_short_observation_tail(rows,hint):
    """Recover a discarded next baseline only for a nearby explicit qualifier."""
    if "时针" in hint or len(hint)>420:
        return ""
    groups=_ordered(rows)
    if not hint.strip() and len(groups)!=2:return ""
    clean=_normalize_relation(clean_question_text(hint)) if hint.strip() else ""
    found=[]
    for a,b in zip(groups,groups[1:]):
        first,second=_row_raw(a).strip(),_row_raw(b).strip()
        if not re.search(r"[,，]$",first) or len(second)>90 or "时针" not in second:
            continue
        if not re.match(r"^(?:若\s*)?(?:从|面对)\s*[Oo0xyz]",second):
            continue
        aa,bb=a[0],b[0]; height=max(aa.h,bb.h)
        if abs(aa.box[0]-bb.box[0])>1.2*height or not .45*min(aa.h,bb.h)<=bb.cy-aa.cy<=2.7*height:
            continue
        if clean:
            if _normalize_relation(clean_question_text(first))!=clean:continue
        elif not re.match(r"^(?:空间)?曲线\s*[A-Za-zΓγ]\s*(?:是|为|[:：])",first):
            continue
        found.append(first+"\n"+second)
    return found[0] if len(found)==1 else ""


def _unlabelled_fractional_cylinder_one_line(rows):
    """A question crop can be complete even without the exercise label."""
    groups=_ordered(rows)
    if len(groups)!=1:return None
    raw=_row_raw(groups[0])
    if not re.match(r"^\s*(?:求|计算)\s*(?:圆)?柱面",raw) or not re.search(r"面积[。.]?\s*$",raw):
        return None
    if re.search(r"另一|分别|部分[,.，]|仅取|第一[卦象]限",raw):return None
    from .text_conversion import _fractional_power_cylindrical_patch,_cylinder_between_crossing_graphs,_general_even_power_cylindrical_patch
    exact=_normalize_relation(clean_question_text(raw))
    if len(groups[0])==1 and groups[0][0].verified_baseline_division:
        normal=_cylinder_between_crossing_graphs("求"+exact[2:] if exact.startswith("计算") else exact)
        if normal:
            return Exercise(normal[0],normal[1],raw,normal[2])
    found=_fractional_power_cylindrical_patch(exact) or _general_even_power_cylindrical_patch(exact)
    return Exercise(found[0],found[1],raw,None) if found else None


def extract_exercise(im,ocr_out,recognize_formula=None,recognize_text_line=None,diagnostics=None):
    texts=tuple(ocr_out.txts or ())
    raw="\n".join(str(t) for t in texts)
    trace=diagnostics if diagnostics is not None else {}
    word=getattr(ocr_out,'word_results',None)
    boxes=getattr(ocr_out,'boxes',None)
    try:
        if boxes is None or len(boxes)!=len(texts):
            raise ValueError("OCR line and polygon count differ")
        rows=[]
        for i,(box,t) in enumerate(zip(boxes,texts)):
            corners=np.asarray(box,dtype=float)
            if corners.ndim!=2 or corners.shape[1]!=2 or corners.shape[0]<3 or not np.isfinite(corners).all():
                raise ValueError("invalid OCR polygon")
            glyphs=tuple(word[i]) if word is not None and i<len(word) and word[i] else ()
            rows.append(ReadRow(_row_box(corners),str(t),glyphs))
    except (TypeError,ValueError,IndexError,OverflowError):
        trace['status']='layout_unreliable'
        return raw,None
    ordered=_row_raw(rows)
    clean_ordered=clean_question_text(ordered)
    named_sets=re.findall(r"(?<![A-Za-z])([ΩΩD])(?:\s*\([^)]*\))?\s*=\s*\{",clean_ordered)
    if len(set('Ω' if k=='Ω' else k for k in named_sets))>1:
        from .question_parts import convert_related_radial_domains
        try:
            groups=convert_related_radial_domains(clean_ordered)
        except (GeometryError,ValueError,TypeError,ArithmeticError):
            groups=()
        if groups:
            trace.update(status='parts_available',question_stem=clean_ordered,question_parts=groups)
            return ordered,None
        if not _has_subproblems(clean_ordered):
            trace.update(status='multiple_questions',question_stem=clean_ordered)
            return ordered,None
    if _explicit_head_count(rows)>1:
        trace['status']='multiple_questions'
        return ordered,None
    if recognize_formula is not None:
        rows=_recover_fractional_power(im,rows,recognize_formula)
        rows=_recover_general_even_cylinder_scope(im,rows,recognize_formula)
        rows=_recover_paired_parabolas(im,rows,recognize_formula)
        rows=_recover_numeric_hollow_quadric_squares(im,rows,recognize_formula)
        rows=_recover_dropped_power_bases(im,rows,recognize_formula)
        rows=_recover_symbolic_box_letters(im,rows,recognize_formula)
        rows=_recover_polar_trig_literal(im,rows,recognize_formula)
        rows=_recover_planar_rotation_exponent(im,rows,recognize_formula)
        rows=_recover_log_spiral_exponent(im,rows,recognize_formula)
        rows=_recover_parametric_exponential(im,rows,recognize_formula)
        rows=_recover_named_radius_glyph(im,rows,recognize_formula)
    # A complete unnumbered inequality declaration sometimes OCR-splits its
    # last Chinese word from the preceding expression on the same baseline.
    # Only use the full, exactly scoped, all-polynomial clause; it cannot
    # admit answers, titles, unnamed givens or a second question.
    if declaration_layout:=_complete_declaration_layout(rows):
        full_clause=clean_question_text(_row_raw(rows))
        if declared:=_closed_numeric_declaration(full_clause):
            formula,signs=declared
            if formula and _spaced_digits_in_literal_cutoff(declaration_layout,im):
                trace.update(status='formula_read_incomplete',question_stem=full_clause,
                             unresolved_math=["数字间有明显的字距；未把打印的两个数自动拼成一个上下限。"])
                return ordered,None
            recovered=False
            if (not formula and recognize_formula is not None
                    and (reread:=_recover_overlapped_declaration_digit(declaration_layout,im,recognize_formula))):
                full_clause,(formula,signs)=reread
                recovered=True
            if ray_proof:=_translated_axis_witness(signs):
                trace.update(status='unbounded_geometry',question_stem=full_clause,
                             unresolved_math=list(ray_proof)+(["同一上标由相互重叠的框重复转录；已分别重读两处图像片段。"] if recovered else []))
                return ordered,None
            if formula:
                return ordered,Exercise(formula,
                    "已保留题面的全部明示约束；显示范围不是题面的截面。",full_clause,full_clause)
            trace.update(status='formula_read_incomplete',question_stem=full_clause,
                         unresolved_math=["有一条明示不等式暂未可靠读出；请核对所有上下限后重新转换。"])
            return ordered,None
    # If the entire visually coherent paragraph forms a certificate, its
    # second line must not be omitted merely because it starts with math.
    # This route cannot repair an extra digit or bypass a guard.
    if re.search(r"围成|所围",clean_ordered) and re.search(r"[ΩΩ]",clean_ordered):
        complete=_certified_single_paragraph(rows,im.width)
        # A suffix-only math line may be much shorter than the line above.
        # Require flush left, neighbouring baselines, and no answer/section
        # markers, and keep every OCR box from the two-line paragraph.
        if not complete:
            all_groups=_ordered(rows)
            if len(all_groups)==2:
                a,b=all_groups
                aligned=(abs(a[0].box[0]-b[0].box[0])<=.8*max(a[0].h,b[0].h)
                    and .49*min(a[0].h,b[0].h)<=b[0].cy-a[0].cy<=2.7*max(a[0].h,b[0].h))
                aligned &= all(not any(u.box[0]<0 or u.box[2]>im.width or _ANS.match(u.text) or _SOURCE.match(u.text) for u in g)
                               and not any(v.box[0]-u.box[2]>2.1*max(u.h,v.h) for u,v in zip(g,g[1:]))
                               for g in all_groups)
                if aligned and re.search(r"[ΩΩ]",_row_raw(a)) and re.search(r"围成|所围",_row_raw(b)):
                    complete=a+b
        if complete:
            try:
                result=_decode_region(_row_raw(complete))
                if result and result.explanation.startswith(("比较两个面的交线","按系数的明示大小")):
                    return ordered,result
            except (GeometryError,ValueError,SyntaxError,TypeError,ArithmeticError):
                pass
    stem,more=_pick_stem(rows,*im.size)
    stem=_restore_set_tail(rows,stem)
    trace['question_stem']=_row_raw(stem)
    trace['status']='multiple_questions' if more else ('stem_not_found' if not stem else 'conversion_unresolved')
    if not stem and not more:
        try:
            if len(_ordered(rows))<=2:
                from .text_conversion import _explicit_axis_chain_task,_explicit_verbal_dimension_task
                raw_words=_row_raw(rows)
                if chain:=_explicit_axis_chain_task(raw_words):
                    if not _validated_numeric_chain_spacing(im,rows):
                        trace.update(status='formula_read_incomplete',question_stem=raw_words,optical_bound_conflict=True,
                                     unresolved_math=["有数字之间的间距无法可靠判断。请核对原图的上下限；未把它们自动拼成一个数。"])
                        return ordered,None
                    trace['numeric_spacing_verified']=True
                    return ordered,Exercise(chain[0],chain[1],raw_words,chain[2])
                if words:=_explicit_verbal_dimension_task(raw_words):
                    return ordered,Exercise(words[0],words[1],raw_words,words[2])
            if direct:=_unlabelled_fractional_cylinder_one_line(rows):return ordered,direct
        except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError,sp.PolynomialError):
            pass
    if intrinsic_named_parts:=_recover_paired_intrinsic_radius_domains(im,rows):
        trace.update(status='parts_available',question_parts=intrinsic_named_parts)
        return ordered,None
    from .text_conversion import _shared_variable_radius_domain
    if shared_radius:=_shared_variable_radius_domain(trace['question_stem']):
        known_formula,reason,evidence=shared_radius
        return ordered,Exercise(known_formula,reason,trace['question_stem'],evidence)
    from .question_parts import convert_named_objects
    if not more and recognize_formula is not None:
        stem=_recover_scoped_reference_disk_radius(im,stem,recognize_formula,rows)
        trace["question_stem"]=_row_raw(stem)
    if named_parts:=convert_named_objects(trace["question_stem"]):
        trace.update(status='parts_available',question_parts=named_parts)
        return ordered,None
    if not more and (scoped:=_definition_only_shape_scope(trace['question_stem']))[0]:
        trace.update(status=scoped[0],unresolved_math=list(scoped[1]))
        return ordered,None
    if not more and (abstract:=_abstract_formula_task(trace['question_stem']))[0]:
        trace.update(status=abstract[0],unresolved_math=list(abstract[1]))
        return ordered,None
    if not more and (missing:=_worded_missing_geometry(trace['question_stem'])):
        trace.update(status='insufficient_geometry',unresolved_math=list(missing))
        return ordered,None
    if _no_concrete_geometry_task(trace['question_stem']):
        trace['status']='no_geometry_object'
        return ordered,None
    plain=_plain_numbered_stem(rows)
    if plain or _has_subproblems(trace['question_stem']):
        from .question_parts import convert_numbered
        if plain:
            trace['question_stem']=plain
        # The raw OCR remains available above. Only use visual edits that
        # have been independently confirmed on cropped formula pixels.
        if recognize_formula is not None and not plain:
            patched=_recover_numbered_circle_power(im,stem,recognize_formula)
            reread=_row_raw(patched)
            if reread!=trace['question_stem']:
                trace['question_stem']=reread
        parts=convert_numbered(trace['question_stem'])
        trace['status']='parts_available' if parts and any(part.formula for part in parts) else 'multiple_questions'
        trace['question_parts']=parts
        return ordered,None
    hint=trace['question_stem']
    if not more:
        try:
            extended=_restore_short_observation_tail(rows,hint)
            if extended:
                from .text_conversion import _exact_viewed_round_intersection,_edge_on_observation_note
                text=_normalize_relation(clean_question_text(extended))
                if notes:=_edge_on_observation_note(text):
                    trace.update(question_stem=extended,status='ambiguous_geometry',unresolved_math=list(notes))
                    return ordered,None
                if declared:=_exact_viewed_round_intersection(text):
                    return ordered,Exercise(declared[0],declared[1],extended,None)
        except (GeometryError,ValueError,TypeError,SyntaxError,ArithmeticError,sp.PolynomialError):
            pass
    if not stem:return ordered,None
    if (re.search(r"(?:其中\s*)?(?:[LΓC]|路径|积分路径)\s*(?:为|是|取|上)?[^。\n]{0,75}任意"
                 r"(?:一条|的|分段光滑|简单|一条连续|连续|光滑|平滑|封闭|闭合|闭|\s){0,7}(?:曲线|路径)",hint)
            and not re.search(r"圆弧|直线段|沿抛物线|方程为|曲线的方程|该曲线的方程",hint)):
        trace['status']='arbitrary_trajectory'
        return ordered,None
    semantic_status,notes=_semantic_abstention(hint)
    if semantic_status:
        trace['status']=semantic_status
        if notes:trace['unresolved_math']=list(notes)
        return ordered,None
    if _explicitly_unspecified(hint):
        trace['status']='insufficient_geometry'
        return ordered,None
    if (re.search(r"求[^。]{0,45}(?:散度|旋度|grad|div|rot)|(?:试证|证明)\s*(?:[:：]\s*)?(?:rot|div|grad)",hint,re.I)
            and not re.search(r"曲面|平面|曲线|区域|立体|球|柱|抛物|圆周|截线|半空间|通量|截面|边界",hint)):
        trace['status']='insufficient_geometry'
        return ordered,None

    stem=_recover_visual(im,stem,recognize_formula,recognize_text_line)
    stem,stacked_uncertain=_stacked_plane_boundary_recheck(im,stem,recognize_formula)
    if stacked_uncertain:
        trace.update(status='formula_read_incomplete',question_stem=_row_raw(stem),optical_bound_conflict=True,unresolved_math=[stacked_uncertain])
        return ordered,None
    stem,grouped_uncertain=_scoped_grouped_exponents(im,stem,recognize_formula)
    if grouped_uncertain:
        trace.update(status='formula_read_incomplete',question_stem=_row_raw(stem),optical_bound_conflict=True,unresolved_math=[grouped_uncertain])
        return ordered,None
    # A narrow, tall π-2 detection may really be a stacked fraction. Re-read
    # the pixels before trusting it as an offset in a geometric boundary.
    if recognize_formula is not None:
        verified=[]
        for r in stem:
            b=r.box
            tall=r.h>1.15*max(1,b[2]-b[0])
            if tall and re.fullmatch(r"\s*π\s*[-_−]\s*\d+\s*",r.text):
                pad=max(3,int(.08*r.h))
                try:
                    actual=recognize_formula(im.crop((max(0,b[0]-pad),max(0,b[1]-pad),
                                                        min(im.width,b[2]+pad),min(im.height,b[3]+pad))))
                except (GeometryError, ValueError, RuntimeError):
                    return ordered,None
                wanted=re.sub(r"\s+","",actual)
                if re.fullmatch(r"\\(?:d|t)?frac\{\\pi\}\{\d+\}",wanted):
                    r=ReadRow(r.box,actual)
                elif not re.fullmatch(r"\\pi-\d+",wanted):
                    return ordered,None
                else:
                    # The apparent horizontal OCR result is contradicted by
                    # its box geometry and not backed by an explicit fraction.
                    return ordered,None
            verified.append(r)
        stem=verified
    transcript=_row_raw(stem)
    trace['question_stem']=transcript
    def decode(reading):
        # An OCR guess can produce an incomplete LaTeX command. It must
        # never erase an independent valid reading or the raw transcription.
        try:
            return _decode_region(reading,trace)
        except (GeometryError, ValueError, SyntaxError, TypeError, ArithmeticError):
            trace['status']='formula_read_incomplete'
            return None
    base=decode(transcript)
    primary=(base.geometry_evidence if base else None) or transcript
    marker=re.search(r"其中|Ω\s*[:：]|由(?:曲面|平面|抛物面)|位于",primary)
    if marker:primary=primary[marker.start():]
    if base is not None and "√" in primary:
        # Parenthesis-free radical chains in the boundaries need an
        # image-aware pass, but the integrand is intentionally out of scope.
        if re.search(r"√\s*[\dx-z].{0,4}[²+\-−]",primary):base=None
    if recognize_formula is None:return ordered,base
    try:
        hybrid=_row_raw([ReadRow(r.box,_replace_math(r,im,recognize_formula)) for r in stem])
    except (GeometryError,ValueError,SyntaxError,TypeError,ArithmeticError,IndexError):
        trace['status']='layout_unreliable'
        return ordered,base
    trace['formula_candidate_text']=hybrid
    incomplete_direct=bool(trace.get('unresolved_math'))
    other=decode(hybrid)
    if base is None and other is not None and incomplete_direct:
        if _operator_sequence(transcript)!=_operator_sequence(hybrid):
            trace['status']='conflicting_readings'
            return ordered,None
    if base is not None and other is not None:
        # Identical canonical strings are already agreement. Comparing an
        # uninstantiated branch or trig guard by numerical preview would
        # create an artificial conflict in that case.
        if base.formula.strip()==other.formula.strip():
            return ordered,base
        # Prefer direct text when syntax is already clear. A second reading
        # that would change axes, inequalities or constants is surfaced rather
        # than silently substituted. Equivalent math survives formatting.
        if not _same_geometry(base.formula,other.formula):
            trace['status']='conflicting_readings'
            return ordered,None
        return ordered,base
    if base is not None:
        return ordered,base
    if other is not None:
        primary=transcript
        start=re.search(r"其中|Ω\s*[:：]|由(?:曲面|平面|抛物面)|位于",primary)
        if start:primary=primary[start.start():]
        primary=re.sub(r"(?<![A-Za-z])[IV]\s*=", "",primary)
        count=len(_REL.findall(primary.translate(_CN_DASH)))
        detected=len(_REL.findall(other.formula))
        if detected<count and not re.search(r"旋转|绕\s*[xyz]\s*轴|介于",primary):
            return ordered,None
    return ordered, other or _recover_ordered_simplex_identity(im,rows) or _recover_annotated_iterated_integral(im,rows) or _recover_nested_radial_limits(im,rows,recognize_formula) or _recover_literal_integral_subscript(im,rows,recognize_formula) or _recover_symbolic_radial_subscript(im,rows,recognize_formula) or _recover_split_ball_radius_limit(im,rows,recognize_formula) or _recover_rotation_profile(im, stem, recognize_formula)

def _same_geometry(first,second):
    from .problem_parser import NORMAL_SUFFIX, RADIAL_NORMAL_SUFFIX, BOUNDARY_PREFIX
    a,b=BOUNDARY_PREFIX.match(first),BOUNDARY_PREFIX.match(second)
    if bool(a)!=bool(b):
        return False
    first=first[a.end():] if a else first
    second=second[b.end():] if b else second
    l=NORMAL_SUFFIX.search(first) or RADIAL_NORMAL_SUFFIX.search(first)
    r=NORMAL_SUFFIX.search(second) or RADIAL_NORMAL_SUFFIX.search(second)
    if (l.groups() if l else None)!=(r.groups() if r else None):
        return False
    first=first[:l.start()] if l else first
    second=second[:r.start()] if r else second
    def digest(s):
        n=normalize_math(s)
        exprs=[]
        for c in _split(n):
            parts=_REL.split(c)
            terms=[_expression(t) for t in parts]
            # The exact names remain part of each symbolic residual; permit
            # literal single-letter bounds without interpreting multi-letter
            # OCR fragments as parameters or conflating upper/lower case.
            if any(t.has(sp.zoo,sp.nan,sp.oo,-sp.oo) or any(not re.fullmatch(r'[A-Za-z]',str(v)) for v in t.free_symbols) for t in terms):
                raise ValueError("unexpected comparison symbols")
            for a,op,b in zip(terms,_REL.findall(c),terms[1:]):
                residual=sp.expand(a-b) if op not in (">",">=") else sp.expand(b-a)
                exprs.append((op in ("<",">"),op=="=",sp.factor(residual)))
        return exprs
    try:
        a,b=digest(first),digest(second)
        if len(a)!=len(b):return False
        for strict,eq,v in a:
            for i,(s2,e2,w) in enumerate(b):
                if strict!=s2 or eq!=e2:continue
                if v==0 and w==0:
                    b.pop(i);break
                if v==0 or w==0:continue
                ratio=sp.cancel(v/w)
                if not ratio.free_symbols and (ratio.is_nonzero is True if eq else ratio.is_positive is True):
                    b.pop(i);break
            else:return False
        return not b
    except (ValueError,GeometryError,TypeError,ArithmeticError):return False
