"""Strict text-to-geometry cases with explicit geometric certificates."""
from __future__ import annotations

import itertools
import math
import re

import sympy as sp

from .math_parser import XYZ, _expression, _split, normalize_math
from .spec import GeometryError, MissingParameterValues

x,y,z=XYZ
_MORE=r"(?:挖去|除去|去掉|剩余|之外|第一卦限|第一象限|公共部分|并集|差集|外侧|外部|另一部分|以及|或者|或由|分别)"
_SYMBOLS=set(XYZ)|{sp.Symbol(t,real=True) for t in ('a','b','h','H','k','r','R','t')}
_ALLOWED_NAMES={str(s) for s in _SYMBOLS}
_NEGATED=r"(?:不是|并非|没有|未被|不是由|不能|不包含|不经过|而非)"


def _out(value):
    return sp.sstr(value).replace("**","^")


def _math(source):
    source=re.sub(r"(?<![A-Za-z_])([abkhR])([xyztr])(?![A-Za-z_])",r"\1*\2",source)
    source=re.sub(r"(?<![A-Za-z_])(sin|cos|exp)\s+([txyz])\b",r"\1(\2)",source)
    e=_expression(normalize_math(source))
    if any(str(v) not in _ALLOWED_NAMES for v in e.free_symbols) or e.has(sp.zoo,sp.nan,sp.oo,-sp.oo):
        raise ValueError("unsupported variables or nonfinite expression")
    return e


def _comparison(s):
    s=normalize_math(s)
    groups=re.split(r"(<=|>=|<|>)",s)
    if len(groups)!=5:
        raise ValueError("expected two limits")
    a,op,b,oq,c=groups
    return _math(a),op,_math(b),oq,_math(c)


def explicit_text_conversion(text):
    """Return constraints and rationale, or abstain. Never drop an unseen restriction."""
    # No water leakage is the affirmative constraint of this physical
    # task, not a negation of its supplied geometry.
    if '无盖水桶' in text:
        if bucket:=_open_cylindrical_bucket_capacity(text.strip()):return bucket
    # No reconstructing silently when text contains multiple sub-questions.
    if len(re.findall(r"(?:^|[：:;；])\s*\(\s*[1-9]\d*\s*\)(?=\s*(?:由|∭|∮|∫|锥面|平面|曲面))",text))>1 or re.search(_NEGATED,text):
        return None
    s=text.strip()
    for converter in (_explicit_vertex_solid,_ordered_power_walls,_explicit_xy_sphere_half,_explicit_circle_half_motion,_derive_off_plane_rotational_enclosure,_rotated_named_meridian_domain,_bounded_homogeneous_quartic_in_octant,_first_octant_elliptic_axis_section,_curve_from_uniform_centroid_ratio,_arc_by_radius_and_central_angle,_optimal_sine_amplitude_path,_shared_variable_radius_domain,_radial_parabola_cone_closed_surface,_bounded_offset_line_in_plane,_symbolic_upper_semicircular_graph,_shifted_spherical_cylinder_intersection,_symbolic_semicircle_between_endpoints,_directed_coordinate_quadrant_circle,_named_rectangle_boundary,_directed_closed_path_scope,_parenthesized_directed_circle,_quadrant_semicircle_with_diameter,_explicit_spatial_helix_between_points,_finite_power_graph,_literal_closed_hemisphere_exterior,_enclosed_translated_cylinder_between_graphs,_saddle_inside_elliptic_cylinder_octant,_closed_axial_cylinder_with_named_planes,_fractional_power_cylindrical_patch,_general_even_power_cylindrical_patch,_ellipse_axial_endpoint_arc,_declared_quadrant_ellipse_arc,_declared_side_of_symbolic_cone,_closed_cone_from_principal_root,_bounded_parabolic_patch_in_plane_halfspace,_explicit_graph_height_and_normal,_single_radius_sphere_explicit_normal,_analytic_lemniscate_lobe,_named_positive_quadric_patch,_cylinder_between_crossing_graphs,_spherical_octant_rim,_start_finish_before_graph,_declared_symbolic_axial_segment,_tangent_to_axis_segment,_filled_triangle_from_vertices,_explicit_planar_circular_path,_concentric_spherical_annulus,_round_intersection_solid,_meridian_parabola_cap_solid,_stacked_parabolic_cylinder_solid,_oriented_octant_plane,_octahedral_shell,_conic_spherical_shell,_open_box_surface,_symbolic_box_face_shell,_rotated_lateral_segment,_radial_cone_cylinder_patch,_first_octant_cone_shell,_bounded_cone_shell,_parallel_cylinder_lateral,_symbolic_signed_cylinder_shell,_symbolic_half_lateral_cylinder,_explicit_radius_family_shell,_capped_elliptic_cylinder_surface,_cylinder_lateral_slice,_quadratic_graph_pair_shell,_coordinate_tetrahedron_surface,_explicit_solid_boundary,_declared_cartesian_set,_explicit_selected_sphere_cut,_literal_radius_family_ball,_plain_cartesian_domain,_declared_planar_halfspace,_declared_planar_inequality,_explicit_inequality_domain,_double_cone_and_cap,_symbolic_triangular_graph_solid,_signed_hemisphere_from_principal_graph,_explicit_hemisphere_shell_family,_positive_sphere_cone_closure,_rotated_line_segment_solid,_bounded_absolute_box_graph,_sphere_graph_solid,_box_surface,_explicit_closed_polyline,_explicit_open_polyline,_ordered_symbolic_segment,_axis_motion_segment,_explicit_short_segment,_segment,_oriented_diamond,_polynomial_loop,_first_quadrant_sector_boundary,_vertices_polygon_boundary,_coordinate_polygon_boundary,_box_plane_section,_qualified_viewed_intersection,_exact_viewed_round_intersection,_symbolic_plane_cut_round_family,_radial_single_cap_boundary,_axisymmetric_intersection,_sphere_plane_circle,_rotated_root_surface,_bounded_area_from_named_closed_conic,_planar_ellipse_interior,_declared_full_ellipse,_positive_logarithmic_spiral_inside_own_circle,_undirected_named_ellipse_for_choices,_ideal_spherical_shell_with_user_radius,_explicit_bounded_polar_curve,_polynomial_parameter_endpoints,_explicit_named_parametric_trace,_parametric_arc,_explicit_three_point_arc,_implicit_finite_parabola_arc,_directed_circle_arc_on_two_endpoints,_symbolic_circle_axis_endpoints,_named_radius_semicircle,_directed_half_circle_arc,_planar_graph_endpoints,_declared_planar_arc,_directed_superellipse,_directed_planar_conic,_sphere_top,_plane_inside_cylinder,_numeric_surface_band,_axis_cut_surface,_oriented_ellipsoid_patch,_half_cylinder_between_planes,_oriented_implicit_graph_patch,_directed_implicit_cone_patch,_declared_axial_graph_surface,_declared_surface,_declared_intersection,_explicit_axis_chain_task,_explicit_verbal_dimension_task,_canonical_dimension_solid,_round_solid):
        try:
            r=converter(s)
            if r:
                return r
        except (ValueError,TypeError,GeometryError,SyntaxError,ArithmeticError,sp.PolynomialError):
            continue
    return None



def _explicit_vertex_solid(s):
    """Recover exact support planes only for a fully declared convex solid."""
    n=normalize_math(s)
    number=r"[+-]?(?:[0-9]{1,6}(?:[.][0-9]{1,6})?|[.][0-9]{1,6})(?:\s*/\s*[1-9][0-9]{0,5})?"
    pt=rf"(?:[A-Z]\s*)?\(\s*({number})\s*,\s*({number})\s*,\s*({number})\s*\)"
    sep=r"\s*(?:[,，、]\s*(?:(?:和|与|及)\s*)?|(?:和|与|及)\s*)"
    body=rf"{pt}(?:{sep}{pt}){{3,7}}"
    kind=r"三[棱稜]锥台|三[棱稜]台|四面体|三[棱稜]锥|凸多面体"
    count=r"(?:(?P<count>[四五六七八4-8])\s*个\s*)?"
    named=r"(?:[ΩΩ]|空间区域|积分区域|区域|立体)"
    header=rf"(?:其中\s*)?(?:设\s*)?{named}\s*(?:是|为|:)\s*"
    intro=rf"(?:[0-9]{{1,3}}[-－–—][0-9]{{1,3}}\s*)?(?:【[^】]{{1,12}}】\s*)?(?:(?:试)?(?:计算|求)\s*[^。，,;；]{{1,180}}[,，]\s*)?"
    n=n.strip()
    if re.search(r"挖去|除去|去掉|外侧|外部|切去|边界曲面|全表面|表面积|投影|旋转|或者|并集|差集",n):
        return None
    forms=(
        rf"{intro}(?P<geometry>{header}由\s*{count}顶点\s*(?:分别(?:是|为)\s*)?(?P<points>{body})\s*(?:所)?(?:组成|构成)的\s*(?P<kind>{kind}))",
        rf"{intro}(?P<geometry>{header}(?:以\s*)?(?P<points>{body})\s*为\s*{count}顶点的\s*(?P<kind>{kind}))",
        rf"{intro}(?P<geometry>{header}(?P<kind>{kind})\s*[,，。]\s*(?:(?:它|该立体)的)?\s*{count}顶点\s*(?:分别\s*)?(?:为|是|:)\s*(?P<points>{body}))",
    )
    m=next((q for pattern in forms if (q:=re.fullmatch(pattern+r"\s*[。.]?\s*",n))),None)
    if not m:
        return None
    matches=list(re.finditer(pt,m['points']))
    labels=[q[0].split('(',1)[0].strip() for q in matches]
    if any(labels) and (not all(labels) or len(set(labels))!=len(labels)):
        return None
    points=tuple(tuple(sp.Rational(re.sub(r"\s+","",v)) for v in q.groups()) for q in matches)
    nv=len(points)
    typed_count=m['count']
    if typed_count and (int(typed_count) if typed_count.isdecimal() else '四五六七八'.index(typed_count)+4)!=nv:
        return None
    if len(set(points))!=nv:
        return None
    k=m['kind'].replace('稜','棱')
    if (k in ('三棱台','三棱锥台') and nv!=6) or (k in ('四面体','三棱锥') and nv!=4):
        return None
    def dot(a,b):
        return sum(i*j for i,j in zip(a,b))
    def diff(a,b):
        return tuple(i-j for i,j in zip(a,b))
    def cross(a,b):
        return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
    facets={}
    for a,b,c in itertools.combinations(points,3):
        w=cross(diff(b,a),diff(c,a))
        if not any(w):
            continue
        rhs=dot(w,a)
        side=[dot(w,p)-rhs for p in points]
        if not any(side) or min(side)<0<max(side):
            continue
        # Encode each inward halfspace as axial expression <= constant.
        scale=next(abs(t) for t in w if t) * (-1 if max(side)>0 else 1)
        plane=tuple(v/scale for v in (*w,rhs))
        facets[plane]=frozenset(i for i,value in enumerate(side) if not value)
    if len(facets)<4:
        return None
    for i in range(nv):
        normals=[w[:3] for w,indices in facets.items() if i in indices]
        if not any(dot(a,cross(b,c)) for a,b,c in itertools.combinations(normals,3)):
            return None  # Every named point must be a genuine extreme vertex.
    if k in ('三棱台','三棱锥台'):
        # For a genuine triangular frustum the two disjoint triangular bases
        # are parallel; three lateral faces are quadrilaterals.
        if sorted(map(len,facets.values()))!=[3,3,4,4,4]:
            return None
        (a,ai),(b,bi)=[(w,inds) for w,inds in facets.items() if len(inds)==3]
        if ai&bi or any(cross(a[:3],b[:3])):
            return None
        def area_vector(ids):
            p,q,r=[points[i] for i in sorted(ids)]
            return cross(diff(q,p),diff(r,p))
        u,v=map(area_vector,(ai,bi))
        if dot(u,u)==dot(v,v):
            return None  # Parallel equal triangular faces indicate a prism, not a frustum.
    planes=sorted(facets)
    clauses=[f"{_out(dot(w[:3],XYZ))} <= {_out(w[3])}" for w in planes]
    return "; ".join(clauses),"根据题面列出的全部顶点求支撑平面，并取包含全部顶点的一侧；被积函数不参与确定边界。",m["geometry"]


def _ordered_power_walls(s):
    """Two positively ordered power-law wall pairs, capped at a positive height."""
    n=normalize_math(s).replace('α','alpha').replace('β','beta')
    n=re.sub(r"\\(alpha|beta)\b",r"\1",n)
    if re.search(r"外侧|外部|除去|挖去|去掉|投影|旋转|边界曲面|全表面|分别|或者|并集|差集",n):
        return None
    found=re.search(r"(?:其中\s*)?(?:设\s*)?(?:[ΩΩD]|闭区域|空间区域|立体)\s*(?:是|为)?\s*由\s*(?P<body>[^。；;]{12,400}?)\s*(?:所)?围成(?:的(?:闭)?(?:区域|立体))?\s*[。.]?$",n)
    if not found:return None
    scope=found['body']
    atom=r"(?:alpha|beta|[a-hHkKmMnNpPqRr])"
    planes=r"(?:曲面|柱面|平面|抛物柱面)?"
    parts=[]
    def finish_word(t):
        s=t.strip().strip(" ,，、;；")
        return re.sub(r"^(?:及|和|与|以及)\s*","",s)
    # Split only outside guarding parentheses.
    depth=0
    start=0
    for i,c in enumerate(scope):
        if c=='(':depth+=1
        elif c==')':
            depth-=1
            if depth<0:return None
        elif depth==0 and c in ',，、和与及':
            if token:=finish_word(scope[start:i]):parts.append(token)
            start=i+1
    if depth:return None
    if token:=finish_word(scope[start:]):parts.append(token)
    if len(parts)!=5:return None
    common_axis=None
    guards=[]
    wallpairs={}
    cap=None
    for part in parts:
        rm=re.fullmatch(planes+r"\s*([xyz])\s*=\s*(("+atom+r")\s*\*?\s*([xyz])(?:\s*\*\*\s*([12]))?|("+atom+r"))\s*((?:\([^()]+\)\s*)*)",part)
        if not rm:return None
        height,label,axis,power,caplabel,tail=rm.group(1,3,4,5,6,7)
        if common_axis is None:common_axis=height
        if height!=common_axis or axis==height:return None
        if caplabel is not None:
            if cap is not None:return None
            cap=caplabel
        else:
            wallpairs.setdefault((axis,int(power or 1)),[]).append(label)
        for guard in re.findall(r"\(([^()]+)\)",tail):
            guards.extend(re.split(r"[,，、]",guard))
    if len(wallpairs)!=2 or len({v for v,_ in wallpairs})!=2 or any(len(set(a))!=2 for a in wallpairs.values()) or cap is None:
        return None
    clean=[re.sub(r"\s+","",v) for v in guards]
    used=set()
    if cap+">0" in clean:used.add(cap+">0")
    elif "0<"+cap in clean:used.add("0<"+cap)
    else:return None
    conditions=[]
    for (axis,power),pair in wallpairs.items():
        choose=None
        for a,b in (pair,pair[::-1]):
            key=f"0<{a}<{b}"
            if key in clean:
                choose=(a,b);used.add(key);break
        if choose is None:return None
        a,b=choose
        if power==2:
            guard=f"{axis}>=0"
            if guard not in clean and f"0<={axis}" not in clean:return None
            conditions.append(guard)
            used.add(guard if guard in clean else f"0<={axis}")
        power_text=f"{axis}^2" if power==2 else axis
        conditions.append(f"{a}*{power_text} <= {common_axis} <= {b}*{power_text}")
    if set(clean)!=used or len(clean)!=len(used):return None
    conditions.append(f"0 <= {common_axis} <= {cap}")
    # Numeric positivity and ordering conditions are carried into the editor.
    conditions.extend(v for v in clean if not any(v==f"{axis}>=0" or v==f"0<={axis}" for axis,power in wallpairs if power==2))
    return "; ".join(conditions),"按系数的明示大小为每一对边界定向；每个高度取得有界截面，参数需核对。α、β分别写为 alpha、beta。",found[0]


def _explicit_xy_sphere_half(s):
    """Clip a certified spherical equation by the literal xy plane, not a cap."""
    n=normalize_math(s)
    m=re.fullmatch(r"\s*(?:其中\s*)?[SΣ]\s*(?:是|为|:)\s*球面\s*"
         r"([xyz0-9.^+*/() -]{7,95})\s*=\s*([0-9.a-z^*+() -]{1,25})\s*"
         r"在\s*x[Oo]?y\s*(?:平)?面\s*([上下])方的部分\s*[,;。]\s*"
         r"取\s*([上下])半球面(?:的)?\s*([外内])侧\s*[。.]?\s*",n)
    if not m or m[3]!=m[4]:return None
    l,r=_math(m[1]),_math(m[2])
    if l!=x*x+y*y+z*z:return None
    guard=""
    if r.is_number:
        if r.is_positive is not True:return None
    elif r.is_Pow and r.base.is_Symbol and r.exp==2:
        guard=f"; {r.base}^2 > 0"
    else:return None
    return (f"x^2+y^2+z^2 = {_out(r)}; z {'>=' if m[3]=='上' else '<='} 0; 法向:{m[5]}"+guard,
        "按题面指定的 xy 平面裁球面并保留法向；不把切面加成盖。",s)


def _explicit_circle_half_motion(s):
    """Preserve the named half and traversal of an exact origin-centered circle."""
    n=normalize_math(s)
    m=re.fullmatch(r"\s*(?:质点|物体)?\s*沿(?:着)?圆周\s*([xy0-9.^+*/() -]{5,60})\s*"
         r"=\s*([A-Za-z0-9.^*+() -]{1,25})\s*的\s*([上下左右])半圆(?:弧|周)?\s*"
         r"[,;]?\s*(?:按|以)\s*(逆时针|顺时针)(?:方向)?(?:运动|移动|绕行|走过|前进|行进)\s*[。.]?\s*",n)
    if not m:return None
    a,b=_math(m[1]),_math(m[2])
    if a!=x*x+y*y:return None
    guard=""
    if b.is_number:
        if b.is_positive is not True:return None
    elif b.is_Pow and b.base.is_Symbol and b.exp==2:
        guard=f"; {b.base}^2 > 0"
    else:return None
    r=sp.sqrt(b); start={'上':0,'下':sp.pi,'左':sp.pi/2,'右':-sp.pi/2}[m[3]]
    t=sp.Symbol('t',real=True)
    phi=start+t if m[4]=='逆时针' else start+sp.pi-t
    return (f"x = {_out(r*sp.cos(phi))}; y = {_out(r*sp.sin(phi))}; z = 0; 0 <= t <= pi"+guard,
        "只提取指定的半圆弧，按题面给定的方向走到另一端；不补直径。",s)

def _start_finish_before_graph(s):
    """Normalize start/finish-first prose and reuse certified finite graph logic."""
    if re.search(r"空间|投影|且满足|另外|主值以外|绕|半圆外|另取",s):return None
    point=r"(?:(?:点\s*)?[A-Z]?\s*\(([^,()]{1,30}),\s*([^,()]{1,30})\)|(原点))"
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:从|自|由)\s*"+point+r"\s*(?:到|至)\s*"+point+
                r"\s*(?:的|之间的)\s*(圆弧|抛物线|曲线)\s*([^;；。,，=]{1,20}\s*=\s*[^;；。,，]{2,90})\s*[。.]?$",s)
    if not q:return None
    a,b=(0,0) if q[3] else q.group(1,2)
    c,d=(0,0) if q[6] else q.group(4,5)
    result=_planar_graph_endpoints(f"L为从点({a},{b})沿{q[7]}{normalize_math(q[8])}到点({c},{d})")
    if result:return result[0],result[1],q[0]


def _declared_symbolic_axial_segment(s):
    """A declared planar coordinate-axis segment with ordered scalar endpoints."""
    if re.search(r"任意|路径无关|投影|空间|绕|截去|部分|以及|另一",s):return None
    p=r"(?:点\s*)?(?:[A-Z]\s*)?\(\s*([A-Za-z0-9.+\-]+)\s*,\s*([A-Za-z0-9.+\-]+)\s*\)"
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:在\s*)?xOy\s*(?:平)?面内\s*([xy])\s*轴上\s*(?:从|自|由)\s*"+p+
                r"\s*(?:到|至)\s*"+p+r"\s*的(?:一段)?直线(?:段)?(?=[。.,，;；]|$)",s)
    if not q:return None
    axis=0 if q[1]=='x' else 1
    p0,p1=[_expression(v) for v in q.group(2,3)],[_expression(v) for v in q.group(4,5)]
    if (p0[1-axis],p1[1-axis])!=(0,0):return None
    a,b=p0[axis],p1[axis]; params=a.free_symbols|b.free_symbols
    if not params or a==b or any(not re.fullmatch(r'[a-zA-Z]',str(p)) or str(p) in 'xyzuvt' for p in params):return None
    t=sp.Symbol('t',real=True);coord=sp.expand(a+t*(b-a));other='y' if axis==0 else 'x'
    return f"{q[1]} = {_out(coord)}; {other} = 0; z = 0; 0 <= t <= 1; ({_out(b-a)})^2 > 0",\
        "依次保留起点和终点，轴向标明为一条线；端点参数由用户填写。",q[0]


def _spherical_octant_rim(s):
    """Three quarter great-circle arcs form the entire rim of an octant."""
    if re.search(r"投影|旋转|顺时针|逆时针|外侧|内侧|另外|半径方向|定向|截去|正向|负向",s):return None
    q=re.search(r"八分之一球面\s*([^=,;；。]{3,100})\s*=\s*([^=,;；。]{1,60})\s*[,，]\s*"
                r"([xyz]\s*(?:>=|<=|≥|≤)\s*0\s*[,，、]\s*[xyz]\s*(?:>=|<=|≥|≤)\s*0\s*[,，、]\s*[xyz]\s*(?:>=|<=|≥|≤)\s*0)"
                r"\s*的(?:整个)?边界曲线(?=\s*(?:的质心|的长度|的弧长|的质量|[。.]?$))",s)
    if not q:return None
    left,right=map(normalize_math,q.group(1,2))
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",n) for n in (left,right)):return None
    if sp.expand(_math(left)-x*x-y*y-z*z)!=0:return None
    r2=_expression(right); params=set(r2.free_symbols)
    guard=''
    if params:
        if len(params)!=1:return None
        rad=next(iter(params))
        if not re.fullmatch(r'[a-zA-Z]',str(rad)) or str(rad) in 'xyzuvt':return None
        test=sp.simplify(r2/rad**2)
        if test.free_symbols or test.is_positive is not True:return None
        guard=f"; {rad}^2 > 0"
    elif r2.is_positive is not True:return None
    signs={k:(1 if side=='>=' else -1) for k,side in re.findall(r'([xyz])\s*([<>]=)\s*0',normalize_math(q[3]))}
    if set(signs)!={'x','y','z'}:return None
    t=sp.Symbol('t',real=True);u=sp.pi/2; scale=sp.sqrt(r2)
    v=[(sp.Abs(t-i*u)-sp.Abs(t-(i+1)*u)+u)/2 for i in range(3)]
    w=[sp.cos(v[0])+sp.sin(v[2]),sp.sin(v[0])+sp.cos(v[1])-1,sp.sin(v[1])+sp.cos(v[2])-1]
    return ('; '.join([f"{k} = {_out(signs[k]*scale*e)}" for k,e in zip('xyz',w)])+
            "; 0 <= t <= 3*pi/2"+guard,
            "边界是三条相连的四分之一大圆弧，不把八分之一球面填满。",q[0])


def _named_positive_quadric_patch(s):
    """Scoped explicit spherical/elliptic shell, independent of integral prose."""
    if re.search(r"投影|被柱|被平面|被锥|所截|所割|另一区域|挖去|所围|交线|轨迹|旋转而成|之间的|外部",s):return None
    atom=r"[a-zA-Z0-9.^²+*/()\s\-]"
    named=r"(?:曲面\s*)?[ΣS]\s*(?:(?:为|是|取)\s*|:)\s*(?:椭球面|球面|曲面)?"
    m=re.search(r"(?:"+named+r"|(?:均匀)?(?:上|下)?半球壳\s*)("+atom+r"{1,115}?)\s*=\s*("+atom+r"{1,115}?)"
                r"\s*(?:(?:\(\s*([xyz]\s*(?:<=|>=|<|>|≤|≥)\s*0)\s*\))\s*)?"
                r"\s*(?:的(外|内)侧)?\s*(?=上的点|对于[xyz]轴|[。.,，;；]|$)",s)
    if not m:return None
    left,right=map(normalize_math,m.group(1,2))
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",part) for part in (left,right)):return None
    e=sp.expand(_expression(left)-_expression(right))
    p=sp.Poly(e,*XYZ)
    if p.total_degree()!=2 or e.free_symbols.intersection(XYZ)!=set(XYZ):return None
    params=e.free_symbols-set(XYZ)
    if any(not re.fullmatch(r'[a-zA-Z]',str(k)) or str(k) in 'xyzuvt' for k in params):return None
    nz={k:sp.Symbol(str(k),real=True,nonzero=True) for k in params}
    terms=[p.coeff_monomial(u*u) for u in XYZ]
    if all(k.subs(nz).is_negative is True for k in terms):
        e=-e;terms=[-k for k in terms]
    if any(k.subs(nz).is_positive is not True for k in terms):return None
    residual=sp.expand(e-sum(k*u*u for k,u in zip(terms,XYZ)))
    if sp.Poly(residual,*XYZ).total_degree()>1:return None
    center={u:-residual.coeff(u)/2/k for u,k in zip(XYZ,terms)}
    if (-e.subs(center,simultaneous=True)).subs(nz).is_positive is not True:return None
    body_before=s[:m.start()]
    body_after=s[m.end():]
    if re.search(r"(?:且|并且|另取|还需|但)\s*[xyz]\s*(?:[<>=≤≥])|上下两部分",body_after):return None
    if '半球壳' in m[0] and not m[3]:return None
    if not m[4] and re.match(r"\s*(?:[,，])?\s*(?:[上下外内]侧|正反两侧|被|在[xyz]轴)",body_after):return None
    if re.search(r"并集|差集|只取|另一",body_before):return None
    clauses=[_out(e)+" = 0"]
    if m[3]:clauses.append(normalize_math(m[3]))
    clauses.extend(f'{k}^2 > 0' for k in sorted(params,key=str))
    normal=m[4]
    label=re.search(r'[ΣS]\s*(?:为|是|取|:)',m[0])
    if label:
        name=label[0][0]
        flags=set(re.findall(r"(?:为|是)\s*(?:曲面)?\s*"+name+r"\s*的\s*(?:单位)?([外内])法线(?:向量)?",body_after))
        if len(flags)>1 or (normal and flags and normal not in flags):return None
        if not normal and flags:normal=next(iter(flags))
    if normal:clauses.append("法向:"+normal)
    return '; '.join(clauses),"按明示的球面或椭球面建曲面，保留已有截取与法向，不将被积函数或求切平面的描述当成约束。",m[0]


def _cylinder_between_crossing_graphs(s):
    """Clip a centered elliptic cylinder to graphs that change vertical order."""
    if re.search(r"去掉|挖去|投影|以及|此外|另外|第一卦限|上半|内侧|外侧|下侧|上侧|所围|整个边界",s):return None
    ch=r"[a-zA-Z0-9.^²+*/()\s\-]"
    m=re.search(r"(?:求|Σ\s*(?:为|是)\s*)柱面\s*("+ch+r"{3,90})\s*=\s*("+ch+r"{1,60}?)\s*在\s*"
                r"平面\s*([xyz])\s*=\s*("+ch+r"{1,40}?)\s*(?:和|与|及)\s*(?:马鞍面|曲面)\s*([xyz])\s*=\s*("+ch+r"{2,75}?)"
                r"\s*之间(?:的)?部分(?:的(?:面积|曲面积分))?\s*[。.]?$",s)
    if not m or m[3]!=m[5]:return None
    raw=[normalize_math(m[i]).strip() for i in (1,2,4,6)]
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",s) for s in raw):return None
    ax=next(v for v in XYZ if str(v)==m[3]);u,v=[i for i in XYZ if i!=ax]
    left,right,h,g=[_expression(item) for item in raw]
    q=sp.expand(left-right); k=q.coeff(u,2)
    if h.free_symbols or g.free_symbols!={u,v} or k.is_nonzero is not True or k.free_symbols:return None
    weight=sp.simplify(q.coeff(v,2)/k)
    if weight.free_symbols or weight.is_positive is not True:return None
    constant=sp.expand(q/k-u*u-weight*v*v)
    if constant.free_symbols or (-constant).is_positive is not True:return None
    hur=sp.expand(g-h)
    if hur!=sp.expand(hur.coeff(u,1).coeff(v,1)*u*v):return None
    if weight!=1:
        # Rotate the parameterization inside the explicit coordinate plane.
        # Each fiber has both bounding heights, even where their order flips.
        t,w=sp.symbols("u v",real=True)
        angular={u:sp.sqrt(-constant)*sp.cos(t),v:sp.sqrt(-constant/weight)*sp.sin(t)}
        height=sp.expand(h+(g-h).subs(angular,simultaneous=True)*w)
        xyz={**angular,ax:height}
        formula="; ".join([f"{a0} = {_out(xyz[a0])}" for a0 in XYZ]+["0 <= u <= 2*pi","0 <= v <= 1"])
        return formula,"保留椭圆的两个不同半轴；逐条柱面母线在两个给定高度间取点，不补盖。",m[0]
    tip=sp.simplify((-constant)*sp.Abs(hur.coeff(u,1).coeff(v,1))/2)
    shell=_out(u*u+v*v)+" = "+_out(-constant)
    return (f"{shell}; {_out(h-tip)} <= {ax} <= {_out(h+tip)}; Min({_out(h)},{_out(g)}) <= {ax} <= Max({_out(h)},{_out(g)})",
            "两张界面的高低随象限变化；逐点取较低和较高的值，只建柱面片，不补盖。",m[0])


def _analytic_lemniscate_lobe(s):
    """Rational trigonometric chart closes the chosen lobe at its true cusp."""
    if re.search(r"旋转|绕行|顺时针|逆时针|投影|去掉|挖去|上面|下面|且满足",s):return None
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*双纽线\s*[ρr]\s*(?:²|\^\s*2)\s*=\s*"
                r"([A-Za-z](?:²|\^\s*2)|[0-9]+(?:\.[0-9]+)?)\s*(?:\*)?\s*cos\s*\(?\s*2\s*[θϑ]\s*\)?"
                r"\s*(?:的)?([左右])(?:面|边|侧)(?:的)?一瓣\s*[。.]?$",s)
    if not q:return None
    if not re.search(r"\bds\b|弧长|长度|质心|对弧长",s[:q.start()]):return None
    scale=_expression(normalize_math(q[1]))
    params=scale.free_symbols;guard=''
    if params:
        p=next(iter(params))
        if str(p) in 'xyzuvt' or scale!=p*p:return None
        guard=f"; {p}^2 > 0"
    elif scale.is_positive is not True:return None
    t=sp.Symbol('t',real=True);r=sp.sqrt(scale)
    x0= (1 if q[2]=='右' else -1)*r*sp.cos(t)/(1+sp.sin(t)**2)
    y0=x0*sp.sin(t)
    return (f"x = {_out(x0)}; y = {_out(y0)}; z = 0; -pi/2 <= t <= pi/2"+guard,
            "只走题面指定的一瓣；用光滑参数式精确保留原点并避免直接计算根号端点。",q[0])


def _declared_side_of_symbolic_cone(s):
    """A selected cone nappe bounded by a proven signed symbolic height."""
    if re.search(r"整个表面|整个边界|所围|立体|外侧|内侧|另有|挖去|截去|投影|卦限",s):return None
    m=re.search(r"[ΣS]\s*(?:是|为|取|:)\s*(?:圆)?锥面\s*([^=,;；。]{3,100})\s*=\s*([^=,;；。]{1,100}?)\s*"
                r"介于(?:平面)?\s*z\s*=\s*(0|[a-zA-Z])\s*(?:和|及|与)\s*(?:平面)?\s*z\s*=\s*(0|[a-zA-Z])"
                r"\s*\(\s*([a-zA-Z])\s*(<|>)\s*0\s*\)\s*之间(?:的)?部分的([上下])侧"
                r"(?=\s*\(\s*图|\s*[。.,，;；]|$)",s)
    if not m or set(m.group(3,4))!={'0',m[5]} or m[5] in 'xyzuvt':return None
    if re.search(r"另外|且\s*[xyz]\s*[=<>]|额外|还需",s[m.end():]):return None
    left,right=map(normalize_math,m.group(1,2))
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",j) for j in (left,right)):return None
    q=sp.expand(_math(left)-_math(right))
    scale=-q.coeff(z,2)
    if scale.is_nonzero is not True or scale.free_symbols:return None
    f=sp.expand(q/scale+z*z)
    a,b=f.coeff(x,2),f.coeff(y,2)
    if a.is_positive is not True or b.is_positive is not True or f!=a*x*x+b*y*y or f.free_symbols!={x,y}:return None
    high=m[6]=='>'
    lo,hi=('0',m[5]) if high else (m[5],'0')
    root=sp.sqrt(f)*(1 if high else -1)
    return (f"z = {_out(root)}; {lo} <= z <= {hi}; {m[5]} {m[6]} 0; 法向:z"+("+" if m[7]=='上' else "-"),
            "用平面的已知相对位置选一支，保留指定法向，不把端面添加到锥面上。",m[0])


def _fractional_power_cylindrical_patch(s):
    """An even fractional power is real on signed axes, unlike x²/3."""
    if re.search(r"全表面|补上|另一|挖去|仅取|象限|投影|交线|或",s):return None
    q=normalize_math(s)
    u,v,w=[sp.Symbol(c,real=True) for c in "uvw"]
    # Strictly require the exponent token itself to cover the fraction.
    term=r"(?:Abs\(([xyz])\)|([xyz]))\s*\*\*\s*\(\s*2\s*/\s*([357])\s*\)"
    level=r"([xyz])\s*=\s*([^,，、;；。]{1,70}?)"
    m=re.search(r"(?:圆)?柱面\s*"+term+r"\s*\+\s*"+term+r"\s*=\s*"
                r"([^,，、;；。]{1,45}?)\s*(?:在|介于)\s*(?:平面|曲面)?\s*"
                +level+r"\s*(?:和|及|与|[,，、])\s*(?:平面|曲面|马鞍面)?\s*"
                +level+r"\s*(?:之间|间)(?:的)?(?:曲面)?部分(?:的面积)?\s*[。.]?$",q)
    if not m:return None
    ax,ay=m[1] or m[2],m[4] or m[5]
    if ax==ay or m[3]!=m[6] or m[8]!=m[10] or m[8] in (ax,ay):return None
    a,b,h=[next(z0 for z0 in XYZ if str(z0)==n) for n in (ax,ay,m[8])]
    size,p0,p1=map(_math,m.group(7,9,11))
    if size.free_symbols or size.is_positive is not True or (p0.free_symbols|p1.free_symbols)-{a,b}:return None
    if _degree(p0,a,b)>2 or _degree(p1,a,b)>2 or p0==p1:return None
    power=int(m[3]); r=size**sp.Rational(power,2)
    trans={a:r*sp.cos(u)**power,b:r*sp.sin(u)**power}
    trans[h]=(p0+(p1-p0)*v).subs(trans,simultaneous=True)
    formula="; ".join([f"{axis} = {_out(trans[axis])}" for axis in XYZ]+["0 <= u <= 2*pi","0 <= v <= 1"])
    return formula,"保留两个分数指数的根式含义，参数沿柱面整圈走行；每条母线只取两界面之间，不加盖。"


def _general_even_power_cylindrical_patch(s):
    """Exact signed-coordinate chart for fully scoped even/odd powers."""
    if not re.match(r"^\s*(?:求|计算)(?:圆)?柱面",s) or re.search(r"另一|全表面|补上|挖去|仅取|象限|投影|交线|或",s):
        return None
    q=normalize_math(s)
    term=r"([xyz])\s*\*\*\s*\(\s*([2468])\s*/\s*([13579])\s*\)"
    level=r"([xyz])\s*=\s*([^,，、;；。]{1,70}?)"
    m=re.fullmatch(r"\s*(?:求|计算)(?:圆)?柱面\s*"+term+r"\s*\+\s*"+term+r"\s*=\s*"
                r"([^,，、;；。]{1,45}?)\s*(?:在|介于)\s*(?:平面|曲面)?\s*"
                +level+r"\s*(?:和|及|与|[,，、])\s*(?:平面|曲面|马鞍面)?\s*"
                +level+r"\s*(?:之间|间)(?:的)?(?:曲面)?部分的面积\s*[。.]?\s*",q)
    if not m or (m[2],m[3],m[5],m[6])==("2","3","2","3"):return None
    if len({m[1],m[4],m[8]})!=3 or m[8]!=m[10]:return None
    syms={str(v):v for v in XYZ}
    a,b,h=[syms[k] for k in [m[1],m[4],m[8]]]
    size,p0,p1=map(_math,m.group(7,9,11))
    if size.free_symbols or size.is_positive is not True or (p0.free_symbols|p1.free_symbols)-{a,b}:return None
    if _degree(p0,a,b)>2 or _degree(p1,a,b)>2 or p0==p1:return None
    p_a,p_b=sp.Rational(m[3],m[2]),sp.Rational(m[6],m[5])
    if min(p_a,p_b)<sp.Rational(1,2):return None # no inverse-abs factor at an axis
    u,v=[sp.Symbol(x,real=True) for x in "uv"]
    def axis_exponent(f,p):
        return size**p*f*sp.Abs(f)**(2*p-1)
    trans={a:axis_exponent(sp.cos(u),p_a),b:axis_exponent(sp.sin(u),p_b)}
    trans[h]=(p0+(p1-p0)*v).subs(trans,simultaneous=True)
    result="; ".join([f"{axis} = {_out(trans[axis])}" for axis in XYZ]+["0 <= u <= 2*pi","0 <= v <= 1"])
    return result,"分别保留两个偶分子、奇分母的真实指数；保留柱面的正负坐标分支，只取两界面之间，不加盖。",m[0]


def _ellipse_axial_endpoint_arc(s):
    """An ellipse path between literal axis endpoints with a stated sense."""
    if re.search(r"投影|三维|空间|绕|转一周|平移|第一象限|其他|另外|只取",s):return None
    m=re.search(r"从点\s*[A-Z]\s*\(\s*([A-Za-z])\s*,\s*0\s*\)\s*沿椭圆\s*"
                r"([^=,;；。]{5,100})\s*=\s*([^=,;；。]{1,42}?)\s*(?:按|沿|以)\s*(逆时针|顺时针)(?:方向)?"
                r"\s*(?:移动|运动|走|行)?到点\s*[A-Z]\s*\(\s*0\s*,\s*([A-Za-z])\s*\)(?=[。.,，;；]|$)",s)
    if not m or any(v in 'xyzuvt' for v in m.group(1,5)) or m[1]==m[5]:return None
    l,r=map(normalize_math,m.group(2,3))
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",v) for v in (l,r)):return None
    a,b=[sp.Symbol(v,real=True) for v in m.group(1,5)]
    f=sp.expand(_expression(l)-_expression(r))
    if sp.simplify(f-(x*x/a**2+y*y/b**2-1))!=0:return None
    way=1 if m[4]=='逆时针' else -1
    t=sp.Symbol("t",real=True)
    phi=sp.pi/2*(2-way*a*b/(sp.Abs(a)*sp.Abs(b)))
    return (f"x = {_out(a*sp.cos(t))}; y = {_out(way*a*sp.Abs(b)/sp.Abs(a)*sp.sin(t))}; z = 0; 0 <= t <= {_out(phi)}; {a}^2 > 0; {b}^2 > 0",
            "从标明的起点出发；依据坐标符号与给定走向选短弧或长弧，不擅自假设半轴参数为正。",m[0])


def _declared_quadrant_ellipse_arc(s):
    """Literal coordinate-side restrictions pick exactly one ellipse branch."""
    if re.search(r"投影|交线|空间|旋转|并集|另外|两段|只取原点",s):return None
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:椭圆|圆周)?\s*([^,;；。=]{3,85})"
                r"\s*=\s*([^,;；。=]{1,75})\s*[,，、]\s*"
                r"([xy]\s*(?:>=|<=|≥|≤)\s*0)\s*[,，、]\s*([xy]\s*(?:>=|<=|≥|≤)\s*0)\s*[。.]?$",s)
    if not m:return None
    before=s[:m.start()]
    if not (re.search(r"\bds\b|弧长|曲线长度",before)
            or re.search(r"[∫∮][^∫∮。]{1,65}ds\s*[,，。;\s]*(?:其中)?\s*$",before)):return None
    l,r=map(normalize_math,m.group(1,2))
    if any(re.search(r"\)\s*[2-9]|[xy]\s*[2-9]",q) for q in (l,r)):return None
    f=sp.expand(_expression(l)-_expression(r));weights=[f.coeff(k,2) for k in (x,y)]
    if any(c==0 for c in weights):return None
    c=sp.simplify(sum(w*k*k for w,k in zip(weights,(x,y)))-f)
    if c.free_symbols&set(XYZ):return None
    pars=f.free_symbols-set(XYZ)
    if any(not re.fullmatch(r'[a-zA-Z]',str(p)) or str(p) in 'xyzuvt' for p in pars):return None
    nz={p:sp.Symbol(str(p),real=True,nonzero=True) for p in pars}
    values=[sp.simplify(c/w) for w in weights]
    for w in values:
        if w.subs(nz).is_positive is not True:return None
    side={}
    for guard in m.group(3,4):
        norm=normalize_math(guard).replace(' ','')
        side[norm[0]]=1 if norm[1]=='>' else -1
    if set(side)!={'x','y'}:return None
    t=sp.Symbol('t',real=True)
    guards=''.join(f'; {p}^2 > 0' for p in sorted(pars,key=str))
    return (f"x = {_out(side['x']*sp.sqrt(values[0])*sp.cos(t))}; y = {_out(side['y']*sp.sqrt(values[1])*sp.sin(t))}; z = 0; 0 <= t <= pi/2"+guards,
            "保留两个坐标限制所确定的一段椭圆弧，不把它延伸成整个椭圆或填充区域。",m[0])


def _closed_axial_cylinder_with_named_planes(s):
    """Build the true cylinder shell including its two explicitly named caps."""
    if re.search(r"除去|挖去|不含|不计|去掉|内侧|部分外侧|另有|投影|拔去|开口",s):return None
    m=re.search(r"[ΣS]\s*(?:是|为|:)\s*(?:界于|介于|位于)\s*(?:平面\s*)?([xyz])\s*=\s*([+\-]?\d+(?:\.\d+)?)"
                r"\s*(?:和|与|及)\s*(?:平面\s*)?\1\s*=\s*([+\-]?\d+(?:\.\d+)?)\s*之间的圆柱体"
                r"\s*(.{3,120}?)\s*的(?:整个|全部|全部的)表面(?:的)?外侧\s*[。.]?$",s,re.S)
    if not m:return None
    aa,bb=map(_math,m.group(2,3));axis=next(a for a in XYZ if str(a)==m[1])
    if aa.is_real is not True or bb.is_real is not True or aa==bb:return None
    low,high=sorted((aa,bb),key=float)
    if (high-low).is_positive is not True:return None
    expr=normalize_math(m[4])
    if re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",expr):return None
    parts=expr.split("<=")
    if len(parts)!=2:return None
    l,r=map(_expression,parts)
    transverse=set(XYZ)-{axis}; residue=sp.expand(l-r)
    if residue.free_symbols & set(XYZ)!=transverse or r.is_positive is not True or r.free_symbols:return None
    if sp.expand(l-sum(v*v for v in transverse))!=0:return None
    return ("边界曲面: "+f"{_out(l)} <= {_out(r)}; {_out(low)} <= {axis} <= {_out(high)}",
            "“整个表面”包括两端真的截面和柱壁；不会误当成无盖柱壁。",m[0])



def _enclosed_translated_cylinder_between_graphs(s):
    """Certify a single solid bounded by a translated elliptic cylinder and two graphs."""
    if re.search(r"表面|法向|上侧|下侧|除去|挖去|投影|另外|另一|或|分别|象限|卦限", s):
        return None
    # Read only an explicitly enclosed boundary list, never the integrand or a
    # density formula. The list must contain exactly one cylinder and two roofs.
    found=re.search(r"由\s*([^。;；]{15,386}?)\s*(?:所)?围成(?:的)?"
                    r"(?:空间闭区域|空间区域|闭区域|空间立体|区域|立体|体积)"
                    r"(?:[。.]?\s*$|[,，]\s*(?:求|计算)[^。]*[。.]?\s*$)",s)
    if not found:
        return None
    parts=re.split(r"\s*(?:[,，、](?:\s*(?:以及|及|与|和))?|以及|及|与|和)\s*",found[1].strip())
    if len(parts)!=3:
        return None
    named=[]
    for raw in parts:
        token=re.fullmatch(r"\s*(圆柱面|椭圆柱面|柱面|旋转抛物面|椭圆抛物面|双曲抛物面|抛物面|曲面|平面)?\s*(.*?)\s*",raw,re.S)
        name,formula=token.groups()
        formula=normalize_math(formula)
        if (formula.count("=")!=1 or re.search(r"[<>;,\u3400-\u9fff]|(?:\)|[xyz])\s*[23456789](?![\d.])",formula)
                or not re.fullmatch(r"[\d xyz.*+/\-()=]+",formula)):
            return None
        left,right=formula.split("=")
        # Reject hidden denominators or holes before polynomial simplification.
        if re.search(r"/\s*(?:[xyz]|\([^)]*[xyz])",formula):
            return None
        if re.search(r"\*\*\s*(?![012](?![\d.])|\(\s*[012]\s*\))",formula):
            return None
        denominators=[]
        field=sp.expand(_expression(left,denominators=denominators)-_expression(right,denominators=denominators))
        if any(d.free_symbols or d.is_zero is not False for d in denominators):
            return None
        if not field.free_symbols or field.free_symbols-set(XYZ):
            return None
        if name=="平面" and _degree(field,*XYZ)!=1:
            return None
        if name in ("旋转抛物面","椭圆抛物面","双曲抛物面","抛物面") and _degree(field,*XYZ)!=2:
            return None
        named.append((name or "",field))
    cylinders=[f for name,f in named if name.endswith("柱面")]
    if len(cylinders)!=1:
        return None
    foot=cylinders[0]
    graphs=[f for name,f in named if not name.endswith("柱面")]
    if _degree(foot,*XYZ)!=2 or len(foot.free_symbols)!=2:
        return None
    a,b=sorted(foot.free_symbols,key=str)
    height=next(w for w in XYZ if w not in (a,b))
    axes=(a,b)
    origin={a:0,b:0}
    Q=sp.hessian(foot,axes)/2
    if Q[0,0].is_negative is True and Q.det().is_positive is True:
        foot,Q=-foot,-Q
    if Q[0,0].is_positive is not True or Q.det().is_positive is not True:
        return None
    center=-(Q.inv()*sp.Matrix([sp.diff(foot,w).subs(origin) for w in axes]))/2
    shift=dict(zip(axes,center))
    level=-sp.simplify(foot.subs(shift,simultaneous=True))
    if level.is_positive is not True:
        return None
    heights=[]
    for f in graphs:
        k=sp.diff(f,height)
        if k.free_symbols or k.is_nonzero is not True:
            return None
        h=sp.expand(height-f/k)
        if h.free_symbols-set(axes) or _degree(h,*axes)>2:
            return None
        heights.append(h)
    def global_nonnegative_minimum(poly):
        H=sp.hessian(poly,axes)
        grad=sp.Matrix([sp.diff(poly,w).subs(origin) for w in axes])
        if H.is_positive_semidefinite is not True:
            return None
        # Singular positive-semidefinite cases need the linear term in the
        # column space, otherwise a kernel direction would escape to -infinity.
        if H.row_join(grad).rank()!=H.rank():
            return None
        minimizer=-H.pinv()*grad
        value=sp.simplify(poly.subs(dict(zip(axes,minimizer)),simultaneous=True))
        return (value,minimizer,H) if value.is_nonnegative is True else None

    def positive_at_every_interior_point(gap,witness):
        cert=global_nonnegative_minimum(sp.expand(gap+witness*foot/level))
        if cert is None:
            return False
        value,minimizer,H=cert
        if witness.is_positive is True or value.is_positive is True:
            return True
        # If the gap can vanish in the interior, a pinched or disconnected
        # section cannot safely be sent to the ordinary solid mesher.
        K=H.nullspace()
        if len(K)==2:
            return False
        closest=sp.Matrix(minimizer)
        if K:
            n=K[0]
            closest-=n*(n.T*Q*(closest-center))[0]/(n.T*Q*n)[0]
        return sp.simplify(foot.subs(dict(zip(axes,closest)),simultaneous=True)).is_nonnegative is True
    for lo,hi in (heights,heights[::-1]):
        gap=sp.expand(hi-lo)
        if gap==0:
            continue
        middle=sp.simplify(gap.subs(shift,simultaneous=True))
        if middle.is_negative is True:
            continue
        # Every witness gives an exact certificate. If no witness proves
        # one-sidedness, two cells may meet through a crossing: do not choose.
        witnesses=(0,middle,middle/2,middle/4,3*middle/4,middle/8,7*middle/8)
        if not any(w.is_nonnegative is True and positive_at_every_interior_point(gap,w)
                   for w in map(sp.sympify,witnesses)):
            continue
        profile=(sp.Matrix(axes)-center)
        ellipse=Q[0,0]*profile[0]**2+2*Q[0,1]*profile[0]*profile[1]+Q[1,1]*profile[1]**2
        formula=f"{_out(ellipse)} <= {_out(level)}; {_out(sp.factor_terms(lo))} <= {height} <= {_out(sp.factor_terms(hi))}"
        # An axis enclosure is implied by the exact formula and prevents the
        # generic mesher's finite viewing window from clipping tall or shifted
        # convex regions. Bound quadratic terms over a certified box enclosing
        # the ellipse in its two coordinate axes.
        symbols=sp.symbols("_da _db",real=True)
        margins=[sp.sqrt(level*Q.inv()[i,i]) for i in range(2)]
        def bound(g,upper):
            p=sp.Poly(g.subs(dict(zip(axes,center+sp.Matrix(symbols))),simultaneous=True),*symbols)
            total=0
            for powers,c in p.terms():
                M=c*sp.prod(r**k for r,k in zip(margins,powers))
                if not any(powers):
                    total+=c
                elif any(k%2 for k in powers):
                    total+=sp.Abs(M) if upper else -sp.Abs(M)
                elif c.is_positive is True and upper or c.is_negative is True and not upper:
                    total+=M
            return sp.ceiling(total) if upper else sp.floor(total)
        low_bound,high_bound=bound(lo,False),bound(hi,True)
        if not all(v.is_finite is True and abs(v)<10**10 for v in (low_bound,high_bound)):
            return None
        from .spec import DEFAULT_BOUNDS
        axis_index=XYZ.index(height)*2
        if low_bound<DEFAULT_BOUNDS[axis_index] or high_bound>DEFAULT_BOUNDS[axis_index+1]:
            formula+=f"; {_out(low_bound)} <= {height} <= {_out(high_bound)}"
            return formula,"先证明椭圆投影内上下曲面不交换；最后一项是由这些边界推出的显示范围，不新增切面。"
        return formula,"先确定柱面的椭圆投影，再证明整个投影内上下曲面不交换；保留柱体内侧和两面之间的闭区域。"
    return None


def _saddle_inside_elliptic_cylinder_octant(s):
    """An elliptic footprint and a bilinear roof with its side anchored by the octant."""
    if re.search(r"外侧|内侧|去掉|挖去|以及另一|另有|投影|不包含|面片|曲面积分",s):return None
    m=re.search(r"(?:闭区域\s*[Ω]\s*(?:为|是)\s*)?由(?:曲面|双曲抛物面)?\s*([^,，、;；。]{5,120})"
                r"\s*[,，、]\s*(?:柱面|圆柱面|椭圆柱面)?\s*([^,，、;；。]{5,105})"
                r"\s*[,，、]\s*(?:平面)?\s*([^,，、;；。]{3,45}?)\s*(?:在第([一二三四五六七八])卦限(?:内|里)\s*)?"
                r"所围成的(?:在第([一二三四五六七八])卦限(?:内|里)的)?(?:闭区域|立体)\s*[。.]?$",s)
    if not m or not (m[4] or m[5]) or m[4] and m[5] and m[4]!=m[5]:return None
    octant='一二三四五六七八'.index(m[4] or m[5])
    sx,sy,sz=((1,1,1),(-1,1,1),(-1,-1,1),(1,-1,1),(1,1,-1),(-1,1,-1),(-1,-1,-1),(1,-1,-1))[octant]
    roof=normalize_math(m[1]);foot=normalize_math(m[2]);floor=normalize_math(m[3])
    sign=re.search(r"\(([A-Za-z])\s*(>|<)\s*0\)\s*$",roof)
    if not sign:return None
    roof=roof[:sign.start()]
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",t) for t in (roof,foot,floor)):return None
    roof=re.sub(r'(?<![A-Za-z])'+sign[1]+r'([xyz])(?![A-Za-z])',sign[1]+r'*\1',roof)
    fields=[]
    for rel in (roof,foot,floor):
        f=rel.split('=')
        if len(f)!=2:return None
        fields.append(sp.expand(_expression(f[0])-_expression(f[1])))
    for h,u,v in ((z,x,y),(x,y,z),(y,x,z)):
        weights=[fields[1].coeff(w*w) for w in (u,v)]
        r=sp.expand(sum(k*w*w for k,w in zip(weights,(u,v)))-fields[1])
        if any(k==0 for k in weights) or r.free_symbols or r.is_positive is not True:continue
        if fields[2].free_symbols!={h} or sp.Poly(fields[2],h).degree()!=1 or fields[2].subs(h,0)!=0:continue
        c=sp.Symbol(sign[1],real=True); k=fields[0].coeff(h); si=1 if sign[2]=='>' else -1
        if k not in (c,-c) or sp.expand(fields[0]-k*h) not in (u*v,-u*v):continue
        g=sp.simplify(h-fields[0]/k)
        ss=dict(zip(XYZ,(sx,sy,sz)))
        proof=sp.simplify(ss[h]*g.subs({u:ss[u],v:ss[v],c:si}))
        if proof.is_positive is not True:continue
        names=fields[1].free_symbols-set(XYZ)
        if c in names or any(not re.fullmatch(r'[a-zA-Z]',str(p)) or str(p) in 'xyzuvt' for p in names):continue
        temp={p:sp.Symbol(str(p),real=True,nonzero=True) for p in names}
        if any(w.subs(temp).is_positive is not True for w in weights):continue
        guards=[f'{p}^2 > 0' for p in sorted(names,key=str)]
        return ("; ".join([f"{_out(fields[1]+r)} <= {_out(r)}",
                           *(f"{w} {'>=' if ss[w]>0 else '<='} 0" for w in (u,v)),
                           f"0 <= {h} <= {_out(g)}" if ss[h]>0 else f"{_out(g)} <= {h} <= 0",
                           f"{c} {sign[2]} 0",*guards]),
                "先用卦限选定椭圆投影的内侧，再按参数的已知符号证明鞍面一直是顶面或底面。",m[0])


def _literal_closed_hemisphere_exterior(s):
    """The stated solid hemisphere includes the disk when asking for full exterior."""
    if re.search(r"内侧|挖去|去掉|排除|不计|不含|仅取|截去|另一|投影",s):return None
    m=re.search(r"[ΣS]\s*(?:为|是|:)\s*上半球体\s*0\s*(?:<=|≤)\s*z\s*(?:<=|≤)\s*"
                r"(?:√|sqrt)\s*\(([^()]{3,83})\)\s*[,，、]\s*"
                r"([^,，、;；。=<>≤≥]{3,70})\s*(?:<=|≤)\s*([^,，、;；。=<>≤≥]{1,55})\s*"
                r"的(?:整个|全)?表面(?:的)?外侧\s*[。.]?$",s)
    if not m:return None
    rad,a,r=map(normalize_math,m.groups())
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",v) for v in (rad,a,r)):return None
    top,bound,radius2=map(_expression,(rad,a,r))
    if sp.expand(bound-x*x-y*y)!=0 or sp.expand(top-radius2+x*x+y*y)!=0:return None
    params=radius2.free_symbols
    extra=''
    if params:
        if len(params)!=1:return None
        p=next(iter(params))
        if str(p) in 'xyzuvt' or not re.fullmatch(r'[a-zA-Z]',str(p)) or radius2!=p*p:return None
        extra=f"; {p}^2 > 0"
    elif radius2.is_positive is not True:return None
    return ("边界曲面: "+f"x^2+y^2+z^2 <= {_out(radius2)}; z >= 0"+extra,
            "原题明确指定上半球体以及它的外表面，因此保留球冠面和底部圆盘，不把整个球或填充体当作结果。",m[0])


def _explicit_spatial_helix_between_points(s):
    """Certify the printed axial fraction and orientation using both endpoints."""
    if re.search(r"另外|投影|同时|任何一段|不经过|截去|先沿|再沿",s):return None
    pt=r"[A-Z]\s*\(([^,()]{1,42}),([^,()]{1,42}),([^,()]{1,42})\)"
    token=r"([A-Za-z0-9.*/^+\-()π\s]{1,64}?)"
    m=re.search(r"从点\s*"+pt+r"\s*沿(?:螺旋线|曲线\s*(?:[ΓL]|[γ])?\s*[:：]?)\s*x\s*=\s*"+token+
                r"\s*[,，]\s*y\s*=\s*"+token+r"\s*[,，]\s*z\s*=\s*"+ token+
                r"\s*(?:运动|移动)?到点\s*"+pt+r"(?=\s*(?:时|[。.,，;；]|$))",s)
    if not m:return None
    def fix(s):
        s=normalize_math(s).strip()
        s=re.sub(r"(?<=[A-Za-z0-9)])\s*(?=(?:cos|sin)\s*(?:t\b|\(t\)))","*",s)
        return re.sub(r"(cos|sin)\s+t\b",r"\1(t)",s)
    t=sp.Symbol('t',real=True)
    x0,y0=map(_expression,[fix(m[4]),fix(m[5])])
    if t not in x0.free_symbols or t not in y0.free_symbols:return None
    if not (x0.has(sp.cos(t)) and y0.has(sp.sin(t))) and not (x0.has(sp.sin(t)) and y0.has(sp.cos(t))):return None
    if any(set(q.atoms(sp.sin,sp.cos)) - {sp.sin(t),sp.cos(t)} for q in (x0,y0)):return None
    starts=[_expression(normalize_math(q).strip()) for q in m.group(1,2,3)]
    ends=[_expression(normalize_math(q).strip()) for q in m.group(7,8,9)]
    if any(t in q.free_symbols for q in starts+ends) or 0 not in (starts[2],ends[2]):return None
    ax=m[6].replace(' ','')
    f=re.fullmatch(r"([A-Za-z0-9]+)\s*/\s*([0-9]*)\s*(?:π|pi)\s*t",ax)
    if not f:return None
    num=_expression(f[1]);den=int(f[2] or 1)
    if num==0 or den<=0:return None
    # A reciprocal-in-t reading cannot hit the printed z=0 endpoint.
    candidates={num/(sp.pi*den),num*sp.pi/den}
    accepted=[]
    for coeff in candidates:
        lo,hi=sp.cancel(starts[2]/coeff),sp.cancel(ends[2]/coeff)
        if lo.free_symbols or hi.free_symbols or lo==hi:continue
        if any(sp.simplify(q.subs(t,j)-point[i])!=0 for i,q in enumerate((x0,y0)) for point,j in ((starts,lo),(ends,hi))):continue
        accepted.append((coeff,lo,hi))
    if len(accepted)!=1:return None
    coeff,a,b=accepted[0]
    bounds=sorted((a,b),key=float)
    by=t if a==bounds[0] else a+b-t
    params=(x0.free_symbols|y0.free_symbols|coeff.free_symbols)-{t}
    if any(not re.fullmatch(r'[a-zA-Z]',str(p)) or str(p) in 'xyzuvt' for p in params):return None
    result=[f"x = {_out(x0.subs(t,by))}",f"y = {_out(y0.subs(t,by))}",f"z = {_out(coeff*by)}",
            f"{_out(bounds[0])} <= t <= {_out(bounds[1])}"]
    result.extend(f"{p}^2 > 0" for p in sorted(params,key=str))
    return '; '.join(result),"对照两个三维端点唯一确定竖直比例与参数区间，再保留题面运动方向。",m[0]


def _finite_power_graph(s):
    """A compact square-root power chart with explicit verified endpoints."""
    if re.search(r"旋转|空间|投影|另外|定向|闭曲线",s):return None
    m=re.search(r"物质曲线\s*y\s*=\s*([0-9]+)\s*/\s*([0-9]+)\s*√\s*x\s*([³⁵⁷]|\^\s*[357])"
                r"\s*上任一点[^。]{1,115}求曲线在\s*\(([^,()]{1,30}),([^,()]{1,30})\)"
                r"\s*和\s*\(([^,()]{1,30}),([^,()]{1,30})\)\s*之间弧段"
                r"(?=的(?:质量|弧长)|[。.]?$)",s)
    if not m:return None
    coef=sp.Rational(int(m[1]),int(m[2]));degree={'³':3,'⁵':5,'⁷':7,'3':3,'5':5,'7':7}[m[3].replace('^','').strip()]
    p,q=[_components(','.join(m.group(i,i+1)),2) for i in (4,6)]
    start,end=p[0],q[0]
    if any(pt[0].is_nonnegative is not True or sp.simplify(coef*pt[0]**sp.Rational(degree,2)-pt[1])!=0 for pt in (p,q)):return None
    lo,hi=sorted((sp.sqrt(start),sp.sqrt(end)),key=float)
    if (hi-lo).is_positive is not True:return None
    t=sp.Symbol('t',real=True)
    by=t if sp.sqrt(start)==lo else lo+hi-t
    return (f"x = {_out(by**2)}; y = {_out(coef*by**degree)}; z = 0; {_out(lo)} <= t <= {_out(hi)}",
            "用 t² 代替根号里的非负坐标，核对两端点后只画题目要求的弧段。",m[0])


def _directed_coordinate_quadrant_circle(s):
    """Use the requested quadrant, not all of the underlying centered circle."""
    if re.search(r"投影|旋转|另一|另取|去掉|之外|同时|再沿|从点|不含",s):
        return None
    atom=r"[A-Za-z0-9.²^+*/()\s\-]"
    d=r"(逆时针|顺时针)(?:方向)?"
    q=r"(?:第\s*)?([一二三四1234])\s*象限(?:内)?"
    end=r"(?=时(?:所做|场力|\s*[,，。])|的(?:功|弧长|长度)|[。.,，;；]|$)"
    lhs=r"(?:沿|取|为|是)\s*圆周\s*("+atom+r"{2,90}?)\s*=\s*("+atom+r"{1,60}?)\s*[,，]?\s*"
    a=re.search(lhs+r"(?:按|沿|取)\s*"+d+r"\s*(?:移动|移过|运动|绕行|走过|经过)\s*(?:位于|处在|在)\s*"+q+r"\s*的(?:那|这|一){0,2}段(?:圆)?弧"+end,s)
    if a:
        left,right,direction,quadrant=a.groups()
    else:
        a=re.search(lhs+r"(?:位于|处在|在)\s*"+q+r"\s*的(?:那|这|一){0,2}段(?:圆)?弧\s*[,，]?\s*(?:取|沿|按)\s*"+d+end,s)
        if not a:return None
        left,right,quadrant,direction=a.groups()
    l,r=map(normalize_math,(left,right))
    if re.search(r"[xy]\s*[2-9]|\)\s*[2-9]",l+" "+r):return None
    p,q=map(_math,(l,r))
    if sp.expand(p)!=x*x+y*y:return None
    if not q.free_symbols and q.is_positive is True:
        rad=sp.sqrt(q); guards=""
    elif q.is_Pow and q.exp==2 and q.base.is_Symbol and str(q.base) not in "xyzuvt":
        rad=sp.Abs(q.base); guards=f"; {q.base}^2 > 0"
    else:return None
    n="一二三四".index(quadrant) if quadrant in "一二三四" else int(quadrant)-1
    t=sp.Symbol("t",real=True)
    angle=n*sp.pi/2+t if direction=="逆时针" else (n+1)*sp.pi/2-t
    return (f"x = {_out(rad*sp.cos(angle))}; y = {_out(rad*sp.sin(angle))}; z = 0; 0 <= t <= pi/2"+guards,
            "仅提取指定象限中的圆弧，并保留沿弧走向，不补画完整圆周。",a[0])


def _named_rectangle_boundary(s):
    match = _named_rectangle_boundary_scope(s)
    return match[:3] if match else None


def _named_rectangle_boundary_scope(s):
    """A named Cartesian rectangle and its separately named oriented boundary."""
    if re.search(r"投影|旋转|裁去|不含|去掉|挖去|删去|之外|除外|不计|并集|另取|反向",s):
        return None
    m=re.search(r"(?:平面区域|平面矩形)\s*([A-Z])\s*=\s*\{\s*\(\s*x\s*[,，]\s*y\s*\)\s*[|∣:]"
                r"\s*([^,，、;；{}]{3,80})\s*[,，、;；]\s*([^,，、;；{}]{3,80})\s*\}\s*[,，;；]\s*"
                r"([A-ZΓ])\s*(?:为|是)\s*\1\s*的(?:整个|全部)?(正向|负向|逆时针|顺时针)边界(?:曲线)?"
                r"(?=\s*(?:[。.,，;；]|$))",s)
    if not m or m[1]==m[4]:return None
    limits={}
    for raw in (m[2],m[3]):
        lo,one,axis,two,hi=_comparison(raw)
        if axis not in (x,y) or axis in limits or one!=two or one not in ("<=",">="):
            return None
        if one==">=":lo,hi=hi,lo
        if any(v.free_symbols or v.is_real is not True or v.is_finite is not True for v in (lo,hi)) or (hi-lo).is_positive is not True:
            return None
        limits[axis]=(lo,hi)
    (a,b),(c,d)=limits[x],limits[y]
    vertices=[(a,c,0),(b,c,0),(b,d,0),(a,d,0)]
    if m[5] in ("负向","顺时针"):vertices=[vertices[0],*vertices[:0:-1]]
    return (_polygon_path(vertices),"把积分的具名边界连回平面区域，只画按指定方向闭合的四条边。",m[0],m[4])


def _directed_closed_path_scope(s):
    """Localize a declared traversed path even when analysis prose follows."""
    if re.search(r"另一段|另有路径|投影|空间|旋转|两周|去掉|同时满足|不经过",s):return None
    d=re.search(r"沿闭曲线\s*(\|\s*[xy]\s*\|\s*\+\s*\|\s*[xy]\s*\|\s*=\s*[0-9.]+)"
                r"\s*(逆时针|顺时针)(?:方向)?\s*(?:运动|移动|绕行)一周(?=[。.,，;；]|的功|时所做|$)",s)
    if d:
        q=_oriented_diamond(f"L为{d[1]}沿{d[2]}一周")
        if q:return q[0],q[1],d[0]
        return None
    atom=r"[A-Za-z0-9.^²+*/()\s\-]"
    m=re.search(r"[LΓC]\s*(?:(?:是|为)\s*圆周|:)\s*("+atom+r"{2,100}?)\s*=\s*("+atom+r"{1,60}?)"
                r"\s*[,，]?\s*(?:取|沿|按|的)\s*(逆时针|顺时针)(?:方向)?(?=[。.,，;；]|$)",s)
    if not m:
        m=re.search(r"(?<![A-Za-z])(?:[LΓC])\s*_\s*[A-Za-z0-9]\s*[:：]\s*沿曲线\s*("
                    +atom+r"{2,100}?)\s*=\s*("+atom+r"{1,60}?)\s*"
                    r"(逆时针|顺时针)(?:方向)?(?=[。.,，;；]|$)",s)
    if not m:
        # Flattened subscript on a label can be repaired only when the same
        # printed subscript already appeared on the line integral above it.
        flat=re.search(r"(?<![A-Za-z])([LΓC])([A-Za-z0-9])\s*[:：]\s*沿曲线\s*("
                       +atom+r"{2,100}?)\s*=\s*("+atom+r"{1,60}?)\s*"
                       r"(逆时针|顺时针)(?:方向)?(?=[。.,，;；]|$)",s)
        if flat and re.search(r"[∮∫]\s*"+re.escape(flat[1])+r"\s*_\s*"+re.escape(flat[2]),s[:flat.start()]):
            corrected=flat[1]+"_"+flat[2]+":"+s[flat.start(3):flat.end()]
            m=re.match(r"[LΓC]_[A-Za-z0-9]:("+atom+r"{2,100}?)\s*=\s*("+atom+r"{1,60}?)\s*"
                       r"(逆时针|顺时针)(?:方向)?$",corrected)
            if m and not re.search(r"裁去|截取|另加|并取|第一象限|上半圆|下半圆|只取|位于",s[flat.end():]):
                q=_explicit_planar_circular_path("L为"+("正向" if m[3]=="逆时针" else "负向")+"圆周"+m[1]+"="+m[2])
                if q:return q[0],q[1],flat[0]
            return None
    if not m:return None
    after=s[m.end():]
    if re.search(r"裁去|截取|另加|并取|第二段|第一象限|上半圆|下半圆|只取|位于[^，。;；]{0,30}(?:部分|一段|象限)",after):return None
    q=_explicit_planar_circular_path("L为"+("正向" if m[3]=='逆时针' else "负向")+"圆周"+m[1]+"="+m[2])
    if q:return q[0],q[1],m[0]


def _parenthesized_directed_circle(s):
    """A terminal direction on a declared full circle, not part of its equation."""
    if re.search(r"截取|只取|另外|外部|第一象限|半圆|一段|投影|旋转",s):return None
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*圆周\s*([^。,，;；=]{3,95}=[^。,，;；]{1,55}?)"
                r"\s*[（(]\s*(?:按|取|沿)\s*(逆时针|顺时针)(?:方向)?(?:绕行)?\s*[）)]\s*[。.]?$",s)
    if not m:return None
    q=_explicit_planar_circular_path(f"L为{'正向' if m[2]=='逆时针' else '负向'}圆周{m[1]}")
    if q:return q[0],q[1],m[0]


def _quadrant_semicircle_with_diameter(s):
    """A half disk proven wholly in the named quadrant before closing its rim."""
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*圆周\s*([^=,，;；。]{3,120})\s*=\s*"
                r"([^,，;；。]{1,50}?)\s*[（(]\s*([A-Za-z])\s*>\s*0\s*[）)]"
                r"\s*(?:及|和|与)\s*x\s*轴\s*所围成(?:的)?\s*在第([一二三四])象限内(?:的)?"
                r"区域(?:的)?(?:整个)?边界(?:曲线)?\s*[（(]\s*(?:按|取|沿)\s*"
                r"(逆时针|顺时针)(?:方向)?(?:绕行)?\s*[）)]\s*[。.]?$",s)
    if not m or re.search(r"挖去|去掉|不含|投影|旋转|交线|另一部分",s):return None
    a=sp.Symbol(m[3],real=True)
    if m[3] in 'xyzuvt':return None
    f=sp.expand(_math(m[1])-_math(m[2]));v=f.coeff(x,2)
    if not v or v.free_symbols or f.free_symbols!={x,y,a}:return None
    cx=sp.simplify(-f.coeff(x)/(2*v));radius2=sp.simplify(-f.subs({x:cx,y:0})/v)
    if sp.expand(f/v-((x-cx)**2+y*y-radius2))!=0:return None
    rho=sp.simplify(radius2/a**2)
    if rho.free_symbols or rho.is_positive is not True:return None
    k=sp.simplify(cx/a);r=sp.sqrt(rho)
    if (k-r).is_nonnegative is not True and m[4] in ('一','四'):return None
    if (-k-r).is_nonnegative is not True and m[4] in ('二','三'):return None
    vertical=1 if m[4] in ('一','二') else -1
    forward=(m[5]=='逆时针')==(vertical==1)
    t=sp.Symbol('t',real=True);w=t if forward else 2-t
    arc=(w-1+sp.Abs(w-1))/2
    line=w-arc
    # Arc goes right to left. First traverse the diameter left to right.
    px=cx+a*r*(2*line-2+sp.cos(sp.pi*arc))
    py=vertical*a*r*sp.sin(sp.pi*arc)
    return (f"x = {_out(px)}; y = {_out(py)}; z = 0; 0 <= t <= 2; {a}>0",
            "先证整个半圆位于指定象限，再按走向连接直径及弧；不画不属于边界的额外轴线。",m[0])


def _shifted_spherical_cylinder_intersection(s):
    """A directed upper intersection of two matching offset radial equations."""
    if re.search(r"投影后|之外|去掉|内侧|从下往|再沿|另一条|同时截|翻转",s):return None
    atom=r"[a-zA-Z0-9.^²+*/()\s\-]"
    m=re.search(r"[LΓC]\s*(?:是|为)\s*球面\s*("+atom+r"{5,90})\s*=\s*("+atom+r"{1,50}?)"
                r"\s*(?:与|和)\s*柱面\s*("+atom+r"{5,90})\s*=\s*("+atom+r"{1,50}?)"
                r"\s*\(\s*([A-Za-z])\s*>\s*([A-Za-z])\s*>\s*0\s*\)\s*的交线\s*"
                r"\(\s*z\s*(?:>=|≥)\s*0\s*\)\s*[,，]\s*[LΓC]\s*的方向规定为\s*[:：]"
                r"\s*沿[LΓC]的方向运动时\s*[,，]\s*从z轴正向往z轴看\s*[,，]"
                r"\s*曲线[LΓC]所围球面部分总在([左右])边\s*[。.]?$",s)
    if not m or m[5]==m[6] or any(w in 'xyzuvt' for w in m.group(5,6)):return None
    a,b=sp.Symbol(m[6],real=True),sp.Symbol(m[5],real=True)
    def product(s):
        for p in (str(a),str(b)):
            s=re.sub(r"(?<![A-Za-z])"+p+r"\s*([xy])(?![A-Za-z])",p+r"*\1",s)
        return _expression(normalize_math(s))
    src=m.group(1,2,3,4)
    if any(re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",normalize_math(z)) for z in src):return None
    l,r,x0,y0=map(product,src)
    plane=None
    for axis in (x,y):
        if sp.expand(l-r-(x*x+y*y+z*z-2*b*axis))==0 and sp.expand(x0-y0-(x*x+y*y-2*a*axis))==0:plane=axis
    if plane is None:return None
    t=sp.Symbol('t',real=True);cc=1 if m[7]=='左' else -1
    d=a*(1+sp.cos(t)); side=cc*a*sp.sin(t)
    px,py=(d,side) if plane==x else (-side,d)
    f=f"x = {_out(px)}; y = {_out(py)}; z = {_out(2*sp.sqrt(a*(b-a))*sp.cos(t/2))}; -pi <= t <= pi; {b} > {a} > 0"
    return f,"先由柱面得到圆形投影，再从球面求非负高度，按从正 z 轴观察的左右侧保留路径的真实走向。",m[0]


def _symbolic_semicircle_between_endpoints(s):
    """A principal sqrt and both printed roots select the upper half ellipse."""
    if re.search(r"投影|空间|旋转|另取|去掉|下半圆|顺时针|逆时针",s):return None
    p=r"(?:点\s*)?(?:[0A-Z]\s*)?\(\s*([^,()]{1,26})\s*,\s*0\s*\)"
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*从\s*"+p+r"\s*沿(?:曲线|圆弧)\s*y\s*=\s*(?:√|sqrt)\s*\(([^()]{3,80})\)"
                r"\s*到\s*"+p+r"\s*的(?:一段)?弧(?:段)?\s*[。.]?$",s)
    if not q:return None
    coefficients=re.findall(r"([A-Za-z])\s*[、,]?\s*(?:[A-Za-z]\s*)?为正的常数",s[:q.start()])
    guard_symbols=set(coefficients)
    for m in re.finditer(r"([A-Za-z]+(?:\s*[,、]\s*[A-Za-z]+)*)\s*为正的常数",s[:q.start()]):
        guard_symbols.update(p for p in re.split(r"[,、\s]+",m[1]) if len(p)==1)
    text=normalize_math(q[2])
    if re.search(r"[xyz]\s*[2-9]",text):return None
    text=re.sub(r"(?<![A-Za-z])([A-Za-z])x(?![A-Za-z])",r"\1*x",text)
    k=_expression(text);p0,p1=map(lambda read:_expression(normalize_math(read)),q.group(1,3))
    syms=k.free_symbols-{x}
    if len(syms)!=1 or not guard_symbols:return None
    symbol=next(iter(syms))
    if str(symbol) not in guard_symbols or str(symbol) in 'xyzuvt':return None
    plus=sp.Symbol(str(symbol),positive=True)
    if k.free_symbols&{y,z} or sp.Poly(k,x).degree()!=2:return None
    c=-k.coeff(x,2)
    if c.free_symbols or c.is_positive is not True:return None
    mid=sp.simplify(k.coeff(x,1)/(2*c))
    peak=sp.simplify(k.subs(x,mid))
    if peak.subs(symbol,plus).is_positive is not True:return None
    if p0==p1 or any(sp.simplify(k.subs(x,end))!=0 for end in (p0,p1)):return None
    sign=1 if (p0-mid).subs(symbol,plus).is_positive is True else -1
    h=sp.factor(sp.sqrt(peak/c)).subs(sp.Abs(symbol),symbol)
    v=sp.factor(sp.sqrt(peak)).subs(sp.Abs(symbol),symbol)
    t=sp.Symbol('t',real=True)
    return (f"x = {_out(mid+sign*h*sp.cos(t))}; y = {_out(v*sp.sin(t))}; z = 0; 0 <= t <= pi; {symbol} > 0",
            "两端点都是根号内二次式的零点；参数为正时由主值根号选上弧，并按题目的起终点排列。",q[0])


def _bounded_offset_line_in_plane(s):
    """Keep finite endpoints along an axial line without replacing its offset."""
    if re.search(r"三维|空间曲线|旋转|投影|不经过|不包含|另取|另一条",s):return None
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:直线\s*)?([xy])\s*=\s*\1(?:_|\s*)[₀0oO]"
                r"\s*[,，]\s*([+\-]?[0-9./]+)\s*(?:≤|<=)\s*([xy])\s*(?:≤|<=)\s*([+\-]?[0-9./]+)"
                r"(?=\s*[,，]\s*(?:则|求|试求)|\s*[。.]?$)",s)
    if m:
        if m[1]==m[3] or not re.search(r"(?<![A-Za-z])ds(?![A-Za-z])|弧长|线段",s[m.end():]):return None
        a,b=(_math(t) for t in m.group(2,4))
        if (b-a).is_positive is not True:return None
        return (f"{m[1]} = {m[1].upper()}0; {m[3]} = t; z = 0; {_out(a)} <= t <= {_out(b)}",
                f"按给定范围画线段，{m[1].upper()}0 是题面未给数值的固定坐标。",m[0])
    p=r"(?:点\s*)?[A-Z]?\s*\(([^,()]{1,28}),([^,()]{1,28})\)"
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*直线\s*([xy])\s*=\s*\1(?:_|\s*)[₀0oO]\s*上"
                r"\s*从\s*"+p+r"\s*(?:到|至)\s*"+p+r"\s*的(?:有向)?直线段(?=[。.,，;；]|$)",s)
    if not q:return None
    axis=0 if q[1]=='x' else 1
    starts=q.group(2,3);ends=q.group(4,5)
    off_pattern=q[1]+r"(?:_|\s*)[₀0oO]"
    if not all(re.fullmatch(off_pattern,a.strip()) for a in (starts[axis],ends[axis])):return None
    a,b=[_math(pos[1-axis]) for pos in (starts,ends)]
    if a==b or a.free_symbols or b.free_symbols:return None
    t=sp.Symbol('t',real=True);other='x' if axis==1 else 'y'
    return (f"{q[1]} = {q[1].upper()}0; {other} = {_out(a+t*(b-a))}; z = 0; 0 <= t <= 1",
            "按两个给定端点保留方向；固定的坐标偏移可在参数栏填写。",q[0])


def _symbolic_upper_semicircular_graph(s):
    """A named semicircle with an arbitrary center and positive radius."""
    if re.search(r"内侧|立体|去掉|另外|投影|顺时针|逆时针|从点|到点|取下侧|下半圆|部分",s):return None
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:上)?半圆(?:周)?\s*y\s*=\s*y(?:_|\s*)[₀0oO]\s*\+\s*(?:√|sqrt)\s*"
                r"\(\s*([A-Za-z])\s*(?:²|\^\s*2)\s*-\s*\(\s*x\s*-\s*x(?:_|\s*)[₀0oO]\s*\)\s*(?:²|\^\s*2)\s*\)"
                r"\s*(?=[。.,，;；]|$)",s)
    if not q or q[1] in 'xyzuvt':return None
    if not re.search(r"正实数\s*"+re.escape(q[1])+r"\b|"+re.escape(q[1])+r"\s*>\s*0",s[:q.start()]):return None
    return (f"x = X0 + {q[1]}*cos(t); y = Y0 + {q[1]}*sin(t); z = 0; 0 <= t <= pi; {q[1]} > 0",
            "正根只取上半圆。X0、Y0 是题面圆心坐标，不自动设成零。",q[0])


def _radial_parabola_cone_closed_surface(s):
    """Prove where a monotone paraboloid and opposing cone enclose a shell."""
    if re.search(r"缺口|开口|缺面|不含|挖去|去掉|投影|外部|仅取|第一卦限|再截",s):return None
    m=re.search(r"求(?:曲面)?\s*(.{4,90}?)\s*(?:和|与|及)\s*(.{4,100}?)\s*"
                r"\(\s*([a-zA-Z])\s*>\s*0\s*\)\s*所围(?:成)?(?:的)?立体的表面积\s*[。.]?$",s)
    if not m or m[3] in 'xyzuvt':return None
    scale=sp.Symbol(m[3],real=True); k=sp.Symbol('_rad',nonnegative=True,real=True)
    tok=[]
    for read in m.group(1,2):
        if re.search(r"[xyz]\s*[2-9]",normalize_math(read)):return None
        read=re.sub(r"(?<![A-Za-z])"+m[3]+r"([xyz])(?![A-Za-z])",m[3]+r"*\1",read)
        l,r=read.split("=")
        tok.append(sp.expand(_expression(normalize_math(l))-_expression(normalize_math(r))))
    for axis,u,v in ((z,x,y),(x,y,z),(y,x,z)):
        q=u*u+v*v;levels=[]
        for f in tok:
            g=sp.diff(f,axis)
            if g==0 or g.free_symbols-{scale} or sp.diff(g,axis)!=0:break
            out=sp.expand(axis-f/g)
            h=sp.simplify(out.subs({u:k,v:0}))
            if sp.simplify(out-h.subs(k,sp.sqrt(q)))!=0:break
            if h.free_symbols-{k,scale}:break
            levels.append(h)
        if len(levels)!=2:continue
        for low,high in (levels,levels[::-1]):
            if low==0 or sp.simplify(low/(k*k)).free_symbols-{scale}:continue
            if sp.Poly(high,k).degree()!=1:continue
            s1=sp.Symbol('_scale',positive=True)
            if sp.diff(low,k).subs({k:1,scale:s1}).is_positive is not True:continue
            if sp.diff(high,k).subs(scale,s1).is_negative is not True:continue
            delta=sp.expand((high-low).subs(scale,s1))
            if any(v.is_negative is not True for v in (delta.coeff(k,1),delta.coeff(k,2))) or delta.subs(k,0).is_positive is not True:continue
            zeros=sp.solve(delta,k)
            pos=[v for v in zeros if v.is_positive is True]
            if len(pos)!=1:continue
            wall=pos[0].subs(s1,scale)
            hmax=high.subs(k,0)
            initial=[f"{_out(q)} <= {_out(wall**2)}"]
            if axis!=z:
                # Non-contacting, mathematically redundant limits help the
                # existing viewport prove horizontal-axis models are bounded.
                initial.append(f"{_out(-hmax)} <= {axis} <= {_out(2*hmax)}")
            f='; '.join([*initial,
                        f"{_out(low.subs(k,sp.sqrt(q)))} <= {axis} <= {_out(high.subs(k,sp.sqrt(q)))}",
                        f"{scale} > 0"])
            return "边界曲面: "+f,"利用径向一增一减证明唯一交圈，按原题只画整个外表面。",m[0]


def _optimal_sine_amplitude_path(s):
    """A proven positive minimizer for a scoped polynomial line integral."""
    if re.search(r"最大|任意路径|三维|投影|额外限制|另外|挖去|顺时针|逆时针",s):return None
    q=re.search(r"在过点\s*([A-Z0])\s*\(\s*0\s*,\s*0\s*\)\s*(?:和|与|及)\s*([A-Z])\s*"
                r"\(\s*(?:π|pi)\s*,\s*0\s*\)\s*的曲线族\s*y\s*=\s*([a-zA-Z])\s*\*?\s*sin\s*(?:x|\(\s*x\s*\))"
                r"\s*\(\s*\3\s*>\s*0\s*\)\s*中\s*[,，]\s*求一条曲线\s*L\s*[,，]\s*使沿该曲线从\s*([A-Z0])"
                r"\s*到\s*([A-Z])\s*的积分\s*∫\s*L?\s*\((.{2,80}?)\)\s*d\s*x\s*\+\s*"
                r"\((.{2,80}?)\)\s*d\s*y\s*的值最小\s*[。.]?$",s)
    if not q or q[1].replace('0','O')!=q[4].replace('0','O') or q[2]!=q[5] or q[3] in 'xyzuvtEe':return None
    p0,q0=[sp.expand(_expression(normalize_math(raw))) for raw in q.group(6,7)]
    if p0.free_symbols-{y} or q0.free_symbols-{x,y}:return None
    p3,p1,k=p0.coeff(y,3),p0.coeff(y),q0.coeff(x)
    if (p3.is_positive is not True or (k-p1).is_positive is not True or k.free_symbols or
        (p0-p3*y**3-p1*y).free_symbols or (q0-k*x).free_symbols-{y}):return None
    optimum=sp.sqrt((k-p1)/(2*p3))
    t=sp.Symbol('t',real=True)
    return (f"x = t; y = {_out(optimum*sp.sin(t))}; z = 0; 0 <= t <= pi",
            "将积分化为对振幅的三次式，导数从负变正只过零一次；按题面端点选得唯一最小值曲线。",q[0])


def _arc_by_radius_and_central_angle(s):
    """A radius and an angle determine an arc up to rigid motion."""
    if re.search(r"点\s*\(|圆心为|圆心在|圆心位于|方向为|逆时针|顺时针|截去|相交|再沿|重合|弧的端点",s):return None
    m=re.search(r"(?:求|计算|设)\s*半径为\s*([a-zA-Z]|\d+(?:\.\d+)?)\s*[,，、]\s*(?:中心角|圆心角)为\s*"
                r"([0-9]+)?\s*([αβ])\s*的圆弧\s*[LΓC]\s*(?:对于|关于)\s*(?:它|其)\s*的对称轴\s*(?=的转动惯量)",s)
    if not m or m[1] in 'xyzuvtEe':return None
    scale=_expression(m[1]);rate=sp.Integer(m[2] or 1)
    if rate.is_positive is not True or (not scale.free_symbols and scale.is_positive is not True):return None
    guard=f"; {m[1]} > 0" if scale.free_symbols else ''
    half_angle='A' if m[3]=='α' else 'B'
    if m[1]==half_angle:return None
    t=sp.Symbol('t',real=True); angle=sp.Symbol(half_angle,real=True)
    bound=_out(rate*angle/2); positive=_out(2*sp.pi/rate)
    return (f"x = {_out(scale*sp.cos(t))}; y = {_out(scale*sp.sin(t))}; z = 0; -({bound}) <= t <= {bound}; 0 < {half_angle} <= {positive}"+guard,
            f"圆弧形状由半径和圆心角唯一决定；用坐标原点作圆心、x 轴作对称轴，参数 {half_angle} 是题面的角度（弧度）。",m[0])


def _open_cylindrical_bucket_capacity(s):
    """At maximum capacity the free surface reaches pivot holes and lowest rim."""
    clean=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",s)
    if re.search(r"带盖|密封|堵住|小孔封闭|另有小孔|有限角度|最大允许角度|木塞|液体粘性|另外有",clean):return None
    q=re.search(r"圆柱(?:形)?(?:的)?无盖水桶\s*[,，]\s*桶高\s*([0-9]+(?:\.[0-9]+)?)\s*(cm|mm|m|厘米|毫米|米)\s*[,，]"
                r"\s*半径为\s*([0-9]+(?:\.[0-9]+)?)\s*\2\s*[,，]\s*在桶壁上钻有两个小孔"
                r"\s*\(\s*用于安装支架\s*\)\s*[,，]\s*使水桶(?:可以|能)自由倾斜"
                r"\s*[,，]\s*两个小孔距桶底\s*([0-9]+(?:\.[0-9]+)?)\s*\2\s*[,，]\s*且两孔连线"
                r"(?:恰为|为)直径",clean)
    if not q:return None
    tail=clean[q.end():]
    if not re.search(r"水可以从两个小孔向外流出",tail) or not re.search(r"没有水漏出[^。]{0,56}最多可装多少水",tail):return None
    H,r,h=(sp.Rational(q[i]) for i in (1,3,4))
    if not (H>2*h and h>0 and r>0):return None
    k=(H-h)/r
    formula=f"x^2+y^2 <= {_out(r*r)}; 0 <= z <= {_out(h-k*y)}"
    return formula,("以两支架小孔的连线为转轴，从直立逐渐倾斜。球面以外不加补面；"
                    "下游底部出现空区后，孔不漏时体积随倾角增加；桶口开始溢出后体积逐点减小。"
                    "因此最大值出现在水面同时通过支架孔和最低桶口，公式采用桶体坐标。").replace("球面以外不加补面；",""),q[0]


def _curve_from_uniform_centroid_ratio(s):
    """Derive the meridian from a centroid ratio that holds at every endpoint."""
    if re.search(r"非均匀|质量密度|变化的密度|仅当|某个固定|只在|其他条件|另取|截掉|挖去",s):return None
    m=re.search(r"求平面曲线\s*y\s*=\s*f\(\s*x\s*\)\s*\([^()]{0,85}?([A-Z])\s*在y轴上[,，、]\s*([A-Z])"
                r"\s*的横坐标为\s*([A-Z])\s*\)\s*[,，]\s*使曲边梯形\s*O\1\2\3\s*绕x\s*轴旋转所成旋转体"
                r"\s*的重心的横坐标等于\s*\2点横坐标的\s*([0-9]+)\s*/\s*([0-9]+)\s*[,，]\s*其中"
                r"\s*\3为x\s*轴上任一点\s*\(\s*\3\s*>\s*0\s*\)\s*[。.]?$",s)
    if not m or m[3] in ('C','E') or len(set(m.group(1,2,3)))!=3:return None
    ratio=sp.Rational(int(m[4]),int(m[5]))
    if not (sp.S.Half<ratio<1):return None
    # M' = [M f(M)^2] and V' = f(M)^2, ignoring the common factor pi.
    # Differentiate the identity M/V = ratio * bound to obtain a
    # power law. The curve magnitude remains undetermined by the ratio.
    power=sp.simplify((2*ratio-1)/(2*(1-ratio)))
    bound=m[3]
    return (f"x = t; y = C*t^({_out(power)}); z = 0; 0 <= t <= {bound}; C^2 > 0; {bound} > 0",
            "因为题面规定末端可取任意正位置，对重心比例恒等式求导得到幂律。振幅 C 和显示到哪里仍需要赋值。",m[0])


def _first_octant_elliptic_axis_section(s):
    """Exact directed arc of an ellipsoid cut through two axial tips."""
    if re.search(r"另外|两段|下侧|投影|内侧|截除|绕行",s):return None
    p=r"[A-Z]\s*\(\s*([A-Za-z0])\s*,\s*([A-Za-z0])\s*,\s*([A-Za-z0])\s*\)"
    m=re.search(r"[ΓLC]\s*(?:是|为)\s*起点为\s*"+p+r"\s*[,、，]\s*终点为\s*"+p+
                r"\s*的曲线\s*([^,、，;；。]+)\s*[,、，]\s*([^,、，;；。]+)"
                r"\s*[,、，]\s*(x\s*(?:>=|≥)\s*0\s*[,、，]\s*y\s*(?:>=|≥)\s*0\s*[,、，]\s*z\s*(?:>=|≥)\s*0)"
                r"\s*[。.]?$",s)
    if not m:return None
    start,stop=m.group(1,2,3),m.group(4,5,6)
    source=[[i for i,c in enumerate(pt) if c!='0'] for pt in (start,stop)]
    if any(len(L)!=1 for L in source) or source[0]==source[1]:return None
    u,v=source[0][0],source[1][0]
    w=({0,1,2}-{u,v}).pop()
    scale1,scale2=(sp.Symbol(start[u],real=True),sp.Symbol(stop[v],real=True))
    if scale1==scale2 or any(str(p) in 'xyzuvtEe' for p in (scale1,scale2)):return None
    values=[]
    for eq in m.group(7,8):
        val=normalize_math(eq)
        if re.search(r"\)\s*[2-9]|[xyz]\s*[2-9]",val):return None
        pos,neg=val.split("=")
        values.append(sp.expand(_expression(pos)-_expression(neg)))
    sphere,plane=values
    candidates=sphere.free_symbols-set(XYZ)-{scale1,scale2}
    if len(candidates)!=1:return None
    other=next(iter(candidates))
    if not re.fullmatch(r'[A-Za-z]',str(other)) or str(other) in 'xyzuvtEe':return None
    if sp.simplify(sphere-(XYZ[u]**2/scale1**2+XYZ[v]**2/scale2**2+XYZ[w]**2/other**2-1))!=0:return None
    actual=sp.simplify(plane-(XYZ[u]/scale1+XYZ[v]/scale2-1))
    if actual!=0:return None
    t=sp.Symbol('t',real=True)
    parts={u:scale1*(1+sp.cos(t))/2, v:scale2*(1-sp.cos(t))/2, w:sp.Abs(other)*sp.sin(t)/sp.sqrt(2)}
    return ("; ".join([f'{q} = {_out(parts[i])}' for i,q in enumerate('xyz')]+
                      ["0 <= t <= pi",f'{scale1} > 0',f'{scale2} > 0',f'{other}^2 > 0']),
            "把椭球缩放成单位球，通过截平面和第一卦限只保留半椭圆；端点顺序就是遍历顺序。",m[0])


def _bounded_homogeneous_quartic_in_octant(s):
    """Certify inward radial filling before applying an explicit octant cut."""
    octant=r"第\s*([一二三四五六七八1-8])\s*卦限"
    eq=r"([^，,。；;]{9,174}?)"
    m=re.search(r"(?:其中\s*)?Ω\s*(?:是|为)?\s*由\s*曲\s*面\s*"+eq
                +r"\s*(?:所)?围成(?:的)?(?:空间)?区域\s*在\s*"+octant
                +r"\s*(?:内)?(?:的)?\s*(?:那)?部分\s*[。.]?\s*$",s)
    if m:
        formula,num=m.group(1,2)
    else:
        m=re.search(r"(?:其中\s*)?Ω\s*(?:是|为)?\s*在\s*"+octant
                    +r"\s*(?:内|中)\s*由\s*曲\s*面\s*"+eq
                    +r"\s*(?:所)?围成(?:的)?(?:空间)?(?:区域|立体)\s*[。.]?\s*$",s)
        if not m:
            return None
        num,formula=m.group(1,2)
    formula=normalize_math(formula)
    parts=formula.split("=")
    if len(parts)!=2 or not all(re.fullmatch(r"[\d xyz.*+/\-()]{1,130}",p.strip()) for p in parts):
        return None
    if re.search(r"(?:\)|[xyz])\s*[2-9](?![\d.])|\*\*\s*(?![01234](?![\d.])|\(\s*[01234]\s*\))",
                 ";".join(parts)):
        return None
    den=[]
    a,b=(_expression(p.strip(),denominators=den) for p in parts)
    if any(d.free_symbols or d.is_zero is not False for d in den):
        return None
    poly=sp.Poly(a-b,*XYZ,domain=sp.QQ)
    if {sum(p) for p,c in poly.terms()}!={2,4}:
        return None
    orientation=sp.sign(poly.coeff_monomial(x**4))
    if not orientation:
        return None
    quartic,quadratic=map(sp.expand,[sum(orientation*c*sp.prod(v**p for v,p in zip(XYZ,exps))
                 for exps,c in poly.terms() if sum(exps)==deg) for deg in (4,2)])
    scale,factors=sp.factor_list(quartic,*XYZ)
    if scale.is_positive is not True or len(factors)!=1 or factors[0][1]!=2:
        return None
    Q=factors[0][0]
    P=-quadratic
    A=sp.hessian(Q,XYZ)/2
    if A[0,0]<0:
        Q,A=-Q,-A
    if not all(A[:i,:i].det().is_positive is True for i in range(1,4)):
        return None
    n="一二三四五六七八".find(num)+1 if not num.isdigit() else int(num)
    signs=((1,1,1),(-1,1,1),(-1,-1,1),(1,-1,1),
           (1,1,-1),(-1,1,-1),(-1,-1,-1),(1,-1,-1))[n-1]
    signed=P.subs(dict(zip(XYZ,(sign*v for v,sign in zip(XYZ,signs)))),simultaneous=True)
    # All-nonnegative coefficients certify strictly positive radius on every
    # interior ray of the given octant. Do not assume this for a mixed-sign form.
    if not all(c.is_nonnegative is True for c in sp.Poly(signed,*XYZ).coeffs()):
        return None
    def row_bound(S):
        return max(sum(abs(S[i,j]) for j in range(3)) for i in range(3))
    # On v=r*d, |d|=1: r^2 <= P(d)/(scale*Q(d)^2).
    # The matrix infinity norms bound both symmetric spectral norms.
    R2=row_bound(sp.hessian(P,XYZ)/2)*row_bound(A.inv())**2/scale
    if not sp.Rational(1,2**40)<=R2<=2**40:
        return None
    upper=sp.S.One
    while upper**2<R2:
        upper*=2
    while (upper/2)**2>=R2:
        upper/=2
    factor="" if scale==1 else f"{_out(scale)}*"
    caps=[f"0 <= {u} <= {_out(upper)}" if sign>0 else f"{_out(-upper)} <= {u} <= 0"
          for u,sign in zip(XYZ,signs)]
    return ("; ".join([f"{factor}({_out(Q)})^2 <= {_out(P)}",*caps]),
            "先沿原点射线证明四次曲面的有界内部，再按题目指定的卦限保留对应坐标符号。"
            "轴向取样上限由方程推出，不会裁掉原区域。",
            m[0])


def _rotated_named_meridian_domain(s):
    """Lift an explicitly one-sided numeric meridian under a full axial turn."""
    m=re.search(
        r"(?:其中\s*)?Ω\s*(?:是|为)?\s*由\s*([xyz])\s*[Oo0○]\s*([xyz])\s*平面(?:内|上)的?"
        r"\s*(?:闭)?区域\s*(?:[A-Z]\s*)?[:：]\s*([^。]{7,270}?)\s*"
        r"绕\s*([xyz])\s*轴\s*旋转\s*(?:一周|360\s*°)\s*"
        r"(?:所)?(?:得|得到|形成)的?\s*(?:空间区域|立体|区域)\s*[。.]?\s*$",s)
    if not m or m[1]==m[2] or m[4] not in (m[1],m[2]):
        return None
    symbols={str(i):i for i in XYZ}
    h=symbols[m[4]]
    u=symbols[m[1] if m[2]==m[4] else m[2]]
    path=m[3].strip()
    if path.startswith(("{","｛")) and path.endswith(("}","｝")):
        path=path[1:-1].strip()
    clauses=re.split(r"(?:[,，、;；]\s*(?:且|并且)?|并且|且|[∧])\s*",path)
    if not 2<=len(clauses)<=8:
        return None
    fields=[]
    for clause in clauses:
        c=normalize_math(clause)
        pair=re.split(r"(<=|>=)",c)
        if len(pair)!=3 or not all(re.fullmatch(r"[\d xyz.*+/\-()]{1,110}",j.strip()) for j in pair[::2]):
            return None
        l,op,r=pair
        if re.search(r"(?:\)|[xyz])\s*[2-9](?![\d.])|\*\*\s*(?![012](?![\d.])|\(\s*[012]\s*\))",l+";"+r):
            return None
        den=[]
        a,b=(_expression(part,denominators=den) for part in (l.strip(),r.strip()))
        if any(d.free_symbols or d.is_zero is not False for d in den):
            return None
        g=sp.expand(a-b if op=="<=" else b-a)
        if not g.free_symbols or not g.free_symbols<={u,h} or _degree(g,u,h)>2:
            return None
        fields.append(g)
    side=[i for i,g in enumerate(fields) if g.free_symbols=={u} and g.subs(u,0)==0
          and _degree(g,u)==1]
    if len(side)!=1:
        return None
    sign=-sp.sign(fields[side[0]].coeff(u))
    radial2=sum(i**2 for i in XYZ if i!=h)
    bounded=False
    out=[]
    constraints_on_axis=[]
    def emit(expr):
        line=f"{_out(expr)} <= 0"
        if line not in out:
            out.append(line)
    fields=[sp.expand(g.subs(u,sign*u)) for i,g in enumerate(fields) if i!=side[0]]
    for g in fields:
        if g.free_symbols=={h} and _degree(g,h)==1:
            constraints_on_axis.append(g)
    for g in fields:
        if not g.has(u):
            if _degree(g,h)!=1:
                return None
            k=g.coeff(h)
            relation="<=" if k.is_positive else ">="
            out.append(f"{h} {relation} {_out(-g.subs(h,0)/k)}")
        elif not g.coeff(u) and g.coeff(u,2).is_positive is True:
            a=g.coeff(u,2)
            p=sp.expand(g-a*u**2)
            if p.free_symbols-{h} or p.coeff(h,2).is_positive is not True:
                return None
            bounded=True
            emit(a*radial2+p)
        else:
            a=g.coeff(u)
            if a.is_positive is not True or a.free_symbols or g.coeff(u,2):
                return None  # not a proven upper radius; do not invent a hole or a second branch
            K=sp.factor(u-g/a)
            if K.free_symbols-{h} or _degree(K,h)>1 or K.is_nonpositive is True:
                return None
            # Squaring sqrt(radial2) <= K needs K >= 0 unless implied by one named axial cut.
            k=K.coeff(h)
            guaranteed=K.is_nonnegative is True
            if k:
                for g0 in constraints_on_axis:
                    c=g0.coeff(h)
                    if (c*k).is_negative is True and K.subs(h,-g0.subs(h,0)/c).is_nonnegative is True:
                        guaranteed=True
            if not guaranteed:
                out.append(f"{_out(K)} >= 0")
            out.append(f"{_out(radial2)} <= ({_out(K)})^2")
    if not bounded:
        return None
    return ("; ".join(out),
            "按题意把半平面内的径向坐标换成到旋转轴的距离，并逐条保留截面限制；不补写题目未给的条件。",
            m[0])


def _derive_off_plane_rotational_enclosure(s):
    """Eliminate the off-plane profile coordinates before enclosing the sweep."""
    if re.search(r"或由|并集|去掉|挖去|投影|半周|四分之一|仅取|另外|只取",s):return None
    atom=r"[xyzA-Za-z0-9.^²+*/()\s\-=]"
    m=re.search(r"Ω\s*(?:是|为)?由曲线\s*(?:Γ|C|L|Г)\s*[:：]\s*\{?\s*("+atom+r"{5,90}?)"
                r"\s*[,，、;；]+\s*([xyz])\s*=\s*(?:√|sqrt)\s*\(([^()]{4,90})\)\s*\}?\s*"
                r"绕\s*([xyz])\s*轴旋转一周所成曲面所围成的(?:区域|立体)\s*[。.]?$",s)
    if not m or m[2]==m[4]:return None
    axis=next(k for k in XYZ if str(k)==m[4])
    lateral=next(k for k in XYZ if str(k)==m[2])
    original=next(k for k in XYZ if k not in (axis,lateral))
    l,r=m[1].split('=')
    p,q,g=map(lambda v:_expression(normalize_math(v)),(l,r,m[3]))
    coef=q.coeff(original)
    if not coef or coef.free_symbols or coef.is_positive is not True or sp.expand(q-coef*original)!=0:return None
    base=original**2+axis**2
    if p!=base or g!=base:return None
    S=x*x+y*y+z*z
    r2=coef**2
    f=(f"{_out(S)} <= {_out(2*r2)}; {_out(-coef/2)} <= {axis} <= {_out(coef/2)}; "
       f"({_out(S-r2)})^2+{_out(4*r2*axis**2)} <= {_out(r2*r2)}")
    return f,"绕轴后先消去原曲线的非平面坐标，再把绕转前的内外两根变为同一个有界不等式；不把它假装成普通圆截面圆环。",m[0]


def _filled_triangle_from_vertices(s):
    """The region is the closed convex hull, not the oriented boundary path."""
    if re.search(r"去除|去掉|挖去|投影|外侧|空间|平移|并集|截去",s):return None
    v=r"(?:[A-Za-z]\s*)?\(([^,()]{1,36})\s*,\s*([^,()]{1,36})\)"
    m=re.search(r"[DΩ]\s*(?:是|为)\s*以\s*"+v+r"\s*[,、]\s*"+v+r"\s*(?:[,、]|及|和|与)\s*"+v+
                r"\s*为顶点的(?:三角形闭区域|闭三角形区域|三角形区域)\s*[。.]?$",s)
    if not m:return None
    points=[sp.Matrix(_components(a+','+b,2)) for a,b in zip(m.groups()[::2],m.groups()[1::2])]
    if (points[1]-points[0]).row_join(points[2]-points[0]).det().is_zero is not False:return None
    clauses=['z = 0']
    for i in range(3):
        u,v,w=points[i],points[(i+1)%3],points[(i+2)%3]
        d=v-u
        eq=sp.expand(d[0]*(y-u[1])-d[1]*(x-u[0]))
        value=eq.subs({x:w[0],y:w[1]})
        if not (value.is_positive or value.is_negative):return None
        clauses.append(_out(eq)+(' >= 0' if value.is_positive else ' <= 0'))
    return "; ".join(clauses),"用每条边与对顶点确定内侧半平面，取三个半平面的交集得到填充三角形。",m[0]


def _tangent_to_axis_segment(s):
    """A regular conic tangent at a certified point intersects a named axis."""
    if re.search(r"投影|另一个交点|任意|不相交|空间|延长|曲面|旋转|挖去",s):return None
    atom=r"[a-zA-Z0-9.^²+*/()\s\-]"
    coord=r"(?:[0-9.+*/√π\s-]|sqrt\([0-9.]+\)){1,35}"
    pt=r"\(("+coord+r"),("+coord+r")\)"
    r=re.search(r"(?:设)?\s*(?:椭圆|圆周|抛物线)\s*("+atom+r"{1,85})\s*=\s*("+atom+r"{1,85}?)"
                r"\s*在点\s*([A-Z])\s*"+pt+r"\s*的切线\s*(?:与|交)\s*([xy])\s*轴\s*(?:交于|于)\s*([A-Z])\s*点"
                r"\s*[,，]\s*(?:设)?\s*[LΓC]\s*(?:为|是)\s*从\s*([A-Z])\s*(?:到|至)\s*([A-Z])\s*的直线\s*段"
                r"(?=\s*[。.,，;；]|$)",s)
    if not r or r[3]==r[7] or {r[3],r[7]}!={r[8],r[9]}:return None
    if re.search(r"另外|且满足|不计|限定|加上|再沿",s[r.end():]):return None
    le,ri=map(normalize_math,r.group(1,2))
    if any(re.search(r"\)\s*[2-9]|[xy]\s*[2-9]",j) for j in (le,ri)):return None
    F=sp.expand(_math(le)-_math(ri))
    if F.free_symbols!={x,y} or _degree(F,x,y)!=2:return None
    source=re.sub(r'(?<=\d)\s*(?=√|sqrt\()', '*', r[4]+','+r[5])
    source=re.sub(r'√\s*(\d+(?:\.\d+)?)', r'sqrt(\1)', source)
    p=sp.Matrix(_components(source,2)); at={x:p[0],y:p[1]}
    if sp.simplify(F.subs(at)).is_zero is not True:return None
    grads=[sp.diff(F,i).subs(at) for i in (x,y)]
    axis=0 if r[6]=='x' else 1
    if grads[axis].is_nonzero is not True:return None
    q=sp.Matrix([0,0]);q[axis]=sp.simplify((grads[0]*p[0]+grads[1]*p[1])/grads[axis])
    if (q-p).dot(q-p).is_positive is not True:return None
    if r[8]==r[7]:p,q=q,p
    t=sp.Symbol('t',real=True); pp=p+t*(q-p)
    return (f"x = {_out(pp[0])}; y = {_out(pp[1])}; z = 0; 0 <= t <= 1",
            "核对切点在曲线上，用梯度求切线与坐标轴的交点，再保留题目指定的线段走向。",r[0])


def _explicit_planar_circular_path(s):
    """Named planar circles: a path from printed relations, not the integrand."""
    if re.search(r"投影|空间|球|旋转|部分|卦限|象限|另外|且不|反向|从上方看|图中",s):return None
    pt=r"(?:点\s*)?(?:[A-Z]\s*)?\([^()]{1,75}\)"
    arc=re.search(r"[LΓC]\s*(?:为|是|:)?\s*从\s*("+pt+r")\s*沿\s*([上下])半圆(?:周|弧)?"
                  r"\s*([^=,;；。]{2,100}\s*=\s*[^=,;；。]{1,60}?)\s*(?:到|至)\s*("+pt+r")"
                  r"\s*[。.]?$",s)
    if arc:
        candidate=_directed_half_circle_arc(f"L为沿{arc[2]}半圆{arc[3]}从{arc[1]}到{arc[4]}")
        if candidate:return candidate[0],candidate[1],arc[0]
        return None
    q=re.search(r"[LΓC]\s*(?:为|是|:)\s*(?:(?:(正向|负向)\s*)?圆(?:周)?\s*)?"
                r"([A-Za-z0-9^²+*./() \n\-]{3,100})\s*=\s*([A-Za-z0-9^²+*./() \n\-]{1,90})\s*[。.]?$",s)
    if q:
        if not q[1] and not re.search(r"\bds\b|弧长",s[:q.start()]):return None
        left,right=[normalize_math(raw).strip() for raw in q.group(2,3)]
        if any(re.search(r"\)\s*[2-9]|[xy]\s*[2-9]",src) for src in (left,right)):return None
        field=sp.expand(_expression(left)-_expression(right));k=field.coeff(x,2)
        if k.is_nonzero is not True or k.free_symbols or _degree(field-k*(x*x+y*y),x,y)>1:return None
        center=[-field.coeff(v)/(2*k) for v in (x,y)]
        for pos in center:
            center_params=sorted(pos.free_symbols,key=str)
            if center_params and (any(len(str(s))!=1 or str(s) in 'xyzuvt' for s in center_params)
                                  or sp.Poly(pos,*center_params).total_degree()>1):
                return None
        radius2=sp.simplify(-field.subs(dict(zip((x,y),center)), simultaneous=True)/k)
        params=radius2.free_symbols
        guard=''
        if params:
            if len(params)!=1:return None
            rad=next(iter(params))
            if not re.fullmatch(r"[a-zA-Z]",str(rad)) or str(rad) in 'xyzuvt':return None
            if not sp.cancel(radius2/rad**2).is_positive or (radius2/rad**2).free_symbols:return None
            guard=f"; {rad}^2 > 0"
        elif radius2.is_positive is not True:return None
        t=sp.Symbol('t',real=True); R=sp.sqrt(radius2)
        return (f"x = {_out(center[0]+R*sp.cos(t))}; y = {_out(center[1]+(-1 if q[1]=='负向' else 1)*R*sp.sin(t))}; z = 0; 0 <= t <= 2*pi"+guard,
                "只取题面命名的圆形路径；正向为平面逆时针，负向相反。",q[0])
    unit=re.search(r"[LΓC]\s*(?:为|是|:)\s*(正向|负向)单位圆周\s*[。.]?$",s)
    if unit:
        return f"x = cos(t); y = {'-' if unit[1]=='负向' else ''}sin(t); z = 0; 0 <= t <= 2*pi",\
                "单位圆周绕坐标原点，保留平面中的指定走向。",unit[0]


def _concentric_spherical_annulus(s):
    """Set the common center to the origin only when its position is free."""
    if re.search(r"半球|截去|投影|坐标|中心(?:位于|在|是|为)|去掉|挖去|不含|并集|以及|外部",s):return None
    m=re.search(r"(?:立体|球壳)(?:是)?由半径(?:分别)?为\s*([a-zA-Z])\s*(?:和|与|、)\s*([a-zA-Z])\s*的同心球面(?:所)?围成\s*\(\s*([a-zA-Z])\s*>\s*([a-zA-Z])\s*>\s*0\s*\)"
                r"(?=\s*(?:[,，。.]|$))",s)
    if not m or m[1]==m[2] or set(m.group(1,2))!=set(m.group(3,4)) or any(c in 'xyzuvt' for c in m.group(1,2)):return None
    if re.search(r"平面|圆锥|柱面|球面以外|中心[^。]{0,12}[=(:：]",s[m.end():]):return None
    upper,lower=m.group(3,4)
    return f"{lower}^2 <= x^2+y^2+z^2 <= {upper}^2; {upper} > {lower} > 0",\
      "题面没有指定球心位置；以共同球心为坐标原点，保留内外两个球面和半径次序。",m[0]


def _round_intersection_solid(s):
    """Two explicitly closed ball interiors, with named parameters intact."""
    if re.search(r"并集|去掉|挖去|投影|外侧|交线|截去|边界曲面|[ΣS]\s*(?:是|为)|Ω.{0,8}(?:另外|或)",s):
        return None
    m=re.search(r"Ω\s*(?:是|为)\s*(?:两|2)个球\s*(.{1,110}?)\s*(?:和|与|、)\s*(.{1,110}?)\s*的公共部分\s*[。.]?$",s,re.S)
    if not m:return None
    conditions=[]; params=set()
    for src in m.groups():
        src=normalize_math(src)
        guard=re.search(r"\(\s*([a-zA-Z])\s*>\s*0\s*\)\s*$",src)
        if guard:src=src[:guard.start()]
        if re.search(r"\)\s*[2-9]|[xyz]\s*[2-9](?![.\d])",src):return None
        mul=re.sub(r"(?<=[0-9])([a-zA-Z])([xyz])(?![A-Za-z])",r"\1*\2",src)
        terms=re.split(r"(<=|>=)",mul)
        if len(terms)!=3:return None
        d=sp.expand(_expression(terms[0])-_expression(terms[2]))
        if terms[1]=='>=':d=-d
        coeff=sp.Poly(d,*XYZ)
        radial=coeff.coeff_monomial(x*x)
        if radial.is_positive is not True:return None
        d=sp.expand(d/radial)
        rem=sp.expand(d-x*x-y*y-z*z)
        if sp.Poly(rem,*XYZ).total_degree()>1:return None
        center=[-rem.coeff(axis)/2 for axis in XYZ]
        rr=sp.factor(sum(k*k for k in center)-rem.subs({v:0 for v in XYZ}))
        if rr.is_positive is not True and not (
            isinstance(rr,sp.Pow) and rr.exp.is_even is True and rr.base.is_Symbol
        ):return None
        params.update(rem.free_symbols-set(XYZ))
        if guard:conditions.append(guard[1]+" > 0")
        conditions.insert(0,_out(d)+" <= 0")
    if len(params)>4 or any(not re.fullmatch(r'[A-Za-z]',str(p)) or str(p) in 'tuv' for p in params):
        return None
    if any(clause.endswith(' > 0') and sp.Symbol(clause[0],real=True) not in params for clause in conditions):
        return None
    return '; '.join(conditions),"保留两个实心球的不等式，取交集，而不是求两个球面的交线。",m[0]


def _meridian_parabola_cap_solid(s):
    """A parabola in a plane through the axis, capped perpendicular to it."""
    if re.search(r"去掉|挖去|投影|边界曲面|半周|四分之一|分别|另外|仅取|不含",s):
        return None
    m=re.search(r"由\s*([xyz])O([xyz])\s*平面上\s*曲线\s*([^\u3400-\u9fff;；,，]{3,64}?)"
                r"绕\s*([xyz])\s*轴(?:旋转(?:一周)?|转一周)\s*而?成的曲面"
                r"\s*(?:和|与|及)\s*平面\s*([xyz])\s*=\s*([^\u3400-\u9fff;；,，]{1,26})"
                r"所围成的(?:闭区域|立体)\s*[。.]?$",s,re.S)
    if not m or m[4]!=m[5] or m[4] not in (m[1],m[2]) or m[1]==m[2]:return None
    axis=next(k for k in XYZ if str(k)==m[4])
    meridian=next(k for k in XYZ if str(k) in (m[1],m[2]) and k!=axis)
    if re.search(r"\)\s*\d|[xyz]\s*[2-9](?![.\d])",normalize_math(m[3])):return None
    eq=re.split(r"=",m[3])
    if len(eq)!=2:return None
    d=sp.expand(_math(eq[0])-_math(eq[1])); cap=_math(m[6].strip())
    if d.free_symbols-{axis,meridian} or cap.free_symbols or cap.is_real is not True:return None
    a=d.coeff(meridian,2)
    if a.is_nonzero is not True or a.free_symbols:return None
    level=sp.expand(meridian**2-d/a)
    if meridian in level.free_symbols or sp.Poly(level,axis).degree()!=1:return None
    grad=level.coeff(axis)
    if grad.is_positive is not True and grad.is_negative is not True:return None
    if level.subs(axis,cap).is_positive is not True:return None
    r2=sum(v*v for v in XYZ if v!=axis)
    return f"{_out(r2)} <= {_out(level)}; {axis} {'<=' if grad.is_positive else '>='} {_out(cap)}",\
           "把轴截面抛物线的径向坐标平方换成另外两个坐标的平方和，再加入垂直截面；尖端范围由半径非负给出。",m[0]


def _stacked_parabolic_cylinder_solid(s):
    """An axial base, roof through the origin, and a parabolic strip."""
    if re.search(r"去掉|挖去|投影|边界曲面|仅取|外侧|第一卦限|另一部分",s):return None
    m=re.search(r"Ω\s*(?:是|为)\s*(?:由\s*)?平面\s*(.{1,96}?)\s*(?:以及|和|及|与)\s*抛物柱面\s*(.{1,60}?)\s*所围成的(?:闭区域|立体)\s*[。.]?$",s,re.S)
    if not m:return None
    fields=[]
    for raw in _split(normalize_math(m[1].replace('、',',')))+[normalize_math(m[2])]:
        if re.search(r"\)\s*\d|[xyz]\s*[2-9](?![.\d])",raw):return None
        bits=raw.split("=")
        if len(bits)!=2:return None
        d=sp.expand(_math(bits[0])-_math(bits[1]))
        if d.free_symbols-set(XYZ):return None
        fields.append(d)
    if len(fields)!=4:return None
    d=fields.pop()
    candidate=None
    for long,width,height in itertools.permutations(XYZ):
        g=d.coeff(long)
        if g.is_nonzero is not True or g.free_symbols:continue
        parabola=sp.expand(long-d/g)
        if any(p not in (width,) for p in parabola.free_symbols) or sp.Poly(parabola,width).degree()!=2:continue
        if parabola.coeff(width,2).is_positive is not True or parabola.subs(width,0)!=0 or parabola.coeff(width,1)!=0:continue
        floors=[f for f in fields if f.free_symbols=={height} and sp.Poly(f,height).degree()==1 and f.subs(height,0)==0]
        fronts=[f for f in fields if f.free_symbols=={long} and sp.Poly(f,long).degree()==1]
        roofs=[f for f in fields if f.free_symbols=={height,long} and sp.Poly(f,*XYZ).total_degree()==1 and f.subs({long:0,height:0})==0]
        if not all(len(L)==1 for L in (floors,fronts,roofs)):continue
        cap=-fronts[0].subs(long,0)/fronts[0].coeff(long)
        slope=-roofs[0].coeff(long)/roofs[0].coeff(height)
        if cap.is_positive is not True or slope.is_positive is not True:continue
        if candidate:return None
        candidate=f"{_out(parabola)} <= {long} <= {_out(cap)}; 0 <= {height} <= {_out(slope*long)}"
    if candidate:return candidate,"按抛物柱面的左右两支保留完整底面，以斜平面和坐标平面围成有界柱域。",m[0]


def _oriented_octant_plane(s):
    """A stated coordinate-octant restriction on a graph plane."""
    if re.search(r"投影|去掉|挖去|另外|外部|交线|整个边界|分别",s):return None
    m=re.search(r"[ΣS]\s*(?:是|为|取)\s*平面\s*([A-Za-z0-9.^+*/(){}\s\-]+)"
                r"\s*=\s*([A-Za-z0-9.^+*/(){}\s\-]+?)\s*在第([一二三四五六七八])卦限"
                r"(?:内|中)?(?:的)?部分(?:的([上下])侧)?(?=[。.,，;；]|$)",s)
    if not m:return None
    p,q=map(_math,m.groups()[:2])
    f=sp.expand(p-q)
    if f.free_symbols!=set(XYZ) or _degree(f,*XYZ)!=1:return None
    # Conventional numbering runs the four xy quadrants above the xy-plane
    # first, then the same four below. Only accept the finite triangle.
    i='一二三四五六七八'.index(m[3]);xy=((1,1),(-1,1),(-1,-1),(1,-1))
    signs=(*xy[i%4],1 if i<4 else -1)
    c=f.subs(dict.fromkeys(XYZ,0))
    if c.is_nonzero is not True:return None
    for v,sign in zip(XYZ,signs):
        q=f.coeff(v,1)
        if q.is_nonzero is not True or (-c*sign/q).is_positive is not True:return None
    scope=[f'{v} ' + ('>= 0' if sign>0 else '<= 0') for v,sign in zip(XYZ,signs)]
    if m[4]:
        hz=sp.simplify(z-f/f.coeff(z,1))
        out=f'z = {_out(hz)}'
        scope.append('法向:z'+('+' if m[4]=='上' else '-'))
    else:
        out=f'{_out(f)} = 0'
    return '; '.join([out,*scope]),"按题面指定的卦限裁剪平面三角形，保留上侧或下侧法向。如需统一复核，请看同时给出的三条坐标不等式。"

def _octahedral_shell(s):
    """Recover the entire L1 surface as eight closed coordinate planes."""
    if re.search(r"部分|截取|内侧|切掉|另取|投影|旋转",s):return None
    m=re.search(r"(?:曲面\s*)?[ΣS]\s*(?:是|为|[:：])\s*([^=;\n]{5,100}?)\s*=\s*([0-9.]+)(?=[。,.，、;；]|$)",s)
    if not m:return None
    sides=m[1];raw=re.sub(r"\|([xyz])\|",r"Abs(\1)",sides)
    if '|' in raw:return None
    lhs=_math(raw);level=_math(m[2])
    if level.is_positive is not True or lhs.free_symbols!=set(XYZ):return None
    coeff=[lhs.coeff(sp.Abs(v),1) for v in XYZ]
    if any(c.is_positive is not True or c.free_symbols for c in coeff) or lhs!=sum(c*sp.Abs(v) for c,v in zip(coeff,XYZ)):return None
    planes=[f"{_out(sum(a*b*v for a,b,v in zip(signs,coeff,XYZ)))} <= {_out(level)}"
            for signs in itertools.product((1,-1),repeat=3)]
    return "边界曲面: "+"; ".join(planes),"绝对值和的等式给出八面体的整个壳，不把它误画成填充体。"

def _conic_spherical_shell(s):
    """Closed shell sector between two concentric spheres and an axial cone."""
    if re.search(r"去掉|挖去|不包含|半个|第一[卦象]限|另|交线|截去|内部之外",s):return None
    atom=r"[A-Za-z0-9.^+*/(){}\sπ\\√-]+?"
    m=re.search(r"[ΣS]\s*(?:是|为)\s*锥面\s*([xyz])\s*=\s*("+atom+r")\s*(?:与|及|和)\s*(?:两)?球面\s*"
                r"("+atom+r")\s*=\s*("+atom+r")\s*[,，、及与和]\s*(?:球面\s*)?"
                r"("+atom+r")\s*=\s*("+atom+r")\s*所围\s*(?:成的|成|的)?立\s*体\s*(?:的)?(?:表面)?的?外侧"
                r"(?=[。.,，;；]|$)",s)
    if not m:return None
    axis=next(v for v in XYZ if str(v)==m[1]);uv=set(XYZ)-{axis}
    cone,a,b,c,d=map(_math,m.groups()[1:])
    if cone.free_symbols!=uv or cone.exp!=sp.S.Half:return None
    radial=sum(v*v for v in XYZ)
    if a!=radial or c!=radial or b.free_symbols or d.free_symbols:return None
    level1,level2=sorted((b,d),key=float)
    if level1.is_positive is not True or (level2-level1).is_positive is not True:return None
    q=sum(v*v for v in uv); co=cone.base.expand().coeff(next(iter(uv)),2)
    if not co or co.is_positive is not True or (cone.base-co*q).expand()!=0:return None
    return f"边界曲面: {_out(level1)} <= {_out(radial)} <= {_out(level2)}; {axis} >= {_out(cone)}", "取两球面之间且在锥内的一侧，只输出两片球面加锥壁构成的整个朝外壳体。"

def _open_box_surface(s):
    """Retain five faces when the statement physically removes one box wall."""
    if re.search(r"另|异面|再去|挖洞|两个面|若干|不同部位",s):return None
    m=re.search(r"[ΣS]\s*(?:为|是)\s*(?:立方体|长方体)\s*\{\s*\(x,y,z\)\s*[|∣]([^{}]{8,170})\}\s*"
                r"的(?:表面外侧|整个表面的外侧)\s*(?:去掉|去除)\s*([xyz])\s*[O0o]\s*([xyz])\s*面上"
                r"(?:的)?(?:那个|这一个)?(?:底面|侧面|顶面|面)(?=[。,.，;；]|$)",s)
    if not m or m[2]==m[3]:return None
    missing=next(v for v in XYZ if str(v) not in (m[2],m[3]))
    from .problem_parser import parse_problem
    conditions=normalize_math(m[1])
    ranges=_split(conditions)
    if len(ranges)!=3:return None
    data={}
    for r in ranges:
        lo,op,v,oq,hi=_comparison(r)
        if op!='<=' or oq!='<=' or v not in XYZ or v in data or (hi-lo).is_positive is not True or (lo.free_symbols|hi.free_symbols):
            return None
        data[v]=(lo,hi)
    if missing not in data:return None
    if data[missing][0].is_zero is True:sgn='-'
    elif data[missing][1].is_zero is True:sgn='+'
    else:return None
    return "边界曲面: "+"; ".join(ranges)+f"; 缺面:{missing}{sgn}","保留朝外的五个面；题面明确去掉坐标面上的那一面，不把开口补上。"

def _symbolic_box_face_shell(s):
    """Six explicit coordinate planes: preserve each bound and the outer skin."""
    if re.search(r"空心|挖去|缺口|部分|另|内部|某一面|投影|差集|不包含",s):return None
    m=re.search(r"[ΣS]\s*(?:为|是)\s*(?:由)?\s*平面\s*([^。]{10,170}?)\s*"
                r"所?围\s*成(?:的)?(?:立体|闭区域|立方体|长方体)\s*(?:的)?(?:整个边界曲面|整个表面|全表面|表面)"
                r"(?:的外侧)?(?=[。,.，；;]|$)",s)
    if not m:return None
    planes=[v.strip() for v in re.split(r"[,、，;]",m[1]) if v.strip()]
    if len(planes)!=6:return None
    regions={v:[] for v in 'xyz'}
    for p in planes:
        clause=re.fullmatch(r"([xyz])\s*=\s*([A-Za-z0-9.()+*/\-\s]+)",p)
        if not clause:return None
        v=_math(clause[2])
        if v.free_symbols&set(XYZ):return None
        regions[clause[1]].append(v)
    if any(len(v)!=2 for v in regions.values()):return None
    clauses=[]
    for axis,(p,q) in regions.items():
        delta=sp.simplify(p-q)
        if delta.is_zero is True:return None
        if delta.is_positive is True:lo,hi=q,p
        elif delta.is_negative is True:lo,hi=p,q
        elif delta.free_symbols:lo,hi=sp.Min(p,q),sp.Max(p,q)
        else:return None
        clauses.append(f"{_out(lo)} <= {axis} <= {_out(hi)}")
    return "边界曲面: "+"; ".join(clauses),"按明确给出的两侧坐标平面分别定六个面，只保留整个外壳。符号平面的先后由实际数值确定。"

def _first_octant_cone_shell(s):
    """The four real walls of a first-octant truncated cone, as a shell."""
    if re.search(r"挖去|另|截去|不包含|去除|截面面积|交线|空心|只取锥壁",s):return None
    m=re.search(r"由\s*平面\s*z\s*=\s*([0-9.]+)\s*[,、]\s*x\s*=\s*0\s*[,、]\s*y\s*=\s*0\s*"
                r"(?:与|和|及)\s*锥面\s*([^,。=]{2,55})\s*=\s*([^,。=]{2,55}?)\s*所围\s*(?:成的|成|的)?"
                r"立体\s*(?:的)?(?:在)?第一卦限(?:中|内)?(?:的)?部分\s*向外流(?:出)?(?:的)?流量[。.]?$",s)
    if not m:return None
    h,l,r=map(_math,m.groups())
    f=sp.expand(l-r)
    c=f.coeff(z,2)
    if c.is_nonzero is not True or c.free_symbols or h.is_positive is not True:return None
    coeff=sp.simplify(-f.coeff(x,2)/c)
    if coeff.is_positive is not True or sp.expand(f/c-z*z+coeff*(x*x+y*y))!=0:return None
    return (f"边界曲面: 0 <= z <= {_out(h)}; x >= 0; y >= 0; {_out(coeff*(x*x+y*y))} <= z^2",
            "先用第一卦限确定锥内半支，再保留三条截平面和锥壁构成的完整外边界。")

def _radial_cone_cylinder_patch(s):
    """A single bounded cone patch cut by a Cartesian cylinder."""
    if re.search(r"外部|外侧|内侧|挖去|全部边界|立体|方向|投影|另外|只取",s):return None
    atom=r"[A-Za-z0-9.^+*/(){}\sπ\\√-]+?"
    m=re.search(r"[ΣS]\s*(?:为|是|[:：])\s*锥面\s*z\s*=\s*("+atom+r")"
                r"\s*被\s*柱\s*面\s*("+atom+r")\s*=\s*("+atom+r")\s*所\s*(?:截|割下)(?:的)?部分"
                r"(?=[。.,，;；]|$)",s)
    if not m:return None
    cone,l,r=map(_math,m.groups())
    if cone!=sp.sqrt(x*x+y*y) or l!=x*x+y*y:return None
    v=next((v for v in (x,y) if r.coeff(v) and r==r.coeff(v)*v),None)
    if v is None:return None
    scale=sp.simplify(r/v)
    if scale.free_symbols&set(XYZ) or scale.is_zero is True or len(scale.free_symbols)>1:return None
    if scale.free_symbols and any(scale.subs(q,0)!=0 for q in scale.free_symbols):return None
    return (f"z = sqrt(x^2+y^2); x^2+y^2 <= {_out(r)}"+(f"; ({_out(scale)})^2 > 0" if scale.free_symbols else ""),
            "柱面围出唯一有界的锥面片，仅取锥壁，不补底，也不设定未知半径。")

def _rotated_lateral_segment(s):
    """Exact spatial segment rotation, with no artificial caps."""
    if re.search(r"交线|投影|去掉|挖去|另外|整块|全表面|闭区域|里面",s):return None
    coord=r"\(([^()]{5,80})\)"
    atom=r"[A-Za-z0-9.*/^+(){}\sπ\\-]+?"
    m=re.search(r"点\s*([A-Z])\s*"+coord+r"\s*(?:与|和|、)点?\s*([A-Z])\s*"+coord+
                r"\s*[,，]\s*[ΣS]\s*(?:是|为)\s*由\s*(?:直线|线段)\s*\1\s*\3\s*绕\s*(?:O)?([xyz])\s*轴旋转"
                r"(?:一周|一圈)而?成的旋转曲面\s*介于\s*平\s*面\s*\5\s*=\s*("+atom+r")\s*"
                r"(?:与|及|和|、|,)\s*(?:平\s*面\s*)?\5\s*=\s*("+atom+r")\s*之间(?:的)?部分的(外|内)侧"
                r"(?=[。.,，;；]|$)",s)
    if not m:return None
    A,B=_components(m[2],3),_components(m[4],3)
    k='xyz'.index(m[5]);axis=XYZ[k]
    if A[k]==B[k]:return None
    aa,bb=sorted(map(_math,(m[6],m[7])),key=float)
    # A declared line can extend past A, B, but a named segment cannot.
    base,end=sorted((A[k],B[k]))
    if (aa-base).is_nonnegative is not True or (end-bb).is_nonnegative is not True or (bb-aa).is_positive is not True:return None
    u,v=sp.symbols('u v',real=True)
    fraction=(v-A[k])/(B[k]-A[k])
    rad2=sp.expand(sum((A[i]+fraction*(B[i]-A[i]))**2 for i in range(3) if i!=k))
    tests=[aa,bb]
    q=rad2.coeff(v,2)
    if q.is_positive is True:
        turning=-rad2.coeff(v,1)/(2*q)
        if (turning-aa).is_nonnegative is True and (bb-turning).is_nonnegative is True:
            tests.append(turning)
    if not all(rad2.subs(v,w).is_positive is True for w in tests):return None
    r=sp.sqrt(rad2)
    out={axis:v,XYZ[(k+1)%3]:r*sp.cos(u),XYZ[(k+2)%3]:r*sp.sin(u)*(1 if m[8]=='外' else -1)}
    return ('; '.join([f'{key} = {_out(out[key])}' for key in XYZ]+['0 <= u <= 2*pi',f'{_out(aa)} <= v <= {_out(bb)}']),
            "按空间直线上每个真实高度的转动半径生成侧壁，保留内外方向，截平面只裁剪不补盖。")

def _bounded_cone_shell(s):
    """Only build end caps when the requested surface is the whole boundary."""
    if re.search(r"空心|截除|挖去|仅侧面|只求侧面积|部分之外|另取|反向",s):return None
    atom=r"[A-Za-z0-9.^*/+(){}\sπ\\√-]+?"
    m=re.search(r"[SΣ]\s*(?:为|是)\s*(?:由\s*)?(?:圆锥面|锥面)\s*([xyz])\s*=\s*("+atom+r")\s*"
                r"(?:与|及|和)\s*平面\s*\1\s*=\s*("+atom+r")\s*所围\s*(?:成|成的|的)?"
                r"(?:圆锥体|锥体|立体)(?:的)?(?:整个表面|表面|整个边界曲面)(?:的外侧)?"
                r"(?=[。.,，;；]|$)",s)
    if not m:return None
    axis=next(v for v in XYZ if str(v)==m[1]);uv=tuple(x for x in XYZ if x!=axis)
    r=sum(x*x for x in uv);root=_math(m[2]);h=_math(m[3])
    if root.free_symbols!=set(uv) or not root.is_Pow or root.exp!=sp.S.Half or h.is_positive is not True or h.free_symbols:return None
    coeff=root.base.expand().coeff(uv[0],2)
    if coeff.is_positive is not True or (root.base-coeff*r).expand()!=0:return None
    return f"边界曲面: 0 <= {axis} <= {_out(h)}; {_out(r)} <= {_out(axis*axis/coeff)}","题面要锥体整个外边界，所以同时保留真实平面盖和锥壁，而不是填充立体。"

def _parallel_cylinder_lateral(s):
    """A lateral cylinder between two parallel caps, without capping."""
    if re.search(r"整个表面|边界曲面|全表面|空心|旋转|投影|去掉|截取另|分别|内侧|外侧",s):return None
    atom=r"[A-Za-z0-9.^+*/(){}\sπ\\-]+?"
    m=re.search(r"[ΣS]\s*(?:是|为|取)\s*介于\s*平\s*面\s*([xyz])\s*=\s*("+atom+r")\s*(?:及|和|与|、|,)\s*"
                r"(?:平\s*面\s*)?\1\s*=\s*("+atom+r")\s*之间(?:的)?(?:圆\s*柱\s*面|椭圆\s*柱\s*面|柱\s*面)\s*"
                r"("+atom+r")\s*=\s*("+atom+r")\s*(?=[。.,，;；]|$)",s)
    if not m:return None
    cut1,cut2,X,Y=map(_math,m.groups()[1:])
    axis=next(a for a in XYZ if str(a)==m[1]);uv=tuple(a for a in XYZ if a!=axis)
    f=sp.expand(X-Y)
    if f.free_symbols&set(XYZ)!=set(uv) or _degree(f,*uv)!=2 or (cut1.free_symbols|cut2.free_symbols)&set(XYZ):return None
    H=sp.hessian(f,uv)
    if H[0,0].is_positive is not True or H.det().is_positive is not True:return None
    if cut1==cut2:return None
    if (cut2-cut1).is_positive is True:lo,hi=cut1,cut2
    elif (cut1-cut2).is_positive is True:lo,hi=cut2,cut1
    else:lo,hi=sp.Min(cut1,cut2),sp.Max(cut1,cut2)
    return f"{_out(f)} = 0; {_out(lo)} <= {axis} <= {_out(hi)}","两截平面限制轴向高度，只画柱面侧壁，不添加两个盖。"

def _symbolic_signed_cylinder_shell(s):
    """Whole centered cylinder whose cap constant is also a printed parameter."""
    if re.search(r"内侧|切去|挖去|空心|部分|第一卦限|另外|旋转",s):return None
    atom=r"[A-Za-z0-9.^+*/(){}\sπ\\-]+?"
    m=re.search(r"[ΣS]\s*(?:是|为)\s*由\s*(?:圆柱面|柱面|曲面)\s*("+atom+r")\s*=\s*("+atom+r")"
                r"\s*(?:及|与|和)\s*(?:两)?平\s*面\s*([xyz])\s*=\s*("+atom+r")\s*[,、及和与]\s*"
                r"(?:平面\s*)?\3\s*=\s*("+atom+r")\s*\(\s*([A-Za-z])\s*>\s*0\s*\)\s*所围\s*成"
                r"(?:的)?(?:立体|区域)表面的外侧(?=[。,.，;；]|$)",s)
    if not m:return None
    axis=next(v for v in XYZ if str(v)==m[3]);rad=sum(v*v for v in XYZ if v!=axis)
    f,rad2,a,b=map(_math,(m[1],m[2],m[4],m[5]))
    p=sp.Symbol(m[6],real=True)
    if f!=rad or rad2!=p*p or set((a,b))!={p,-p}:return None
    return (f"边界曲面: {_out(rad)} <= {p}^2; -{p} <= {axis} <= {p}; {p} > 0",
            "两个截面及柱壁是整个外表面，保留正半径参数；无参数值不预设大小。")

def _symbolic_half_lateral_cylinder(s):
    """An explicitly signed semicircular cylinder strip with known axial interval."""
    if re.search(r"整块|整个边界|立体|全表面|截走|去掉|折叠|投影|内侧|朝内",s):return None
    m=re.search(
        r"[ΣS]\s*(?:为|是)\s*(?:圆柱面|柱面)\s*([^=,。]{2,36})\s*=\s*([A-Za-z])\s*\^\s*2"
        r"\s*在\s*([xyz])\s*(<=|>=)\s*0\s*[,、]\s*([xyz])\s*(<=|>=)\s*0\s*的(?:两个|两)?卦限内"
        r"\s*被\s*平\s*面\s*([xyz])\s*=\s*0\s*(?:及|和|与)\s*(?:平\s*面\s*)?\7\s*=\s*([A-Za-z0-9.]+)"
        r"\s*所\s*截\s*下(?:的)?部分\s*[,，]?\s*(?:法向量的)?(?:指向|方向)?朝外[。.]?$",s)
    if not m:return None
    circle,a,side1,op1,side2,op2,axis,h=m.groups()
    if side1==side2 or axis not in (side1,side2):return None
    axial_op=op1 if axis==side1 else op2
    if axial_op!='>=':return None
    side,op=(side2,op2) if axis==side1 else (side1,op1)
    if a==h:return None
    k='xyz'.index(axis);u,v=sp.symbols('u v',real=True)
    cx,cy=XYZ[(k+1)%3],XYZ[(k+2)%3]
    if _math(circle)!=cx*cx+cy*cy:return None
    r=_math(a);height=_math(h)
    if height.is_positive is not True and not height.is_Symbol:return None
    if side==str(cx):
        lo,hi=(-sp.pi/2,sp.pi/2) if op=='>=' else (sp.pi/2,3*sp.pi/2)
    elif side==str(cy):
        lo,hi=(0,sp.pi) if op=='>=' else (-sp.pi,0)
    else:return None
    expr={cx:sp.Abs(r)*sp.cos(u),cy:sp.Abs(r)*sp.sin(u),XYZ[k]:v}
    conditions=[f"{a}^2>0"]
    if height.is_Symbol:conditions.append(f"{h}>0")
    return ('; '.join([f"{q} = {_out(expr[q])}" for q in XYZ]+[f"{_out(lo)} <= u <= {_out(hi)}",f"0 <= v <= {h}",*conditions]),
            "保持题面指定的半柱侧壁、截取高度和外法向，不填内部，也不补任何端盖。")

def _explicit_radius_family_shell(s):
    """Keep a printed scalar t distinct from the app's curve parameter t."""
    if re.search(r"内侧|挖去|截去|另外|除去|别的曲面",s):return None
    m=re.search(r"[ΣS]\s*([tT])\s*(?:是|为)\s*圆柱体\s*x\s*\^\s*2\s*\+\s*y\s*\^\s*2\s*"
                r"<=\s*\1\s*\^\s*2\s*\(\s*\1\s*>\s*0\s*\)\s*[,、]\s*"
                r"([0-9.]+)\s*<=\s*z\s*<=\s*([0-9.]+)\s*(?:的)?表面(?:的)?外侧(?=[。.,，;；]|$)",s)
    if not m:return None
    lo,hi=_math(m[2]),_math(m[3])
    if (hi-lo).is_positive is not True:return None
    return (f"边界曲面: x^2 + y^2 <= T^2; {_out(lo)} <= z <= {_out(hi)}; T > 0",
            "给出柱体整个外表面；在参数栏用 T 表示题面的长度 t，避免和曲线参数 t 混淆。",m[0])

def _cylinder_lateral_slice(s):
    """Certify two globally ordered planes over a circular cylinder."""
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"[ΣS]\s*(?:为|是)\s*(?:圆柱面|柱面)\s*("+atom+r")\s*=\s*("+atom+
                r")\s*被\s*平\s*面\s*("+atom+r")\s*=\s*("+atom+r")\s*(?:及|和|与|、|,)\s*(?:平面\s*)?"
                r"("+atom+r")\s*=\s*("+atom+r")\s*所\s*截\s*(?:得|下|出)?(?:的)?部分(?:的([外内])侧)?[。.]?$",s)
    if not m or re.search(r"去掉|外部|整个表面|边界曲面|截走|挖去|分别|另",s):return None
    a,b,c,d,e,f=map(_math,m.groups()[:6])
    if any(v.free_symbols-set(XYZ) for v in (a,b,c,d,e,f)):
        return None
    field=sp.expand(a-b)
    for i,axis in enumerate(XYZ):
        x0,y0=XYZ[(i+1)%3],XYZ[(i+2)%3]
        co=field.coeff(x0,2)
        if co.is_nonzero is not True or co.free_symbols:continue
        r2=-(field/co-x0*x0-y0*y0).expand()
        if r2.free_symbols or r2.is_positive is not True:continue
        cuts=[]
        for plane in (c-d,e-f):
            diff=sp.diff(plane,axis)
            if diff.free_symbols or diff.is_nonzero is not True:break
            cut=sp.expand(axis-plane/diff)
            if _degree(cut,x0,y0)>1 or cut.free_symbols-{x0,y0}:break
            cuts.append(cut)
        if len(cuts)!=2:continue
        offset,gap=sp.S.Zero,sp.expand(cuts[1]-cuts[0])
        radius=sp.sqrt(r2)
        extent=radius*sp.sqrt(gap.coeff(x0)**2+gap.coeff(y0)**2)
        offset=gap.subs({x0:0,y0:0})
        if offset.is_negative is True:
            cuts.reverse();offset=-offset
        if offset.is_positive is not True or (offset-extent).is_nonnegative is not True:continue
        u,v=sp.symbols('u v',real=True)
        # With the cyclic axis convention, d/du crossed with d/dv points
        # radially outward; negate the sine to obtain an inward winding.
        subs={x0:radius*sp.cos(u), y0:radius*sp.sin(u)*(-1 if m[7]=='内' else 1)}
        z0,z1=(q.subs(subs,simultaneous=True) for q in cuts)
        coords={**subs,axis:z0+v*(z1-z0)}
        return ("; ".join([f"{coord} = {_out(coords[coord])}" for coord in XYZ]+["0 <= u <= 2*pi","0 <= v <= 1"]),
                "仅保留两截平面之间的柱侧圆弧，不添加上下端盖，并按内外侧要求定向。")
    return None


def _quadratic_graph_pair_shell(s):
    """A named whole outward boundary, not one of its component graphs."""
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"[ΣS]\s*(?:为|是)\s*(?:由\s*)?("+atom+r")\s*=\s*("+atom+
                r")\s*(?:与|及|和|、|,)\s*("+atom+r")\s*=\s*("+atom+
                r")\s*所围\s*(?:成的|成|的)?(?:立体|空间区域)\s*(?:的)?(?:整个表面|边界曲面|外侧)[。.]?$",s)
    if not m or re.search(r"部分|挖去|另|区域外部|仅取|上半|下半",s):return None
    a,b,c,d=map(_math,m.groups())
    conditions=bounded_quadratic_graph_pair([sp.expand(a-b),sp.expand(c-d)])
    if conditions:
        # Prove true enclosing box from the positive quadratic gap. These
        # redundant bounds certify finiteness, not graphical caps.
        lower,upper=conditions
        axis=next(v for v in XYZ if str(v)==lower.split('>')[0].strip())
        uv=tuple(v for v in XYZ if v!=axis)
        lo,hi=_math(lower.split('>=')[1]),_math(upper.split('<=')[1])
        gap=sp.expand(lo-hi);H=sp.hessian(gap,uv)
        center=-H.inv()*sp.Matrix([sp.diff(gap,q).subs(dict.fromkeys(uv,0)) for q in uv])
        at=dict(zip(uv,center))
        level=-sp.simplify(gap.subs(at,simultaneous=True))
        outer=[]
        for j,v in enumerate(uv):
            rad=sp.sqrt(2*level*H.inv()[j,j])
            outer.append(f"{_out(center[j]-rad)} <= {v} <= {_out(center[j]+rad)}")
        def bound_g(g):
            Q=sp.hessian(g,uv)
            if Q.det().is_positive is not True or Q[0,0].is_positive is not True:
                return None
            c=-Q.inv()*sp.Matrix([sp.diff(g,q).subs(dict.fromkeys(uv,0)) for q in uv])
            return sp.simplify(g.subs(dict(zip(uv,c)),simultaneous=True))
        a0,b0=bound_g(lo),bound_g(-hi)
        if a0 is None or b0 is None or (-b0-a0).is_positive is not True:
            return None
        outer.append(f"{_out(a0)} <= {axis} <= {_out(-b0)}")
        return "边界曲面: "+"; ".join([*outer,*conditions]),"用二次差证明唯一有界区域，再取整个边界；坐标范围只是推导出的冗余限制。"
    return None

def _tangent_sphere_cone_charts(sphere,cone,up):
    """Exact upper-hemisphere charts for a sphere tangent to the cone apex."""
    f=sp.expand(sphere)
    cx,cy=-f.coeff(x,1)/2,-f.coeff(y,1)/2
    rad2=sp.expand(cx*cx+cy*cy)
    if rad2.free_symbols or rad2.is_positive is not True:
        return ()
    if sp.expand(f-(x*x+y*y+z*z-2*cx*x-2*cy*y))!=0:
        return ()
    cone=sp.expand(cone)
    a,b=cone.coeff(z,2),cone.coeff(x,2)
    if a.is_nonzero is not True or a.free_symbols or b.free_symbols:
        return ()
    if cone!=a*z*z+b*x*x+b*y*y:return ()
    slope2=-b/a
    if slope2.is_positive is not True:return ()
    cut=2*sp.atan(sp.sqrt(slope2))
    if cut.is_real is not True:return ()
    u,v=sp.symbols('u v',real=True)
    k=1+sp.cos(u)
    sy=-1 if up else 1
    # Reversing the azimuth traces the same patch with the opposite normal.
    X=sp.simplify(k*sp.cos(v)*(cx*sp.cos(v)-sy*cy*sp.sin(v)))
    Y=sp.simplify(k*sp.cos(v)*(cy*sp.cos(v)+sy*cx*sp.sin(v)))
    Z=sp.simplify(sp.sqrt(rad2)*sp.sin(u)*sp.cos(v))
    cart=f"x = {_out(X)}; y = {_out(Y)}; z = {_out(Z)}"
    return (f"{cart}; {_out(cut)} <= u <= pi; -pi/2 <= v <= pi/2",
            f"{cart}; 0 <= u <= {_out(cut)}; -pi/2 <= v <= pi/2")


def _explicit_selected_sphere_cut(s):
    """Select an expressly named side, preserving an independent normal."""
    # OCR can repeat the terminal action word across adjacent glyph boxes.
    # Collapse only the same word before one explicit normal, not choices.
    s=re.sub(r"([,，])\s*取\s*取\s*(?=[上下内外]侧\s*[。.]?$)",r"\1取",s)
    if re.search(r"分别|或者|及其|旋转|投影|交线|全表面|整个表面|挖去",s):
        return None
    m=re.search(r"(?:[ΣS]\s*(?:为|是|取|:)\s*|^)(上半球面|下半球面|球面)\s*"
                r"([^,，;；。]{5,110}?)\s*(?:[,，]\s*)?位于\s*"
                r"(圆柱面|柱面|圆锥面|锥面)\s*([^,，;；。]{5,110}?)\s*"
                r"(内侧|外侧|内部|外部|以内|以外)\s*(?:的)?(?:曲面)?(?:部分|区域)"
                r"(?:\s*[,，]\s*(?:法线(?:方向)?(?:为|朝|向)|取|法向[:：]?)\s*"
                r"(朝外|朝内|外侧|内侧|向上|向下|上侧|下侧|外|内|上|下))?\s*[。.]?$",s)
    if not m:
        return None
    sphere_name,eq,clip_name,cut,side,direction=m.groups()
    def poly(source):
        if source.count('=')!=1 or re.search(r'[<>≤≥]',source):raise ValueError()
        lhs,rhs=map(_math,source.split('='))
        return sp.expand(lhs-rhs)
    e=poly(eq)
    a=e.coeff(x,2)
    if a.is_nonzero is not True or a.free_symbols:return None
    d=sp.expand(e/a)
    if any(d.coeff(v,2)!=1 for v in XYZ):return None
    if _degree(d-x*x-y*y-z*z,*XYZ)>1:return None
    center={v:-d.coeff(v,1)/2 for v in XYZ}
    radius2=-d.subs(center,simultaneous=True)
    guards=[]
    if radius2.is_positive is not True:
        if not(radius2.is_Pow and radius2.exp==2 and radius2.base.is_Symbol):
            return None
        guards.append(f"{_out(radius2)} > 0")
    limits=[]
    if sphere_name!='球面':
        limits.append(f"z {'>=' if sphere_name=='上半球面' else '<='} {_out(center[z])}")
    raw=poly(cut)
    axis2=[raw.coeff(v,2) for v in XYZ]
    if '柱' in clip_name:
        if sum(k.is_negative is True for k in axis2)==2:
            raw,axis2=-raw,[-k for k in axis2]
        axes=[v for v,k in zip(XYZ,axis2) if k.is_positive is True and not k.free_symbols]
        if len(axes)!=2 or raw.free_symbols&set(XYZ)!=set(axes):return None
        if _degree(raw-sum(raw.coeff(v,2)*v*v for v in axes),*axes)>1:return None
        vertex={v:-raw.coeff(v,1)/(2*raw.coeff(v,2)) for v in axes}
        if (-raw.subs(vertex,simultaneous=True)).is_nonpositive is True:return None
    else:
        if sum(k.is_negative is True for k in axis2)==2:
            raw,axis2=-raw,[-k for k in axis2]
        axes=[v for v,k in zip(XYZ,axis2) if k.is_positive is True and not k.free_symbols]
        axial=[v for v,k in zip(XYZ,axis2) if k.is_negative is True and not k.free_symbols]
        if len(axes)!=2 or len(axial)!=1:return None
        if _degree(raw-sum(raw.coeff(v,2)*v*v for v in XYZ),*XYZ)>1:return None
        vertex={v:-raw.coeff(v,1)/(2*raw.coeff(v,2)) for v in XYZ}
        if raw.subs(vertex,simultaneous=True)!=0:return None
    if side.startswith("内") or side=="以内":
        limits.append(f"{_out(raw)} <= 0")
    else:
        limits.append(f"{_out(raw)} >= 0")
    if direction:
        if any(c in direction for c in "上下"):
            # On one hemisphere only, radial orientation agrees with
            # the required vertical sign throughout the open patch.
            if sphere_name=='球面':return None
            radial_out=('上' in direction)==(sphere_name=='上半球面')
        else:
            radial_out='外' in direction
        if sphere_name=='上半球面' and '锥' in clip_name:
            charts=_tangent_sphere_cone_charts(d,raw,radial_out)
            if charts:
                picked=charts[0 if side.startswith("内") or side=="以内" else 1]
                return picked,"按明示的锥面内外侧选择参数曲面，精确保留球面与锥面边界，并核对法向。"
        limits.append("法向:"+("外" if radial_out else "内"))
    formula="; ".join([f"{_out(d)} = 0",*limits,*guards])
    from .problem_parser import parse_problem
    try:
        spec=parse_problem(formula)
    except MissingParameterValues:
        pass
    else:
        if spec.kind!='surface' or not spec.inequalities:return None
    return formula,"按题干明示的截取内外侧保留球面片；曲面法向另行处理，不给截口加盖。"


def _declared_cartesian_set(s):
    """Keep literal Cartesian predicates separate from integral and answer prose."""
    # No guessing which of two sets should be modeled or picking a side of an
    # unrecognized Boolean union. Set-builder pipes are accepted only directly
    # after the variable tuple, not within integrands or absolute values.
    if re.search(r"并集|差集|补集|去掉|除去|挖去|只取|投影|作为边界的一部分|另一部分",s):
        return None
    declarations=list(re.finditer(r"(?<![A-Za-z])[ΩD]\s*=\s*\{\s*\(\s*([xyz]\s*(?:,\s*[xyz]\s*){2})\)\s*[|∣:：]\s*([^{}]{1,420})\}",s))
    if len(declarations)!=1 or len(re.findall(r"[ΩD](?:\s*\([^)]*\))?\s*=\s*\{",s))!=1:
        return None
    m=declarations[0]
    if re.split(r"\s*,\s*",m[1].strip())!=["x","y","z"]:
        return None
    before,after=s[:m.start()],s[m.end():].strip()
    if re.search(r"或|∪|∨|交集|仅",m[2]) or re.match(r"\s*(?:与|并且|且|及)\s*(?:平面|球面|圆柱|满足|[xyz]\s*[=<>])",after):
        return None
    if re.search(r"上半部分|第一[卦象]限|之内|截取|内部的部分|边界曲线",after):
        return None
    raw_body=re.sub(r"(?<=[,;，；])\s*。\s*(?=[+\-−xyz0-9])"," ",m[2].strip())
    connective=r"\\(?:land|wedge)(?![A-Za-z])|∧|且"
    if re.search(connective,raw_body):
        raw_body=re.sub(r"[,，;；]\s*(?=且)"," ",raw_body)
        joint=re.split(connective,raw_body)
        if any(not part.strip(" ,，;；\n") or not re.search(r"[<>≤≥]|\\(?:le|ge)",part) for part in joint):
            return None
        raw_body=";".join(joint)
    body=normalize_math(raw_body)
    if re.search(r"\)\s*[234](?![0-9.])",body):
        # A flattened exponent is visually ambiguous; never reinterpret
        # the closing bracket followed by a digit as multiplication.
        return None
    clauses=[]
    params=set()
    for part in _split(body):
        tokens=re.split(r"(<=|>=|<|>)",part)
        if len(tokens) not in (3,5):
            return None
        values=[_expression(x) for x in tokens[::2]]
        names=set().union(*(q.free_symbols for q in values))
        if not names & set(XYZ) or any(not re.fullmatch(r"[A-Za-z]",str(k)) for k in names-set(XYZ)):
            return None
        params.update(names-set(XYZ))
        if any(q.has(sp.zoo,sp.nan,sp.oo,-sp.oo) or q.is_real is False for q in values):
            return None
        # Do not simplify away denominator restrictions or strict inequalities.
        clauses.append(part.replace("**","^"))
    if not clauses or len(clauses)>12 or len(params)>6:
        return None
    # In a fully symbolic box, an isolated OCR "1" can be a lowercase l.
    # A geometry pipeline must not supply a numeric bound where the premise
    # may have supplied an unnamed parameter. Leave it for visual confirmation.
    if len(clauses)==3 and len(params)>=5 and re.search(r"(?<![A-Za-z0-9_.])1(?![A-Za-z0-9_.])",body):
        return None
    shell=bool(re.search(r"[ΣS]\s*(?:是|为|取)\s*[^。;；]{0,96}"+m[0][0]+
                         r"[^。;；]{0,52}(?:整个表面|全表面|整个边界曲面)\s*(?:的外侧)?[,，\s]*$",before))
    if not shell and re.search(r"边界曲面|整个表面|全表面|表面外侧|表面的外侧",before+after):
        return None
    formula=("边界曲面: " if shell else "")+"; ".join(clauses)
    from .problem_parser import parse_problem
    try:
        spec=parse_problem(formula)
    except MissingParameterValues as error:
        if not set(error.names)<={str(k) for k in params}:
            return None
    else:
        if spec.kind!=("surface" if shell else "solid") or not spec.inequalities:
            return None
    return formula,"只取集合括号里的几何限制，保留原有不等号；符号参数未给值时需手动填写。",body


def _shared_variable_radius_domain(s):
    """Keep one expressly named parametric-radius object apart from analysis tasks."""
    if re.search(r"挖去|去掉|并集|补集|内侧|另外|再截|另一个|另一部分|交线|半球|投影",s):return None
    # This optional shortcut must not make an empty or malformed OCR
    # candidate fatal to the regular transcript-and-correction workflow.
    if not s.strip() or not re.search(r"lim\s*t|t\s*(?:→|->)\s*0",s):return None
    try:
        normalized=normalize_math(re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",s)).replace("**","^")
    except (GeometryError,ValueError,TypeError,ArithmeticError,SyntaxError):
        return None
    if not re.search(r"lim\s*t|t\s*(?:→|->)\s*0",normalized):return None
    radial=r"x\s*\^\s*2\s*\+\s*y\s*\^\s*2"
    shell=list(re.finditer(r"[ΣS]\s*[_tₜ]*\s*(?:是|为)\s*圆柱体\s*"+radial+r"\s*<=\s*t\s*\^\s*2"
                         r"\s*(?:\(t\s*>\s*0\))?\s*[,，、]\s*([+\-]?\d+(?:\.\d+)?)\s*<=\s*z\s*<=\s*([+\-]?\d+(?:\.\d+)?)"
                         r"\s*(?:的)?表面(?:的)?外侧(?=[。.,，;；]|$)",normalized))
    balls=list(re.finditer(r"Ω\s*[_tₜ]*\s*[:：]\s*"+radial+r"\s*\+\s*z\s*\^\s*2\s*<=\s*t\s*\^\s*2\s*[。.]?$",normalized))
    cil=list(re.finditer(r"Ω\s*[_tₜ]*\s*[:：]\s*"+radial+r"\s*<=\s*t\s*\^\s*2\s*[,，、]\s*"
                       r"([+\-]?\d+(?:\.\d+)?)\s*<=\s*z\s*<=\s*([+\-]?\d+(?:\.\d+)?)"
                       r"\s*(?=[,，。.]\s*(?:求|试求|证明)|[。.]?$)",normalized))
    if len(shell)+len(balls)+len(cil)!=1:return None
    match=(shell+balls+cil)[0]
    trailing=normalized[match.end():]
    if (re.search(r"[ΩΣ]\s*(?:[_tₜ]*(?:[:：]|是|为))",trailing)
            or re.match(r"\s*[,，]?\s*(?:且|再|或|并且)\s*[xyz]\s*(?:[<>]=|=)",trailing)):
        return None
    if balls:
        f="x^2 + y^2 + z^2 <= T^2; T > 0"
    else:
        lo,hi=[_math(v) for v in match.groups()]
        if (hi-lo).is_positive is not True:return None
        f=("边界曲面: " if shell else "")+f"x^2+y^2 <= T^2; {_out(lo)} <= z <= {_out(hi)}; T > 0"
    return f,"题面指定的是一族区域；用 T 表示趋向零的半径 t。积分和极限不另外添加几何条件。",match[0]


def _literal_radius_family_ball(s):
    """The radius of a family of balls is a scalar, not an integration path."""
    if re.search(r"另一区域|球外|外部|空心|内侧|挖去|并集|差集|投影|半球|球面",s):return None
    matches=list(re.finditer(r"Ω\s*[:：]\s*x\s*\^\s*2\s*\+\s*y\s*\^\s*2\s*\+\s*z\s*\^\s*2"
                 r"\s*(<=|<)\s*t\s*\^\s*2\s*(?=[。.]?$|[。.]?\s*(?:求|试证|证明))",s))
    if len(matches)!=1:return None
    m=matches[0]
    return f"x^2 + y^2 + z^2 {m[1]} T^2; T^2 > 0","题面给出一族不同尺度的球域；程序参数 T 表示题面半径变量 t，不填数，也不从被积函数推形状。",m[0]

def _plain_cartesian_domain(s):
    """Retain a uniquely named domain and its literal inequalities."""
    if re.search(r"并集|去除|去掉|挖去|补集|不同情形|差集|仅取|另一区域|都满足|另一部分|区域外部|绕.*旋转",s):
        return None
    marks=list(re.finditer(r"(?<![A-Za-z])Ω\s*(?:[:：]|=\s*\(\s*x\s*,\s*y\s*,\s*z\s*\)\s*[|∣])",s))
    if len(marks)!=1:return None
    m=marks[0]
    front,body=s[:m.start()],s[m.end():]
    shell=bool(re.search(r"[ΣS](?:[A-Za-z_]+)?\s*(?:是|为)\s*(?:空间)?(?:立体|闭区域|圆柱体)?\s*$",front))
    shell_where=re.search(r"(?:的)?(?:整个边界曲面|全表面|整个表面|表面)(?:的外侧)?\s*(?:[。.]\s*|$)",body)
    if shell!=bool(shell_where):return None
    if shell_where:
        body=body[:shell_where.start()].strip().rstrip('}')
    else:
        end=re.search(r"(?:[}。；]|[,，]\s*(?:求|计算|证明|试证|其中|由此)|\s*的质心|\s*的体积)",body)
        if end:body=body[:end.start()]
    body=body.strip().strip(',').strip()
    if not body or len(body)>360 or re.search(r"[\u3400-\u9fff]|或|∪|∨|∩|\)\s*[2-9]",body):
        return None
    clauses=[];guards=[];allargs=set()
    def side(match):
        g=match[1]
        if re.fullmatch(r"[A-Za-z0-9.<>+=\s]+",g) and not re.search(r"(?<![A-Za-z])[xyz](?![A-Za-z])",g):
            guards.append(g.strip())
            return ''
        return match[0]
    body=re.sub(r"\(([^()]*[<>][^()]*)\)",side,body)
    parts=_split(normalize_math(body.replace('、',',')))
    if not 1<=len(parts)<=9:return None
    for word in parts:
        p=re.split(r"(<=|>=|<|>)",word)
        if len(p) not in (3,5) or '=' in ''.join(p[::2]):return None
        expressions=[_expression(t) for t in p[::2]]
        variables=set().union(*(x.free_symbols for x in expressions))
        if not variables&set(XYZ):return None
        if any(not re.fullmatch(r'[A-Za-z]',str(v)) or str(v) in 'tuv' for v in variables-set(XYZ)):
            return None
        clauses.append(word.replace('**','^'))
        allargs.update(variables-set(XYZ))
    for guard in guards:
        bits=re.split(r"<=|>=|<|>",guard)
        letters=set().union(*(_expression(v).free_symbols for v in bits))
        if not letters or not letters<=allargs:return None
    form=('边界曲面: ' if shell else '')+"; ".join(clauses+guards)
    from .problem_parser import parse_problem
    try:
        spec=parse_problem(form)
    except MissingParameterValues as e:
        if not set(e.names)<={str(v) for v in allargs}:return None
    else:
        if spec.kind!=("surface" if shell else "solid") or not spec.inequalities:return None
    return form,"把显式命名区域的约束与正文的积分分开；参数不代值，整个外表面也不误判成填充立体。",body

def _declared_planar_halfspace(s):
    """A declared planar open/closed region must remain planar, not extruded."""
    if re.search(r"曲面|空间|三重积分|投影|并集|交集|剩余区域|另一区域|交线|边界曲线|任意.+曲线",s):
        return None
    m=re.search(r"(?:验证|证明|设|记|考虑|在)[^。；]{0,10}?在?\s*([xy0-9.+\-*/^()\s]{1,40})"
                r"\s*(<=|>=|<|>)\s*([xy0-9.+\-*/^()\s]{1,40})\s*的"
                r"(?:开区域|闭区域|平面区域)\s*(?:内|上|中)?",s)
    if not m:return None
    p,q=_math(m[1]),_math(m[3])
    h=sp.expand(p-q)
    if not h.free_symbols or h.free_symbols-{x,y} or _degree(h,x,y)!=1:return None
    before,after=s[:m.start()],s[m.end():]
    if re.search(r"同时|且|并且|限制|还要|只在|除去|挖去|边界是|该区域满足",after[:80]) or re.search(r"只|除|其他",before):
        return None
    return f"z = 0; {_out(p)} {m[2]} {_out(q)}","只显示题面给出的二维定义域。没有确定的积分路径不代画；开边界保留严格不等式。",m[0]


def _declared_planar_inequality(s):
    """Turn a single explicitly declared planar domain into its planar patch."""
    if re.search(r"∪|并集|补集|去掉|挖去|投影|边界曲线|封闭曲线|的外部",s):
        return None
    m=re.search(r"(?:平面(?:上的)?|闭区域|区域)\s*D\s*[:：]\s*",s)
    if not m:return None
    left=s[:m.start()]
    if re.search(r"空间|三重积分|曲面",left) or re.search(r"另一个区域|另有区域|(?:Ω|D)\s*[:：=]",s[m.end():]):
        return None
    end=s[m.end():]
    decl=re.match(r"([A-Za-z0-9.+*/\-^<>=(){}π\s]+)(?=\s*(?:[,，。;；][\s]*(?:且|有|上|在|求|证|记|满足|设|$)|上有|上且|上满足|内有|内且|内满足|$))",end)
    if not decl:
        return None
    raw=decl[1].strip().strip('.')
    parts=re.split(r'(<=|>=|<|>)',raw)
    if len(parts)!=3:return None
    a,b=map(_math,parts[::2])
    if a.free_symbols|b.free_symbols!={x,y}:return None
    expr=sp.expand((a-b) if parts[1].startswith('<') else (b-a))
    if _degree(expr,x,y)!=2:return None
    H=sp.hessian(expr,(x,y))
    if H.is_positive_definite is not True:return None
    center=-H.inv()*sp.Matrix([sp.diff(expr,v).subs({x:0,y:0}) for v in (x,y)])
    if expr.subs(dict(zip((x,y),center)),simultaneous=True).is_negative is not True:
        return None
    return f"z = 0; {_out(expr)} {'<=' if '=' in parts[1] else '<'} 0", "按明示的平面区域及边界条件绘制平面片，不把偏导数或积分等式当作新限制。"

def _explicit_inequality_domain(s):
    """Preserve scope and scalar hypotheses of expressly written domain chains."""
    if re.search(r'并集|补集|去掉|挖去|另外|截去|投影|外侧|表面|另一部分|边界曲面|仅取',s):
        return None
    k=re.search(r'(?:其中\s*)?(?:闭区域\s*)?Ω\s*(?:是)?由\s*(?:不等式\s*)?(.{1,340}?)'
                r'\s*所(?:确定|围成)(?:的(?:闭)?区域)?\s*[。.]?\s*$',s,re.S)
    if not k:
        return None
    if re.search(r'或|∪|∨|∩|且不|[A-Za-z0-9]\s+[0-9]|\)\s*\d',k[1]):
        return None
    read=normalize_math(k[1].replace('且',',').replace('以及',',').replace('、',',').strip())
    if len(read)>420:
        return None
    clauses=_split(read)
    if not 1<=len(clauses)<=10:
        return None
    has_geometry=False
    params=set()
    for part in clauses:
       if re.search(r'(?<![<>])=(?!=)',part):return None
       toks=re.split(r'(<=|>=|<|>)',part)
       if not 3<=len(toks)<=9:return None
       vals=[_expression(word) for word in toks[::2]]
       names=set().union(*(w.free_symbols for w in vals))
       if any(not re.fullmatch(r"[A-Za-z]",str(k)) or str(k) in 'tuv' for k in names-set(XYZ)):
           return None
       params.update(names-set(XYZ))
       has_geometry=has_geometry or bool(names&set(XYZ))
    if not has_geometry:return None
    formula="; ".join(part.replace("**","^") for part in clauses)
    from .problem_parser import parse_problem
    try:
        spec=parse_problem(formula)
    except MissingParameterValues as exc:
        if not set(exc.names)<={str(v) for v in params}:return None
    else:
        if spec.kind!='solid' or not spec.inequalities:return None
    return formula,"将题干明确写出的区域不等式和参数前提原样交给公式解析，不把积分内部项当成几何限制。",k[1]


def _double_cone_and_cap(s):
    """A single perpendicular cap bounds exactly one truncated cone nappe."""
    if re.search(r'外侧|整个表面|边界曲面|交线|空心|去掉|部分|分别|两个锥面|公共部分|内部之外',s):
        return None
    m=re.search(r'(?:其中\s*)?(?:Ω\s*(?:为|是)?\s*)?由\s*(?:(?:锥面|圆锥面|曲面)\s*)?'
                r'([^,，、;；。=]{1,90})\s*=\s*([^,，、;；。=]{1,90}?)\s*(?:和|与|及|、|,)\s*(?:平面\s*)?'
                r'([xyz])\s*=\s*([^()\s,，、;；。=]{1,45})\s*(?:\(([^()]{1,105})\))?'
                r'\s*所\s*(?:围\s*成|围\s*住)(?:的)?(?:闭区域|立体|锥体)\s*[。.]?\s*$',s)
    if not m:return None
    u=next(q for q in XYZ if str(q)==m[3]); others=set(XYZ)-{u}
    e=sp.expand(_math(m[1])-_math(m[2]))
    ku=e.coeff(u,2)
    if not ku:return None
    a,b=sorted(others,key=str)
    kr=e.coeff(a,2)
    if not kr or sp.expand(e-ku*u*u-kr*(a*a+b*b))!=0:
        return None
    declared=[v.strip() for v in re.split(r'[,;]',m[5] or '') if v.strip()]
    allowed_symbols=e.free_symbols-set(XYZ)
    cap=_math(m[4]); allowed_symbols |= cap.free_symbols
    assumption={}
    for clause in declared:
        word=re.fullmatch(r'([A-Za-z])\s*([<>])\s*0',clause)
        if not word:return None
        orig=sp.Symbol(word[1],real=True)
        if orig not in allowed_symbols or orig in assumption:return None
        assumption[orig]=sp.Symbol(word[1],positive=True) if word[2]=='>' else sp.Symbol(word[1],negative=True)
    if cap.free_symbols&set(XYZ):return None
    ratio=sp.cancel(-ku/kr)
    if ratio.xreplace(assumption).is_positive is not True:return None
    h=cap.xreplace(assumption)
    if h.is_positive is True:limits=f'0 <= {u} <= {_out(cap)}'
    elif h.is_negative is True:limits=f'{_out(cap)} <= {u} <= 0'
    else:return None
    return '; '.join([limits,f'{_out(a*a+b*b)} <= {_out(ratio*u*u)}',*declared]),"由锥轴与截平面确定有界半支，保留锥内不等式和题面的参数约束。"


def _symbolic_triangular_graph_solid(s):
    """Two coordinate walls and one intercept plane choose a bounded triangle."""
    if re.search(r"表面|外侧|挖去|去掉|投影|另外|部分|交线",s):return None
    m=re.search(r"Ω\s*(?:为|是)?\s*由\s*([xyz])\s*=\s*([A-Za-z0-9.^*/+\-(){}\s]+?)\s*[,、]\s*(.+?)"
                r"\s*所围\s*成(?:的)?立体[。.]?$",s,re.S)
    if not m:return None
    axis=next(q for q in XYZ if str(q)==m[1]);uv=tuple(q for q in XYZ if q!=axis)
    top=_math(m[2]); lines=[v.strip() for v in re.split(r"[,、;]",m[3]) if v.strip()]
    if len(lines)!=4 or top.free_symbols!=set(uv) or _degree(top,*uv)!=2:return None
    try: fields=[sp.expand(_math(a)-_math(b)) for a,b in (k.split('=') for k in lines)]
    except ValueError:return None
    if set(XYZ)&set(fields)!=set(XYZ):return None
    row=next(e for e in fields if e not in XYZ)
    if axis in row.free_symbols:return None
    c0,c1=(row.coeff(v) for v in uv)
    if any(t.free_symbols or t.is_positive is not True for t in (c0,c1)):return None
    a=-row.subs(dict.fromkeys(uv,0))
    if not a.is_Symbol or row!=c0*uv[0]+c1*uv[1]-a:return None
    for i in uv:
        sub=top.coeff(i,2)
        if sub.is_positive is not True or sub.free_symbols:return None
    if (top-top.coeff(uv[0],2)*uv[0]**2-top.coeff(uv[1],2)*uv[1]**2).expand()!=0:return None
    return (f"{a}*{uv[0]} >= 0; {a}*{uv[1]} >= 0; {_out(a*(c0*uv[0]+c1*uv[1]))} <= {a}^2; "
            f"0 <= {axis} <= {_out(top)}; {a}^2 > 0",
            "两坐标平面和截距平面形成唯一投影三角形，按截距的实际正负选侧，未知数值不代填。")


def _signed_hemisphere_from_principal_graph(s):
    """Use a sphere equality on a hemisphere, so the equator isn't a derivative singularity."""
    if re.search(r"投影|挖去|去掉|截取|不含|另外|另一|卦限|象限",s):return None
    atom=r"[0-9.A-Za-z^²+*/()\s\-√]{6,110}?"
    f=r"([上下])半球面\s*z\s*=\s*("+atom+r")"
    normal=re.search(r"[ΣS]\s*(?:为|是|:)\s*"+f+
                     r"\s*的([上下])侧(?:\s*[,，]\s*([A-Za-z])\s*为大于\s*0\s*的常数)?\s*[。.]?$",s)
    volume=re.search(r"[ΩΩ]\s*(?:为|是|:)\s*"+f+r"\s*所围成的闭区域\s*[。.]*$",s)
    m=normal or volume
    if not m:return None
    graph=_math(m[2]);pol=sp.expand(graph*graph+x*x+y*y)
    if pol.free_symbols & set(XYZ):return None
    if graph.has(sp.Pow) and len([v for v in graph.atoms(sp.Pow) if v.exp==sp.S.Half and v.free_symbols & {x,y}])==1:
        base=next(v for v in graph.atoms(sp.Pow) if v.exp==sp.S.Half and v.free_symbols&{x,y})
        ratio=sp.simplify(graph/base)
        if ratio!=(1 if m[1]=='上' else -1):return None
    else:return None
    side=">=" if m[1]=='上' else "<="
    guard=""
    if pol.free_symbols:
        if len(pol.free_symbols)!=1:return None
        sym,=pol.free_symbols
        if pol!=sym*sym:return None
        named=m[4] if normal else None
        if named and named!=str(sym):return None
        guard=f"; {sym} > 0" if named else f"; {sym}^2 > 0"
    elif pol.is_positive is not True:return None
    op="<=" if volume else "="
    f=f"x^2+y^2+z^2 {op} {_out(pol)}; z {side} 0"+guard
    if normal:
        f+=f"; 法向:{'外' if m[3]==m[1] else '内'}"
        description="将半球图形改写为精确等价球面与半空间，保留赤道边界及指定法向，不添加封口。"
    else:
        description="题目明确要半球面围成的闭区域，保留球内及相应半空间，不把它只画成开口曲面。"
    return f,description,m[0]


def _explicit_hemisphere_shell_family(s):
    if re.search(r"去掉|挖空|仅取|据图|转到|投影|外侧|表面|交线|另",s):return None
    r=r"(?:√\s*\(([^()]+)\)|sqrt\s*\(([^()]+)\))"
    j=r"\s*(?:与|及|和|、|,)\s*"
    m=re.search(r"Ω\s*(?:是|为)?\s*由\s*z\s*=\s*"+r+j+r"z\s*=\s*"+r+
                r"\s*\(([^()]{3,28})\)"+j+r"z\s*=\s*0\s*所围\s*成(?:的)?立体[。.]?$",s)
    if not m:return None
    a,b=(_expression(normalize_math(t)) for t in (m[1] or m[2],m[3] or m[4]))
    R2,r2=sp.expand(a+x*x+y*y),sp.expand(b+x*x+y*y)
    if not (R2.is_Pow and r2.is_Pow and R2.exp==r2.exp==2 and R2.base.is_Symbol and r2.base.is_Symbol and R2.base!=r2.base):
        return None
    options=m[5].strip().replace(' ','')
    u,v=str(R2.base),str(r2.base)
    if options in (u+'>'+v+'>0','0<'+v+'<'+u):pass
    elif options in (v+'>'+u+'>0','0<'+u+'<'+v): R2,r2=r2,R2
    else:return None
    return (f'{_out(r2)} <= x^2+y^2+z^2 <= {_out(R2)}; z >= 0; {options}',
            "两张同心上半球面与其公共底平面围出上半球壳，半径的顺序来自题面而非行序。")


def _positive_sphere_cone_closure(s):
    if re.search(r"外部|去掉|截去|表面|交线|分别|另一部分",s):return None
    f=r"([A-Za-z0-9.^*/+\-(){}\sπ]+?)"
    m=re.search(r"Ω\s*(?:是|为)?\s*由\s*"+f+r"\s*=\s*"+f+
                r"\s*\(([A-Za-z])\s*>\s*0\)\s*(?:及|与|和|、|,)\s*"+f+
                r"\s*=\s*"+f+r"\s*\(含有\s*z\s*轴的部分\)\s*所围\s*成(?:的)?立体[。.]?$",s)
    if not m:return None
    a,b,c,d=map(_math,(m[1],m[2],m[4],m[5]))
    sphere,cone=sp.expand(a-b),sp.expand(c-d)
    rr=x*x+y*y
    k=sphere.coeff(z,2)
    if k.is_nonzero is not True or k.free_symbols:return None
    q=sp.expand((rr+z*z-sphere/k)/z)
    parameter=sp.Symbol(m[3],real=True)
    if q.free_symbols!={parameter}:return None
    if sp.simplify(q/parameter).is_positive is not True:return None
    if cone not in (rr-z*z,z*z-rr):return None
    return f"x^2+y^2+z^2 <= {_out(q*z)}; x^2+y^2 <= z^2; {parameter} > 0","球内且含正轴的锥内部分；球面方程本身保证高度非负。"

def _rotated_line_segment_solid(s):
    """Radius of the swept segment as a function of its axial coordinate."""
    if re.search(r"外侧|部分|截去|挖空|绕.+?两周|旋转半周|空心|另外|边界曲面|表面积",s):return None
    coord=r"\(([^()]{5,80})\)"
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"(?:设)?两点\s*([A-Z])\s*"+coord+r"\s*(?:与|和|、)\s*([A-Z])\s*"+coord+
                r"\s*的(?:连线|线段)\s*\1\s*\3\s*绕\s*([xyz])\s*轴\s*旋转\s*(?:一周|一圈)\s*(?:而)?形成(?:旋转面|曲面)\s*([ΣS])"
                r"\s*[,，。]?\s*求\s*(?:曲面)?\s*\6\s*(?:与|和)\s*平\s*面\s*\5\s*=\s*("+atom+r")"
                r"\s*[,，、及和与]\s*(?:平\s*面\s*)?\5\s*=\s*("+atom+r")\s*所围\s*(?:成)?(?:的)?立体(?:的体积)?[。.]?$",s)
    if not m:return None
    A,B=_components(m[2],3),_components(m[4],3)
    j='xyz'.index(m[5]);axis=XYZ[j]
    hlo,hhi=sorted(map(_math,(m[7],m[8])),key=lambda a:float(a))
    if hlo.free_symbols or hhi.free_symbols or (hhi-hlo).is_positive is not True or A[j]==B[j]:
        return None
    start,stop=sorted((A[j],B[j]),key=float)
    if (hlo-start).is_nonnegative is not True or (stop-hhi).is_nonnegative is not True:
        return None
    theta=(axis-A[j])/(B[j]-A[j])
    radial2=sp.expand(sum((A[i]+theta*(B[i]-A[i]))**2 for i in range(3) if i!=j))
    if radial2.is_zero is True:return None
    radial=sum(v*v for v in XYZ if v!=axis)
    return (f"{_out(hlo)} <= {axis} <= {_out(hhi)}; {_out(radial)} <= {_out(radial2)}",
            "按轴向高度对原线段插值；一周旋转的半径平方来自两条横向坐标，不把空间线段当平面母线。")


def _bounded_absolute_box_graph(s):
    """A graph and its level plus two absolute-coordinate walls bound a volume."""
    if re.search(r"外侧|表面|截去|挖去|去掉|部分|分别围成|公共区域",s):return None
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"由\s*(?:曲面|抛物面)\s*([xyz])\s*=\s*("+atom+r")\s*(?:和|与|及)\s*(?:平面)?\s*"
                r"\1\s*=\s*("+atom+r")\s*[,、]\s*\|([xyz])\|\s*=\s*("+atom+r")\s*[,、]\s*"
                r"\|([xyz])\|\s*=\s*("+atom+r")\s*(?:所)?围\s*成",s)
    if not m or len({m[1],m[4],m[6]})!=3:return None
    g,h,a,b=map(_math,(m[2],m[3],m[5],m[7]))
    x0,y0=(next(k for k in XYZ if str(k)==m[i]) for i in (4,6))
    if (g.free_symbols!={x0,y0} or any(q.free_symbols&set(XYZ) for q in (h,a,b)) or
        not g.is_polynomial(x0,y0) or _degree(g,x0,y0)!=2):return None
    gap=sp.expand(g-h)
    coeff=(gap.coeff(x0,2),gap.coeff(y0,2))
    if any(c.free_symbols or c.is_nonzero is not True for c in coeff):return None
    if sp.expand(gap-coeff[0]*x0*x0-coeff[1]*y0*y0)!=0:return None
    if (coeff[0]*coeff[1]).is_positive is not True:return None
    guards=[]
    for q in (a,b):
        if q.is_positive is True:continue
        if not q.is_Symbol:return None
        if q not in guards:guards.append(q)
    bounds=[f'-({_out(a)}) <= {m[4]} <= {_out(a)}',f'-({_out(b)}) <= {m[6]} <= {_out(b)}']
    z1,z2=(g,h) if coeff[0].is_negative is True else (h,g)
    return ("; ".join([*bounds,f'{m[1]} >= {_out(z1)}',f'{m[1]} <= {_out(z2)}',*(f'{q} > 0' for q in guards)]),
            "绝对值平面给出四条壁，验证整个投影上图形与平面的上下次序；未知边长不替填。")

def _sphere_graph_solid(s):
    """Recover a numeric bounded cap only when both named walls meet."""
    if re.search(r'空心|外部|去掉|挖去|边界曲面|表面积|投影|开口|多块',s):
        return None
    expr=r"[A-Za-z0-9.^*/+\-(){}\sπ√\\]+"
    m=re.search(r"上\s*(?:、|,)?\s*下\s*分别\s*(?:为|是)\s*球面\s*("+expr+r")\s*=\s*("+expr+
                r")\s*(?:与|和|及|、)\s*抛物面\s*z\s*=\s*("+expr+
                r")\s*(?:所)?围(?:成)?(?:的)?立体(?:的体积)?[。.]?$",s)
    if m:
        a,b,g=map(_math,m.groups())
        sphere=sp.expand(a-b)
        coeff=sphere.coeff(z,2)
        rad=x*x+y*y
        k=sp.expand(g).coeff(x,2)
        c=g.subs({x:0,y:0})
        if coeff.is_nonzero is not True or coeff.free_symbols or g.free_symbols-{x,y}:
            return None
        radius=sp.simplify(-(sphere/coeff-(rad+z*z)).expand())
        if radius.is_positive is not True or radius.free_symbols:
            return None
        if k.is_positive is not True or c.is_nonnegative is not True or g.expand()!=k*rad+c:
            return None
        if (radius-c*c).is_positive is not True:
            return None
        return (f'x^2+y^2+z^2 <= {_out(radius)}; z >= {_out(g)}',
                "球面上壁与抛物面下壁在非负高度唯一相交；取球内且在抛物面上方。")
    m=re.search(r"(?:由|[ΩD]\s*(?:为|是))\s*球面\s*z\s*=\s*(sqrt\s*\(.+?\)|√\s*\(.+?\))"
                r"\s*(?:与|和|及)\s*平面\s*z\s*=\s*("+expr+r")\s*(?:所)?围\s*(?:成|住)",s)
    if not m or re.search(r"且满足|另外|部分之外|还由|并由",s[m.end():]):
        return None
    g,h=map(_math,m.groups())
    if g.is_Pow and g.exp==sp.S.Half:
        r2=sp.expand(g.base+x*x+y*y)
        if not (r2.free_symbols or h.free_symbols) and h.is_nonnegative is True and (r2-h*h).is_positive is True:
            return (f'x^2+y^2+z^2 <= {_out(r2)}; z >= {_out(h)}',
                    "明确的上半球与水平截平面围出唯一球冠，保留端盖。")
    return None


def _components(source, n):
    parts=source.split(',')
    if len(parts)!=n:
        raise ValueError("invalid coordinate count")
    out=[_math(a) for a in parts]
    if any(p.is_real is not True or p.free_symbols for p in out):
        raise ValueError("not a known real point")
    return out


def _explicit_open_polyline(s):
    """An ordered 2D/3D polyline; unlike a polygon, do not add a closing edge."""
    if '折线' not in s or re.search(r'闭合|封闭|两条|另一条|延长|去掉|补上|投影|反向|反过来|连接顺序不定',s):
        return None
    point=r'\(([^()]{1,90})\)'
    sep=r'(?:[,、，]\s*(?:及|和|与)?|和|及|与)\s*(?:点\s*)?'
    ordered=re.search(r'(?:曲线\s*)?[ΓLC]\s*(?:为|是)\s*(?:有向)?折线\s*([A-Z]{3,7})'
                      r'\s*[,，]\s*(?:其中|这里)\s*([^()：:]{2,55}?)\s*(?:依次为|依次是|分别为|分别是)'
                      r'\s*(?:点\s*)?('+point+r'(?:'+sep+point+r'){2,6})\s*[。.]?\s*$',s)
    if ordered:
        labels=re.findall(r'[A-Z]',ordered[2])
        if ''.join(labels)!=ordered[1]:
            return None
        raw=re.findall(point,ordered[3])
        if len(raw)!=len(labels):return None
    else:
        end=re.search(r'(?:有向)?折线\s*[A-Z0]{0,7}\s*[。.]?\s*$',s)
        if not end:return None
        head=next(re.finditer(r'从\s*(?:点\s*)?[A-Z]?\s*'+point,s[:end.start()]),None)
        if not head:return None
        tail=s[head.end():end.start()].strip().removesuffix('的').strip()
        # "then along a straight line to" is the same open ordered leg;
        # only this local affirmative wording is rewritten, not extra geometry.
        tail=re.sub(r"[,，]\s*然后\s*再?沿直线\s*到", "，再到",tail)
        nodes=list(re.finditer(r'(?:[,，]\s*)?(?:再\s*)?到\s*(?:点\s*)?[A-Z]?\s*'+point,tail))
        if len(nodes)<2 or len(nodes)>6 or any(tail[a:b].strip() for a,b in zip([0]+[n.end() for n in nodes],[n.start() for n in nodes]+[len(tail)])):
            return None
        raw=[head[1],*[n[1] for n in nodes]]
    dims={len(p.split(',')) for p in raw}
    if dims not in ({2},{3}):return None
    dim=next(iter(dims))
    data=[tuple(_components(p,dim))+((0,) if dim==2 else ()) for p in raw]
    if len(set(data))!=len(data):
        return None
    param=sp.Symbol('t',real=True)
    coords=[]
    for j,name in enumerate('xyz'):
        v=[p[j] for p in data]
        diffs=[b-a for a,b in zip(v,v[1:])]
        f=v[0]+diffs[0]*param
        for i,(prior,current) in enumerate(zip(diffs,diffs[1:]),1):
            f+=(current-prior)*sp.Max(param-i,0)
        coords.append(f'{name} = {_out(f)}')
    return '; '.join(coords+[f'0 <= t <= {len(data)-1}']),"沿题面明确的顶点顺序逐段连接，保留起止点，不补画闭合边。"


def _explicit_closed_polyline(s):
    """Follow a published repeated-label order, without sorting or making a hull."""
    p=r"\(([^()]{3,65})\)"
    m=re.search(r"[ΓLC]\s*(?:为|是|:)\s*(?:有向)?闭折线\s*([A-Z](?:\s*[A-Z]){3,6})\s*[,，]\s*"
                r"(?:这里的|其中的?|已知)\s*([A-Z](?:\s*[、,，]\s*[A-Z]){2,5})\s*"
                r"(?:依次|分别)(?:为|是)\s*(?:点\s*)?("+p+r"(?:\s*[,，、]\s*(?:点\s*)?"+p+r"){2,5})"
                r"\s*[。.]?$",s)
    if not m:return None
    traversal=''.join(m[1].split())
    if traversal[0]!=traversal[-1] or len(set(traversal[:-1]))!=len(traversal)-1:return None
    if re.search(r"投影|去掉|反向|截取|加上",s[m.start():]):return None
    names=re.findall(r"[A-Z]",m[2]);raw=re.findall(p,m[3])
    if len(names)!=len(raw) or set(names)!=set(traversal[:-1]) or len(set(names))!=len(names):return None
    dims={len(q.split(',')) for q in raw}
    if dims not in ({2},{3}):return None
    n=next(iter(dims));lookup={k:tuple(_components(q,n))+((0,) if n==2 else ()) for k,q in zip(names,raw)}
    if len(set(lookup.values()))!=len(names):return None
    return _polygon_path([lookup[k] for k in traversal[:-1]]), "沿题面顶点的顺序逐段连接，并按重复的起点闭合；不改成凸包。",m[0]


def _ordered_symbolic_segment(s):
    """Recognize two *positions* and an explicit straight move between them."""
    if re.search(r"投影|延长|两段|折线|反向|再沿|再到|折返|路径无关|任意路径|截去|除去",s):
        return None
    point=r"(?:位置\s*|点\s*[A-Z]?\s*)?\(([^()]{1,85})\)"
    m=re.search(r"(?:从|自|由)\s*"+point+r"\s*沿直线\s*(?:移到|移动到|运动到|行至|到|至)\s*"
                +point+r"(?=\s*(?:[。.,，;；]|时|的(?:长度|功|距离)|$))",s)
    if not m:return None
    first,second=[re.split(r"[,，]\s*",v.strip()) for v in m.group(1,2)]
    if len(first)!=len(second) or len(first) not in (2,3):return None
    translation=str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789")
    def component(raw,name):
        a=raw.strip().translate(translation)
        if re.fullmatch(rf"[{name}{name.upper()}]\s*_?\s*[0-9]{{1,2}}",a):
            j=re.search(r"[0-9]+",a)[0];return sp.Symbol(name.upper()+j,real=True)
        # Named symbolic coordinates or fixed scalar expressions are allowed;
        # coordinate variables, derivative notation and arbitrary functions are not.
        if re.fullmatch(r"[A-Za-z]",a) and a not in "xyzuvt":
            return sp.Symbol(a,real=True)
        e=_math(a)
        if e.free_symbols or e.is_real is not True:return None
        return e
    ends=[[component(raw,name) for raw,name in zip(part,"xyz")] for part in (first,second)]
    if any(None in p for p in ends) or ends[0]==ends[1]:return None
    if len(first)==2:
        for v in ends:v.append(sp.S.Zero)
    t=sp.Symbol('t',real=True);a,b=ends
    diff=[w-v for v,w in zip(a,b)]
    valid=sp.Add(*(e**2 for e in diff))
    guards=f"; {_out(valid)} > 0" if valid.free_symbols else ""
    formula="; ".join([f"{name} = {_out(v+delta*t)}" for name,v,delta in zip("xyz",a,diff)]+["0 <= t <= 1"])
    return (formula+guards,"按题面起点和终点生成有向线段；下标坐标在参数框以 X1、Y1 等名称保留。",m[0])


def _explicit_short_segment(s):
    """The stated path is straight, so two directed endpoints suffice."""
    if re.search(r'延长|折线|截去|投影|经过第三点|上半|下半',s):
        return None
    point=r'(?:点\s*)?[A-Z]?\s*(\([^()]{1,75}\))'
    m=re.search(r'(?:其中\s*)?[LΓC]\s*(?:是|为|:)\s*(?:在\s*x[Oo0]y\s*面(?:内|上)\s*)?沿直线\s*'
                r'(?:从|由)\s*'+point+r'\s*到\s*'+point+r'\s*[。.]?\s*$',s,re.I)
    if not m:
        return None
    if re.search(r'x[Oo0]y\s*面',m[0],re.I) and any(p.count(',')!=1 for p in m.groups()):
        return None
    return _segment(f'其中 L 为从点 {m[1]} 到点 {m[2]} 的直线段。')


def _segment(s):
    # The path is certified by two explicit endpoints and the word “segment”.
    # An oriented interval follows the given order, including in three dimensions.
    s=s.translate(str.maketrans({'（':'(', '）':')', '，':','}))
    s=re.sub(r"\\[;,! ]", " ", s)
    point=r"(?:([A-Z])\s*)?\(([^()]+)\)"
    end=r"\s*(?:有向)?(?:直线段|一段直线|线段)\s*([A-Z]{2})?"
    reading=re.search(r"(?:连接|连结)\s*"+point+r"\s*(?:和|与|及|到|、|,)\s*"+point+
                      r"\s*(?:两点)?\s*(?:之间)?\s*(?:的)?"+end,s)
    if reading is None:
        reading=re.search(r"(?:从|自|由)\s*(?:点\s*)?"+point+r"\s*(?:到|至)\s*(?:点\s*)?"+point+r"\s*的"+end,s)
    if not reading or re.search(_MORE+r"|折线|延长|交点|投影|截去|截取|不含|除端点",s):
        return None
    # Do not silently ignore geometry between the subject and endpoints.
    # In particular, the two points alone do not verify a separate line equation.
    prefix=s[:reading.start()]
    line=re.search(r"直线\s*([A-Za-z0-9.^+*/(){}\\\s\-=]+?)\s*上\s*$",prefix)
    path_context=re.sub(r"曲线\s*积\s*分","",prefix)
    if line is None and re.search(r"(?:直线|曲线|沿|限制在)[^。；;]*$",path_context):
        return None
    if re.search(r"[。；;:\n]\s*(?:第\s*)?\([1-9][0-9]*\)",s):
        return None
    if not re.match(r"\s*(?:[，,]\s*(?=求|计算|则|其中密度|质点|[ρμ])|[。.;；：:]\s*(?:$|(?=求|计算|则))|$)",s[reading.end():]):
        return None
    a_label,a_coord,b_label,b_coord,named_segment=reading.groups()
    if named_segment and (not a_label or not b_label or named_segment!=a_label+b_label):
        return None
    n=a_coord.count(',')+1
    if n not in (2,3):
        return None
    a,b=[_components(q,n) for q in (a_coord,b_coord)]
    if a==b:
        return None
    if line is not None:
        if n!=3 or not _certify_cartesian_segment(line[1],a,b):
            return None
    if n==2:
        a.append(sp.S.Zero);b.append(sp.S.Zero)
    t=sp.Symbol('t',real=True)
    formula="; ".join([f"{name} = {_out(l+(r-l)*t)}" for name,l,r in zip("xyz",a,b)]+["0 <= t <= 1"])
    return formula,"把两端点线性连接，参数 t 取 0 到 1；不把线段延长成整条直线。"


def _certify_cartesian_segment(equation, start, finish):
    """For a symmetric line equation, require distinct affine axes and both points."""
    if equation.count('=')!=2:
        return False
    terms=[_math(q) for q in equation.split('=')]
    axes=set()
    for term in terms:
        if len(term.free_symbols)!=1 or not term.free_symbols<=set(XYZ):
            return False
        axis,=term.free_symbols
        if not sp.Poly(term,axis).total_degree()==1:
            return False
        axes.add(axis)
    if axes!=set(XYZ):
        return False
    for point in (start,finish):
        values=[term.subs(dict(zip(XYZ,point))) for term in terms]
        if not all(sp.simplify(v-values[0])==0 for v in values[1:]):
            return False
    return True


def _oriented_diamond(s):
    """Exact four-edge parameterization of a declared absolute-value contour."""
    atom=r"[0-9.*/+()\s-]+?"
    contour=r"\|\s*([xy])\s*\|\s*\+\s*\|\s*([xy])\s*\|\s*"
    # Require the explicit boundary, not a norm in the integrand or the full
    # region; the permitted direction text is separate from the equation.
    subject=r"(?:[LCΓ]\s*(?:为|是|取|:)|曲线\s*(?:为|是|:))\s*"
    full=r"(?=\s*(?:[。.;；]\s*$|$))"
    flat=re.search(subject+r"(?:平面区域\s*)?"+contour+
                   r"(=|<=|<)\s*("+atom+r")\s*(?:的\s*(正向|逆时针|顺时针)\s*边界(?:曲线)?|沿\s*(正向|逆时针(?:方向)?|顺时针(?:方向)?)\s*(?:一周)?)"+full,s)
    plane=None
    if flat:
        first,second,op,raw,directed_boundary,travel=flat.groups()
        if op!='=' and not directed_boundary:
            return None
        direction=directed_boundary or travel
    else:
        plane_atom=r"[xyz0-9.*/+()\s-]+?"
        spatial=re.search(subject+r"平面\s*("+plane_atom+r"="+plane_atom+r")\s*(?:与|和|及)\s*柱面\s*"+
                       contour+r"=\s*("+atom+r")\s*的交线\s*[,，]\s*从\s*z\s*轴\s*正向\s*(?:看去|往原点看)\s*[,，]\s*(?:[LCΓ]\s*)?(?:为|取|沿)\s*(逆时针|顺时针)(?:方向)?"+full,s)
        if not spatial:
            return None
        plane,first,second,raw,direction=spatial.groups()
    if first==second:
        return None
    radius=_math(raw)
    if radius.free_symbols or radius.is_positive is not True:
        return None
    t=sp.Symbol('t',real=True)
    px=radius*(sp.Abs(t-2)-1)
    py=radius*(sp.Abs(t-3)-sp.Abs(t-1)+t-2)
    if direction.startswith("顺时针"):
        py=-py
    pz=sp.S.Zero
    if plane is not None:
        a,b=plane.split('=',1)
        residual=sp.expand(_math(a)-_math(b))
        poly=sp.Poly(residual,*XYZ)
        v=poly.coeff_monomial(z)
        if poly.total_degree()!=1 or v.is_zero is not False or residual.free_symbols-set(XYZ):
            return None
        pz=-(residual-v*z).subs({x:px,y:py})/v
    formula="; ".join([f"{axis} = {_out(e)}" for axis,e in zip("xyz",(px,py,pz))]+["0 <= t <= 4"])
    return formula,"沿四条直线边闭合，并按所给顺序遍历。若有平面约束，沿平面抬升这条边界。"


def _polygon_path(vertices):
    # All corners land on the renderer's quality*8+1 sampling grid.
    if not 3<=len(vertices)<=6:
        raise ValueError("unsupported polygon corner count")
    times=(*range(len(vertices)), 4 if len(vertices)<=4 else 8)
    ts=sp.Symbol('t',real=True)
    pts=[sp.Matrix(p) for p in vertices+[vertices[0]]]
    slopes=[(b-a)/(end-begin) for a,b,begin,end in zip(pts,pts[1:],times,times[1:])]
    path=pts[0]+ts*slopes[0]
    for i,k in enumerate(times[1:-1],1):
        h=ts-k
        path+=(slopes[i]-slopes[i-1])*(h+sp.Abs(h))/2
    return "; ".join([f"{axis} = {_out(e)}" for axis,e in zip("xyz",path)]+[f"0 <= t <= {times[-1]}"])


def _polynomial_parameter_endpoints(s):
    """Use both printed coordinates to find the unique parameter at each endpoint."""
    point=r"(?:点\s*)?[A-Z]?\s*\(([^,，()]{1,25})[,，]([^,，()]{1,25})\)"
    atom=r"[A-Za-z0-9.^²³+*/()\-\s]{2,64}?"
    m=re.search(r"(?:其中\s*)?[LΓC]\s*(?:为|是|:)\s*(?:在\s*)?曲线\s*x\s*=\s*("+atom+
                r")\s*[,，、]\s*y\s*=\s*("+atom+r")\s*(?:上\s*)?(?:从|由)\s*"+point+
                r"\s*(?:到|至)\s*"+point+r"\s*的(?:一段)?弧(?:线)?\s*[。.]*$",s)
    if not m or re.search(r"空间|投影|反向|另取|再到|任意|绕轴|另外|部分|限制",s[:m.start()]):return None
    t=sp.Symbol("t",real=True);fields=[_math(h) for h in m.group(1,2)]
    if set().union(*(f.free_symbols for f in fields))!={t}:return None
    if any(not f.is_polynomial(t) or _degree(f,t)>3 for f in fields):return None
    def endpoint(raw):
        coordinates=_components(",".join(raw),2)
        ps=[sp.Poly(f-v,t) for f,v in zip(fields,coordinates)]
        common=sp.gcd(*ps)
        if common.degree()<1:return None
        roots=sp.roots(common)
        if sum(roots.values())!=common.degree() or any(z.is_real is None for z in roots):return None
        actual=[z for z in roots if z.is_real is True]
        if len(actual)!=1 or any(sp.simplify(f.subs(t,actual[0])-p)!=0 for f,p in zip(fields,coordinates)):return None
        return actual[0]
    a,b=endpoint(m.group(3,4)),endpoint(m.group(5,6))
    if a is None or b is None or a==b:return None
    lo,hi=sorted((a,b),key=float)
    arg=t if a==lo else lo+hi-t
    return ("; ".join([f"{name} = {_out(f.subs(t,arg))}" for name,f in zip("xy",fields)]
                      +["z = 0",f"{_out(lo)} <= t <= {_out(hi)}"]),
            "用两个坐标同时反求每个端点的唯一参数，再按题目先后次序保留中间弧段。",m[0])


def _polynomial_loop(text):
    """Exact closed curve between two explicit low-degree graph boundaries."""
    if re.search(r"内部|外部|取一段|连接|交点|投影|去掉|半平面|坐标轴|坐标面|沿直线|从[^。]{1,40}看",text):
        return None
    m=re.search(r"(?:[LΓC]\s*(?:是|为)\s*)?由\s*(?:直线|抛物线|曲线)\s*"
                r"([^,，、;；。=]{1,90})\s*=\s*([^,，、;；。=]{1,90}?)\s*(?:与|和|及|,)\s*(?:直线|抛物线|曲线)?\s*"
                r"([^,，、;；。=]{1,90})\s*=\s*([^,，、;；。=]{1,90}?)\s*所?围成\s*(?:的)?(?:平面)?(?:区域)?(?:的)?"
                r"(?:整个)?([正负]向)?\s*边界(?:曲线)?\s*[,，]?\s*(?:[(（]?(?:按|沿|取)?\s*(逆时针|顺时针)"
                r"\s*(?:方向|绕行|绕一周)?[)）]?)?\s*[。.]?\s*$",text)
    if not m:
        return None
    def graph(lhs,rhs):
        p,q=_math(lhs),_math(rhs)
        for dep,body in ((p,q),(q,p)):
            if dep not in (x,y):continue
            ind=y if dep==x else x
            if body.free_symbols-{ind} or not body.is_polynomial(ind) or _degree(body,ind)>2:continue
            return dep,ind,body
        return None
    first,second=graph(m[1],m[2]),graph(m[3],m[4])
    if not first or not second:
        return None
    dep,ind,f=first
    dep2,ind2,g=second
    equal=sp.expand(f-g if dep==dep2 else g.subs(ind2,f)-ind)
    if equal==0 or not equal.is_polynomial(ind) or _degree(equal,ind)>4:
        return None
    # Only simple, representable intersections. Don't discard extra real
    # intersections because they may bound another disconnected loop.
    p=sp.Poly(equal,ind)
    picked=sp.roots(p)
    if sum(picked.values())!=p.degree() or any(r.is_real is None for r in picked):
        return None
    roots=[r for r in picked if r.is_real is True and not r.free_symbols]
    if len(roots)!=2 or any(picked[r]!=1 for r in roots):
        return None
    a,b=sorted(roots,key=float)
    if (b-a).is_positive is not True or any(r.has(sp.CRootOf) for r in roots):
        return None
    u=sp.Symbol('u',real=True)
    i0=a+(b-a)*u
    i1=i0 if dep==dep2 else f.subs(ind,a)+(f.subs(ind,b)-f.subs(ind,a))*u
    agraph={ind:i0,dep:f.subs(ind,i0)}
    bgraph={ind2:i1,dep2:g.subs(ind2,i1)}
    if any(sp.simplify(agraph[v].subs(u,end)-bgraph[v].subs(u,end))!=0
           for v in (x,y) for end in (0,1)):
        return None
    def cross(q):
        return sp.integrate(sp.expand(q[x]*sp.diff(q[y],u)-q[y]*sp.diff(q[x],u)),(u,0,1))
    area=sp.simplify(cross(agraph)-cross(bgraph))
    if area.is_nonzero is not True or area.is_real is not True:
        return None
    direction1=None if not m[5] else m[5]=='正向'
    direction2=None if not m[6] else m[6]=='逆时针'
    if direction1 is not None and direction2 is not None and direction1!=direction2:
        return None
    ccw=direction2 if direction2 is not None else direction1 if direction1 is not None else True
    if ccw!=area.is_positive:
        agraph,bgraph=bgraph,agraph
    tt=sp.Symbol('t',real=True)
    zt=1-sp.Abs(tt-1)
    coords={}
    for v in (x,y):
        q,r=sp.div(sp.expand(bgraph[v]-agraph[v]),u-1,u)
        if sp.simplify(r)!=0:
            return None
        coords[v]=((agraph[v]+bgraph[v]).subs(u,zt)-(tt-1)*q.subs(u,zt))/2
    return (f"x = {_out(coords[x])}; y = {_out(coords[y])}; z = 0; 0 <= t <= 2",
            "求交点，沿两条真实曲线各走一遍闭合成边界，保留题面要求的方向。")


def _vertices_polygon_boundary(text):
    """The unique convex boundary when the printed vertices specify the shape."""
    if re.search(r"去掉|截去|内部|外部|零散|投影|部分|点在边上",text):
        return None
    atom=r"\([^()]{1,50}\)"
    m=re.search(r"(?:[LΓC]\s*(?:是|为)\s*)?(?:[三四五六七八3-8]\s*个)?顶点\s*(?:分别|依次)\s*(?:为|是)\s*"
                r"("+atom+r"(?:(?:\s*[,、，及和与]\s*)"+atom+r"){2,7})\s*(?:的)?"
                r"(三角形|正方形|长方形|矩形|凸多边形)\s*(?:区域)?(?:的)?(?:整个)?"
                r"(正向|负向|逆时针|顺时针)?\s*边界(?:曲线)?\s*[。.]?\s*$",text)
    if not m:
        return None
    points=[tuple(_components(pair,2)) for pair in re.findall(r"\(([^()]*)\)",m[1])]
    if len(points)!=len(set(points)) or len(points)!={'三角形':3,'正方形':4,'长方形':4,'矩形':4}.get(m[2],len(points)):
        return None
    points=sorted(points,key=lambda p:tuple(map(float,p)))
    def cross(a,b,c):
        return sp.simplify((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    def half(vertices):
        out=[]
        for p in vertices:
            while len(out)>1 and cross(out[-2],out[-1],p).is_positive is not True:
                out.pop()
            out.append(p)
        return out
    hull=half(points)[:-1]+half(points[::-1])[:-1]
    if len(hull)!=len(points):
        return None
    if m[2] in ('正方形','长方形','矩形'):
        edges=[sp.Matrix(b)-sp.Matrix(a) for a,b in zip(hull,hull[1:]+hull[:1])]
        if any(sp.simplify(e.dot(f))!=0 for e,f in zip(edges,edges[1:]+edges[:1])):
            return None
        if m[2]=='正方形' and sp.simplify(edges[0].dot(edges[0])-edges[1].dot(edges[1]))!=0:
            return None
    if m[3] in ('负向','顺时针'):
        hull=[hull[0],*hull[:0:-1]]
    return _polygon_path([(a,b,0) for a,b in hull]),"按题面顶点恢复凸多边形真实边界，并保留顺逆方向。"


def _first_quadrant_sector_boundary(s):
    """A resolved first-quadrant sector: two radii and the connecting arc."""
    if re.search(r'环形|空心|挖去|去掉|角平分线|外部|另一|第二象限|反向绕行',s):
        return None
    m=re.search(r'(?:[CLΓ]\s*(?:为|是)\s*)?(?:由)?圆周\s*([^,，、;；。=]+)\s*=\s*([^,，、;；。=]+?)'
                r'\s*[,，、]\s*(?:直线\s*)?([^,，、;；。]{1,70}?)\s*(?:及|和|与|[,，、])\s*'
                r'(?:直线\s*)?([^,，、;；。]{1,70}?)\s*在第\s*一象限(?:内)?\s*(?:所)?围成(?:的)?'
                r'扇形(?:区域)?(?:的)?(?:整个)?([正负]向)?边界(?:曲线)?\s*[,，]?\s*'
                r'(?:[(（]?(?:沿|按|取)?(逆时针|顺时针)(?:方向|绕行)?[)）]?)?\s*[。.]?\s*$',s)
    if not m:
        return None
    left,right=map(_math,(m[1],m[2]))
    if left!=x*x+y*y:
        return None
    if right.is_positive is True and not right.free_symbols:
        rad=sp.sqrt(right)
    elif right.is_Pow and right.exp==2 and right.base.is_Symbol:
        rad=sp.Abs(right.base)
    else:
        return None
    def theta(read):
        read=read.strip()
        if re.fullmatch(r'[xX]\s*轴',read):return sp.S.Zero
        if re.fullmatch(r'[yY]\s*轴',read):return sp.pi/2
        if read.count('=')!=1:return None
        a,b=map(_math,read.split('='))
        f=sp.expand(a-b)
        if f.free_symbols-set((x,y)) or not f.free_symbols or _degree(f,x,y)!=1 or f.subs({x:0,y:0})!=0:return None
        if f.coeff(y)==0:return sp.pi/2
        v=-f.coeff(x)/f.coeff(y)
        if v.is_nonnegative is not True:return None
        w=sp.atan(v)
        return sp.Float(float(w),17) if w.has(sp.atan) else w
    angles=[theta(q) for q in (m[3],m[4])]
    if None in angles:return None
    lo,hi=sorted(angles,key=float)
    if (hi-lo).is_positive is not True:return None
    o1=None if not m[5] else m[5]=='正向'
    o2=None if not m[6] else m[6]=='逆时针'
    if o1 is not None and o2 is not None and o1!=o2:return None
    forward=o2 if o2 is not None else o1 if o1 is not None else True
    t=sp.Symbol('t',real=True)
    w=t if forward else 3-t
    h1=(w-1+sp.Abs(w-1))/2
    h2=(w-2+sp.Abs(w-2))/2
    reach=rad*(w-h1-h2)
    beta=lo+(hi-lo)*(h1-h2)
    return f"x = {_out(reach*sp.cos(beta))}; y = {_out(reach*sp.sin(beta))}; z = 0; 0 <= t <= 3","按题面指定的象限及两条射线保留两段半径和圆弧，依次闭合。"


def _coordinate_polygon_boundary(text):
    """Three plane intercepts or two axis-aligned edges delimit a closed polygon."""
    s=re.sub(r"\\[;,! ]", " ",text)
    atom=r"[xyz0-9.^*/+(){}\s\\-]+?"
    base=r"(?:其中\s*|设\s*|^\s*)[ΓγLC]\s*(?:是|为|:|由)\s*"
    t=re.search(base+r"平面\s*("+atom+r"="+atom+r")\s*被\s*"
                r"(?:三(?:个)?坐标(?:平)?面)\s*(?:所)?截(?:出|得|成)的三角形的(?:整个)?边界(?:曲线)?",s)
    if t:
        tail=s[t.end():].strip()
        normal=r"[,，]\s*(?:它的|其)?正向与(?:这个|该)?平面三角形\s*(?:Σ|S)?\s*上侧的法向量之间符合右手(?:规则|定则)"
        direction=r"[,，]\s*从\s*z\s*轴正向\s*(?:看去|看)\s*[,，]?\s*沿\s*(逆时针|顺时针)(?:方向)?"
        if d:=re.fullmatch(direction+r"\s*[。.!？?]*",tail):
            sign=-1 if d[1]=='顺时针' else 1
        elif re.fullmatch(normal+r"\s*[。.!？?]*",tail) or re.fullmatch(r"[。.!？?]*",tail):
            sign=1
        else:
            return None
        a,b=t[1].split('=',1)
        denoms,domains=[],[]
        left,right=[_expression(normalize_math(v),denominators=denoms,domains=domains) for v in (a,b)]
        if denoms or domains:
            return None
        f=sp.expand(left-right)
        if f.free_symbols!=set(XYZ) or _degree(f,*XYZ)!=1:
            return None
        offset=-f.subs(dict.fromkeys(XYZ,0))
        if offset.is_zero is not False:
            return None
        v=[offset/f.coeff(a) for a in XYZ]
        positions=[(v[0],0,0),(0,v[1],0),(0,0,v[2])]
        projected=(v[0]*v[1]).is_positive
    else:
        m=re.search(base+r"(?:由)?\s*([xy])\s*=\s*("+atom+r")\s*[,、，]\s*"
                  r"([xy])\s*=\s*("+atom+r")\s*(?:及|与|和)\s*"
                  r"(?:两(?:条)?坐标轴|两个坐标轴|x轴(?:及|与|和)y轴)\s*(?:所)?围(?:成)?(?:的)?"
                  r"(正方形|长方形|矩形)(?:区域)?的(?:整个)?(正向|逆时针|顺时针)?边界(?:曲线)?"
                  r"\s*[。.!？?]*\s*$",s)
        if not m or m[1]==m[3]:
            return None
        limits={m[1]:_math(m[2]),m[3]:_math(m[4])}
        a,b=limits['x'],limits['y']
        if any(e.free_symbols or e.is_real is not True or e.is_zero is not False for e in (a,b)):
            return None
        if m[5]=='正方形' and sp.simplify(a*a-b*b)!=0:
            return None
        positions=[(0,0,0),(a,0,0),(a,b,0),(0,b,0)]
        sign=-1 if m[6]=='顺时针' else 1
        projected=(a*b).is_positive
    if projected is None:
        return None
    if bool(projected)!=(sign>0):
        positions=positions[:1]+positions[:0:-1]
    return _polygon_path(positions),"按截距确定顶点，逐条连接多边形边。题目指定方向时按正 z 方向的投影保留顺逆时针。"


def _box_plane_section(text):
    """Intersect a plane with the twelve edges of a fully specified 3D box."""
    s=re.sub(r"\\[;,! ]", " ",text)
    n=r"[0-9./+-]{1,32}"
    clause=r"("+n+r"\s*<=\s*[xyz]\s*<=\s*"+n+r")"
    atom=r"[xyz0-9.^*/+(){}\s\\-]+?"
    plane=r"平面\s*("+atom+r"="+atom+r")"
    bounds=clause+r"\s*[,，、;]\s*"+clause+r"\s*[,，、;]\s*"+clause
    subject=r"(?:其中|设)?\s*(?:曲线\s*)?[ΓγLC]\s*(?:为|是|:)\s*"
    box=r"(?:立方体|长方体|空间区域|闭区域)\s*"
    shape=r"\s*的(?:整个)?表面"
    a=re.search(subject+box+bounds+shape+r"\s*被\s*"+plane+r"\s*所截(?:出|得|成)?的(?:曲线|交线)",s)
    b=re.search(subject+box+bounds+shape+r"\s*(?:与|和|及)\s*"+plane+r"\s*的交线",s)
    m=a or b
    if not m: return None
    tail=s[m.end():].strip()
    sign,axis=1,None
    direction=re.fullmatch(r"[,，;；]?\s*(?:其方向为)?\s*从\s*([xyz])\s*轴正向看(?:去)?\s*[,，]?\s*(?:取|沿)?\s*(逆时针|顺时针)(?:方向)?\s*[。.!？?]*",tail)
    if direction:
        axis="xyz".index(direction[1])
        sign=-1 if direction[2]=='顺时针' else 1
    elif not re.fullmatch(r"(?:[。.!？?]*|[,，]\s*则\s*[|∫∮∬].*)",tail,re.S):
        return None
    by_axis={}
    for raw in m.groups()[:3]:
        lo,op,key,oq,hi=_comparison(raw)
        if key not in XYZ or key in by_axis or any(t.free_symbols or t.is_real is not True for t in (lo,hi)) or (hi-lo).is_positive is not True:
            return None
        by_axis[key]=(lo,hi)
    if '立方体' in m[0]:
        lengths={hi-lo for lo,hi in by_axis.values()}
        if len(lengths)!=1:
            return None
    p,q=m[4].split('=',1)
    denoms,domains=[],[]
    left,right=[_expression(normalize_math(v),denominators=denoms,domains=domains) for v in (p,q)]
    if denoms or domains:
        return None
    field=sp.expand(left-right)
    if _degree(field,*XYZ)!=1 or field.free_symbols-set(XYZ):
        return None
    normal=[field.coeff(k) for k in XYZ]
    if axis is None:
        axis=max(range(3),key=lambda i:abs(float(normal[i])))
    if normal[axis].is_zero is not False:
        return None
    box_ranges=[by_axis[key] for key in XYZ]
    keys=list(itertools.product(*box_ranges))
    values={v:sp.simplify(field.subs(dict(zip(XYZ,v)))) for v in keys}
    if not any(p.is_positive is True for p in values.values()) or not any(p.is_negative is True for p in values.values()):
        return None
    vertices={v for v,q in values.items() if q.is_zero is True}
    for u,v in itertools.combinations(keys,2):
        if sum(a!=b for a,b in zip(u,v))!=1 or (values[u]*values[v]).is_negative is not True:
            continue
        t=values[u]/(values[u]-values[v])
        vertices.add(tuple(sp.simplify(a+(b-a)*t) for a,b in zip(u,v)))
    if not 3<=len(vertices)<=6:
        return None
    j,k=(axis+1)%3,(axis+2)%3
    center=[sum(v[i] for v in vertices)/len(vertices) for i in (j,k)]
    vertices=sorted(vertices,key=lambda p:float(sp.atan2(p[k]-center[1],p[j]-center[0])))
    cycle=vertices+vertices[:2]
    for a,b,c in zip(cycle,cycle[1:],cycle[2:]):
        turn=(b[j]-a[j])*(c[k]-b[k])-(b[k]-a[k])*(c[j]-b[j])
        if turn.is_positive is not True:
            return None
    if sign==-1:
        vertices=vertices[:1]+vertices[:0:-1]
    return _polygon_path(vertices),"求平面与盒体各棱的交点，按题目指定的观察方向逐边连接。"


def _closed_intersection_text(text):
    # Exact declaration of two equations. Anything after the join must be
    # parsed as an observation/direction, not ignored clipping conditions.
    text=re.sub(r"\\[;,! ]", " ",text)
    atom=r"(?:sqrt|[xyz0-9.^*/+(){}\sπ\\√-])+"
    math=atom+r"\s*=\s*"+atom
    noun=r"(?:球面|锥面|平面|旋转抛物面|抛物面|曲面|柱面)?"
    m=re.search(r"(?:其中\s*|设\s*|^\s*)[ΓγLC]\s*(?:是|为|:|由)\s*"+noun+
                r"("+math+r")\s*(?:与|和|及)\s*"+noun+
                r"("+math+r")\s*(?:的|所确定的)?\s*交线",text)
    if not m:
        m=re.search(r"(?:其中\s*|设\s*|^\s*|(?=曲线))(?:曲线\s*)?[ΓγLC]\s*(?:是|为|[:：])\s*(?:圆周\s*)?"
                    r"("+math+r")\s*[,，;；]\s*("+math+r")(?=[,，;；。.]|$)",text)
    if not m:
        m=re.search(r"[ΓγLC]\s*(?:是|为)\s*用\s*平面\s*("+math+r")\s*截\s*球面\s*("+math+
                    r")\s*所(?:得|截)(?:的)?截痕",text)
    if not m:
        return None
    fields=[]
    for raw in m.groups():
        denoms, domains=[], []
        left,right=[_expression(normalize_math(term),denominators=denoms,domains=domains) for term in raw.split('=',1)]
        if denoms or any(op!='<=' or sp.simplify(c).is_nonpositive is not True for c,op in domains):
            return None
        f=sp.expand(left-right)
        if not f.free_symbols or f.free_symbols-set(XYZ) or sp.count_ops(f)>50:
            return None
        fields.append(f)
    return fields, text[m.end():].strip(), m.start()


def _circle_formula(center, u, v):
    t=sp.Symbol('t',real=True)
    return "; ".join([f"{axis} = {_out(a+b*sp.cos(t)+c*sp.sin(t))}"
             for axis,a,b,c in zip("xyz",center,u,v)]+["0 <= t <= 2*pi"])


def _viewed_numeric_intersection_parts(s):
    """Separate both exact equations from an explicit observation clause."""
    if re.search(r"半圆|部分|另一|分别|投影|不经过|且满足",s):
        return None
    atom=r"[A-Za-z0-9.^*+/(){}\sπ\-]+?"
    eq=atom+r"\s*=\s*"+atom
    p=r"(?:(?P<named>(?:空间)?曲线)\s*)?(?P<label>[ΓγA-Za-z])\s*(?:是|为|[:：])\s*(?:曲线|椭圆|圆周|由)?\s*"
    m=re.search(p+r"(?P<field_a>"+eq+r")\s*(?:与|和|及|[,，、])\s*(?P<field_b>"+eq+r")"
                r"\s*(?:(?:的|所确定的)?交线|\(椭圆\))?\s*[,，]\s*(?:若\s*)?(?:从|面对)\s*"
                r"(?:[O0o]\s*)?(?P<view>[xyz])\s*(?:轴)?\s*(?:的)?(?P<side>[正负])(?:方)?向\s*"
                r"(?:看过去|看去|向原点看|看)\s*[,，]?\s*"
                r"(?:(?:(?:空间)?曲线\s*)?(?:I\s+(?=[ΓγLC]))?(?P=label)|「|其|这(?:个)?(?:圆周|椭圆)|该(?:圆周|椭圆))?\s*"
                r"(?:的?方向)?\s*(?:为|是)?\s*(?:取|沿|按|依)?\s*"
                r"(?P<sense>逆时针|顺时针)(?:方向)?(?:的)?\s*[。.]?$",s)
    return m if m and (m["named"] or m["label"] in "ΓγLC") else None


def _exact_viewed_round_intersection(s):
    """Prove a whole numeric intersection and set its observed orientation."""
    m=_viewed_numeric_intersection_parts(s)
    if not m:return None
    fields=[]
    for raw in m.group("field_a","field_b"):
        left,right=map(_math,raw.split('=',1))
        f=sp.expand(left-right)
        if f.free_symbols-set(XYZ) or _degree(f,*XYZ) not in (1,2):return None
        fields.append(f)
    view=next(j for j,a in enumerate(XYZ) if str(a)==m["view"])
    side=1 if m["side"]=="正" else -1
    def round_base(f, a, b):
        k=f.coeff(a,2)
        if k.is_nonzero is not True or k!=f.coeff(b,2):return None
        residual=sp.expand(f-k*(a*a+b*b))
        if _degree(residual,a,b)>1:return None
        ca,cb=-residual.coeff(a,1)/(2*k),-residual.coeff(b,1)/(2*k)
        if ca.free_symbols or cb.free_symbols:return None
        return k,ca,cb
    for i,w in enumerate(XYZ):
        a,b=[axis for axis in XYZ if axis!=w]
        # Stop the contour sampler from clipping a complete cylinder-plane
        # ellipse to its default Cartesian plotting bounds.
        for cyl,plane in (fields,fields[::-1]):
            if w in cyl.free_symbols or _degree(plane,*XYZ)!=1:continue
            base=round_base(cyl,a,b)
            if base is None:continue
            k,ca,cb=base
            if sp.expand(cyl-k*((a-ca)**2+(b-cb)**2)).free_symbols:continue
            R2=-cyl.subs({a:ca,b:cb})/k
            cw=plane.coeff(w,1)
            if R2.is_positive is not True or cw.is_nonzero is not True:continue
            radius=sp.sqrt(R2); wa,wb=-plane.coeff(a,1)/cw,-plane.coeff(b,1)/cw
            cc={a:ca,b:cb,w:-plane.subs({a:ca,b:cb,w:0})/cw}
            uu={a:radius,b:0,w:radius*wa}; vv={a:0,b:radius,w:radius*wb}
            out=_certified_viewed_round(cc,uu,vv,fields,view,side,m["sense"])
            if out:return out
        # Two concentric round height graphs: subtract heights to obtain
        # a single positive squared radius before choosing clockwise sense.
        bases=[round_base(f,a,b) for f in fields]
        if None in bases or bases[0][1:]!=bases[1][1:]:continue
        ca,cb=bases[0][1:]; heights=[]
        rho=sp.Symbol('_r2',real=True)
        for f,(k,_,_) in zip(fields,bases):
            cw=f.coeff(w,1)
            if cw.is_nonzero is not True or cw.free_symbols:break
            rest=sp.expand(f-k*((a-ca)**2+(b-cb)**2)-cw*w)
            if rest.free_symbols:break
            heights.append(-(k*rho+rest)/cw)
        if len(heights)!=2:continue
        gap=sp.expand(heights[0]-heights[1]); rate=gap.coeff(rho)
        if rate.is_nonzero is not True:continue
        R2=-gap.subs(rho,0)/rate
        if R2.is_positive is not True:continue
        radius=sp.sqrt(R2)
        out=_certified_viewed_round({a:ca,b:cb,w:heights[0].subs(rho,R2)},
                                    {a:radius,b:0,w:0},{a:0,b:radius,w:0},fields,view,side,m["sense"])
        if out:return out
    return None



def _edge_on_observation_note(text):
    """A plane viewed along an in-plane axis defines no clockwise projection."""
    m=_viewed_numeric_intersection_parts(text)
    if not m:return ()
    try:
        for raw in m.group("field_a","field_b"):
            lhs,rhs=map(_math,raw.split('=',1))
            f=sp.expand(lhs-rhs)
            observed=XYZ["xyz".index(m["view"])]
            # A nonzero affine plane normal missing the observation axis
            # has zero signed projected area, even for a tilted plane.
            if not f.free_symbols or f.free_symbols-set(XYZ) or _degree(f,*XYZ)!=1 or f.coeff(observed,1)!=0:
                continue
            return (f"交线在平面 {_out(f)}=0 上，而从 {m['view']} 轴{m['side']}向看的方向平行于这个平面。投影退化，不能据此定义顺逆时针。",)
    except (GeometryError,ValueError,TypeError,ArithmeticError,sp.PolynomialError):
        pass
    return ()


def _certified_viewed_round(center,u,v,fields,view,side,sense):
    c=sp.Matrix([center[a] for a in XYZ]); uu=sp.Matrix([u[a] for a in XYZ]); vv=sp.Matrix([v[a] for a in XYZ])
    n=sp.simplify(side*uu.cross(vv)[view])
    if (n.is_positive is not True) and (n.is_negative is not True):return None
    if (n.is_positive is True)!=(sense=='逆时针'):vv=-vv
    t=sp.Symbol('t',real=True)
    rr=c+uu*sp.cos(t)+vv*sp.sin(t)
    if any(sp.trigsimp(f.subs(dict(zip(XYZ,rr)),simultaneous=True))!=0 for f in fields):
        return None
    return _circle_formula(c,uu,vv),"严格保留完整交线；参数化同时满足两条等式并按观察轴核对绕行方向。"


def _qualified_viewed_intersection(s):
    """Recognize an observation clause only after two explicitly scoped equations."""
    m=re.search(r"[ΓLCS]\s*(?:为|是|[:：])\s*(圆周|椭圆)\s*([^。；;]{5,220}?)"
                r"\s*[,，]\s*(?:若\s*)?从\s*([xyz])\s*轴(?:的)?正向\s*"
                r"(?:看去|向原点看|看)\s*[,，]\s*(?:这(?:个)?|该)\s*\1\s*"
                r"(?:的方向)?\s*(?:为|是)?\s*(?:取|沿|按)?\s*(逆\s*时\s*针|顺\s*时\s*针)"
                r"(?:\s*方向)?\s*[。.]?$",s)
    if not m or m[2].count("=")!=2:return None
    observed=''.join(m[4].split())
    # Change only the join between equations, not commas in parameter guards.
    sep=re.search(r"[、,，]",m[2])
    if not sep:return None
    fields=m[2][:sep.start()]+','+m[2][sep.end():]
    follow=f",从{m[3]}轴正向看去,取{observed}方向"
    for label,fn in ((m[1],_symbolic_plane_cut_round_family),("圆周",_sphere_plane_circle),("圆周",_axisymmetric_intersection)):
        if label!=m[1]:continue
        received=fn(f"其中Γ为{label}{fields}"+follow)
        if received:return received[0],received[1],m[0]
    return None


def _symbolic_plane_cut_round_family(s):
    """Parametrize a complete centered sphere/cylinder cut by one plane."""
    if re.search(r"半圆|部分|投影|旋转|两圈|外部|另取|以及其他|裁剪",s):return None
    atom=r"[A-Za-z0-9.*/^+(){}\sπ\\-]+?"
    m=re.search(r"[ΓLCS]\s*(?:为|是|[:：])\s*(?:圆周|圆|椭圆)?\s*(?:\{\s*)?("+atom+r")"
                r"\s*=\s*("+atom+r")\s*[,;、]+\s*("+atom+r")\s*=\s*("+atom+r")\s*"
                r"(?:\(([^()]{1,75})\))?\s*}?\s*"
                r"(?=(?:[,。.]?\s*从|[。.]?\s*$))",s,re.S)
    if not m:return None
    a,b,c,d=map(_math,m.groups()[:4])
    radius=b
    if not (radius.is_Pow and radius.exp==2 and radius.base.is_Symbol):return None
    name=radius.base
    direction=re.fullmatch(r"[,。.]?\s*从\s*([xyz])\s*轴(?:的)?正向\s*(?:看去|看)\s*"
                  r"[,，]?\s*(?:(?:这(?:个)?|该)?(?:圆周|圆|椭圆)(?:的方向)?)?\s*"
                  r"(?:沿|为|是|取)\s*(逆时针|顺时针)(?:方向)?[。.]?",s[m.end():].strip())
    if not direction and s[m.end():].strip(" 。."):return None
    if not direction and not re.search(r"\bds\b|弧长",s[:m.start()]):return None
    guards=[];pos={}
    for cl in re.split(r'[,;]',m[5] or ''):
        if not cl.strip():continue
        p=re.fullmatch(r"\s*([A-Za-z])\s*>\s*0\s*",cl)
        if not p:return None
        v=sp.Symbol(p[1],real=True);pos[v]=sp.Symbol(p[1],positive=True);guards.append(v)
    plane=sp.expand(c-d)
    if _degree(plane,*XYZ)!=1:return None
    if a==x*x+y*y+z*z:
        normal=sp.Matrix([plane.coeff(a) for a in XYZ])
        if (plane.subs(dict.fromkeys(XYZ,0))!=0 or normal.free_symbols or normal.dot(normal).is_positive is not True):return None
        amp=name if name in pos else sp.Abs(name)
        e=sp.eye(3);u=next((n for i in range(3) if (n:=normal.cross(e[:,i])).dot(n).is_positive is True),None)
        if u is None:return None
        u=u/sp.sqrt(u.dot(u))*amp
        v=normal.cross(u)/sp.sqrt(normal.dot(normal));center=(0,0,0)
    elif a==x*x+y*y:
        kz=plane.coeff(z)
        if kz.xreplace(pos).is_nonzero is not True:return None
        if name not in pos:return None
        expr=sp.expand(z-plane/kz)
        if z in expr.free_symbols or (plane.free_symbols-set(XYZ))-set(pos):return None
        center=(0,0,expr.subs({x:0,y:0}))
        u=sp.Matrix([name,0,name*expr.coeff(x)])
        v=sp.Matrix([0,name,name*expr.coeff(y)])
    else:
        return None
    if direction:
        sign=u.cross(v)['xyz'.index(direction[1])]
        if a==x*x+y*y+z*z:
            # The defining nonzero radius multiplies area by a positive
            # square. Prove the unit frame sign independently of the scale.
            sign=sp.simplify(sign/(amp*amp))
        sign=sign.xreplace(pos)
        if sign.is_positive is not True and sign.is_negative is not True:return None
        if (sign.is_positive is True)!=(direction[2]=='逆时针'):v=-v
    text=_circle_formula(center,u,v)
    checks=[f"{g}>0" for g in guards]
    if name not in pos:checks.append(f"{name}^2>0")
    return '; '.join([text,*checks]),"根据题面两曲面的交线求完整截圆或截椭圆；保留观察方向和符号参数。",m[0]

def _radial_single_cap_boundary(s):
    """Trace a unique circular rim; do not fill the capped patch."""
    if re.search(r"交线以外|任意曲面|更换方向|外法向|内法向|两个平面|另一|投影",s):return None
    atom=r"[A-Za-z0-9.^*/+(){}\sπ\\√-]+?"
    m=re.search(r"[ΓLC]\s*(?:是|为)\s*(?:抛物面|锥面|球面|曲面)\s*("+atom+r")\s*=\s*("+atom+
                r")\s*被\s*平\s*面\s*z\s*=\s*("+atom+r")\s*截\s*(?:下|得)"
                r"(?:的)?(?:一块|一张)?(?:光滑)?曲面\s*[ΣS]?\s*的边界(?=[。,.，；;]|$)",s)
    if not m:return None
    a,b,h=map(_math,m.groups())
    if h.free_symbols:return None
    equation=sp.expand(a-b)
    k=equation.coeff(z)
    if k.is_nonzero is not True or k.free_symbols:return None
    eq=sp.expand(equation.subs(z,h))
    rad=eq.coeff(x,2)
    if rad.is_nonzero is not True or rad.free_symbols:return None
    R2=sp.simplify(x*x+y*y-eq/rad)
    if R2.free_symbols or R2.is_positive is not True:return None
    rr=sp.sqrt(R2)
    sign=-1 if re.search(r"(?<!逆)顺时针",s) else 1
    return _circle_formula((0,0,h),(rr,0,0),(0,sign*rr,0)), "截平面与曲面定义唯一的圆周；题面只取边界，输出曲线而不是填充圆盘。",m[0]

def _axisymmetric_intersection(s):
    decoded=_closed_intersection_text(s)
    if decoded is None:
        return None
    fields,tail,start=decoded
    direction=re.fullmatch(
        r"[,，。;；]?\s*(?:取[ΓγLC]的方向为|其方向为)?\s*(?:若)?\s*(?:面对|从)\s*z\s*轴(?:的)?正向\s*"
        r"(?:看去|(?:向|往)(?:坐标)?原点看(?:去)?|看)\s*[,，]?\s*(?:[ΓγLC]\s*|(?:这|该)圆周\s*)?(?:为|是|取|沿)?\s*"
        r"(逆时针|顺时针)(?:方向)?\s*[。.!？?]*",tail)
    if not direction and not tail.strip(" 。."):
        direction=re.search(r"\(\s*从\s*z\s*轴(?:的)?正向(?:看去|看)\s*[ΓγLC]\s*(?:依|取|沿|为)\s*(逆时针|顺时针)(?:方向)?\s*\)",s[:start])
    if not direction:
        return None
    rho=sp.Symbol("_radius",real=True,nonnegative=True)
    cylindrical=[]
    for field in fields:
        radial=sp.simplify(field.subs({x:rho,y:0}))
        if sp.simplify(field-radial.subs(rho,sp.sqrt(x*x+y*y)))!=0:
            return None
        cylindrical.append(radial)
    for i,field in enumerate(cylindrical):
        dz=sp.diff(field,z)
        if dz.is_zero is not False or dz.free_symbols:
            continue
        height=sp.simplify(-field.subs(z,0)/dz)
        other=sp.simplify(cylindrical[1-i].subs(z,height))
        try:
            poly=sp.Poly(other,rho,domain=sp.QQ)
        except (sp.PolynomialError,sp.polys.polyerrors.CoercionFailed):
            continue
        if not 1<=poly.degree()<=4:
            return None
        exact=sp.roots(poly)
        if sum(exact.values())!=poly.degree():
            continue
        if any(r.is_real is None or r.is_real is True and r.is_nonnegative is None for r in exact):
            continue
        roots=[r for r in exact if r.is_nonnegative is True]
        if len(roots)!=1 or roots[0].is_positive is not True:
            return None
        radius=roots[0]
        level=sp.simplify(height.subs(rho,radius))
        if level.is_real is not True or level.is_finite is not True:
            return None
        if any(sp.simplify(f.subs({rho:radius,z:level}))!=0 for f in cylindrical):
            return None
        sign=1 if direction[1]=='逆时针' else -1
        return (_circle_formula((0,0,level),(radius,0,0),(0,sign*radius,0)),
                "先验证两旋转曲面只有一个正半径交圈，再按题目从正 z 方向所见的转向取参数。",s[start:])
    return None


def _sphere_plane_circle(s):
    decoded=_closed_intersection_text(s)
    if decoded is None:
        return None
    fields,tail,start=decoded
    directed=re.fullmatch(r"[,，]?\s*(?:其方向为)?\s*从\s*([xyz])\s*轴(?:的)?正向\s*"
             r"(?:看去|(?:向|往)(?:坐标)?原点看(?:去)?|看)\s*[,，]?\s*(?:沿|取|为|是)?\s*(逆时针|顺时针)(?:方向)?[。.]?",tail)
    if not directed and not re.fullmatch(r"[。.!？?]*",tail):
        return None
    for sphere,plane in (fields,fields[::-1]):
        d=sphere.coeff(x,2)
        if d.is_zero is not False or _degree(plane,*XYZ)!=1:
            continue
        remainder=sp.expand(sphere-d*(x*x+y*y+z*z))
        if _degree(remainder,*XYZ)>1:
            continue
        center=sp.Matrix([-remainder.coeff(a)/(2*d) for a in XYZ])
        radius2=sp.simplify(center.dot(center)-remainder.subs(dict.fromkeys(XYZ,0))/d)
        normal=sp.Matrix([plane.coeff(a) for a in XYZ])
        nn=sp.simplify(normal.dot(normal))
        delta=sp.simplify((normal.dot(center)+plane.subs(dict.fromkeys(XYZ,0)))/nn)
        q=sp.simplify(radius2-delta**2*nn)
        if q.is_positive is not True:
            return None
        center=center-delta*normal
        e=sp.eye(3)
        u=next((c for i in range(3) if (c:=normal.cross(e[:,i])).dot(c).is_positive is True),None)
        if u is None:
            return None
        u=u/sp.sqrt(u.dot(u))
        v=normal.cross(u)/sp.sqrt(nn)
        if directed:
            head=normal['xyz'.index(directed[1])]
            if head.is_zero is not False:return None
            if (head.is_positive is True)!=(directed[2]=='逆时针'):v=-v
        return _circle_formula(center,sp.sqrt(q)*u,sp.sqrt(q)*v),"按精确球心投影和截圆半径建立参数式，同时保留指定观看方向。",s[start:]
    return None


def _bounded_area_from_named_closed_conic(s):
    """An area request is filled; a generic curve request is not."""
    prefix=r"求曲线所围成的平面区域\s*[:：]\s*"
    direct=re.search(r"求曲线\s*(x\s*=[^。]{5,180}?)\s*\(([^()]{5,40})\)\s*所围成(?:的)?平面图形的面积\s*[。.]?$",s)
    if direct:
        lo,one,param,two,hi=_comparison(direct[2])
        if (one,two) not in (("<=","<="),("<","<="),("<=","<"),("<","<")) or str(param) not in ("t","u","v") or sp.simplify(hi-lo-2*sp.pi)!=0:
            return None
        s="求曲线所围成的平面区域：星形线 "+direct[1]
    if not re.search(prefix,s) or re.search(r"旋转|交线|部分|另外|挖|截取|空心|上半|下半|象限|卦限|两个圆",s):
        return None
    tail=r"(?:所围\s*成(?:的)?图形的面积)?\s*[。.]*$"
    amp=r"([A-Za-z]|[+-]?(?:\d+(?:\.\d+)?))"
    n=r"(?:\^\s*([357])|([³⁵⁷]))"
    m=re.search(prefix+r"(?:星形线|内摆线)\s*x\s*=\s*"+amp+r"\s*\*?\s*cos"+n+
                r"\s*(?:\(\s*([tθ])\s*\)|([tθ]))\s*[,，]\s*y\s*=\s*"
                +amp+r"\s*\*?\s*sin"+n+r"\s*(?:\(\s*([tθ])\s*\)|([tθ]))\s*"+tail,s)
    if m:
        power={'³':'3','⁵':'5','⁷':'7'}
        o=m[2] or power[m[3]]
        if (m[4] or m[5])!=(m[9] or m[10]) or o!=(m[7] or power[m[8]]):return None
        def scale(e):
            q=sp.Symbol(e,real=True) if re.fullmatch(r'[A-Za-z]',e) and e not in 'xyzuvt' else _math(e)
            if q.free_symbols & set(XYZ) or q.is_zero is True:return None
            return q
        a,b=scale(m[1]),scale(m[6])
        if a is None or b is None:return None
        # Every ray reaches the unique perimeter once; v fills precisely the
        # radial interior and includes the cusp limits, not a convex hull.
        guard=''.join(f'; {p}^2 > 0' for p in sorted((a.free_symbols|b.free_symbols),key=str))
        return (f"x = ({_out(a)})*v*cos(u)^{o}; y = ({_out(b)})*v*sin(u)^{o}; z = 0; 0 <= u <= 2*pi; 0 <= v <= 1"+guard,
                "将星形线的闭合边界沿每条半径填满；保留尖点，不把轮廓换成凸包。",m[0])
    m=re.search(prefix+r"(椭圆|圆周|圆)\s*([^,，;；。=]{2,70})\s*=\s*([^,，;；。=]{1,70}?)\s*"+tail,s)
    if not m:return None
    l,r=map(normalize_math,m.group(2,3))
    if re.search(r"[xy]\s*[2-9]|\)\s*[2-9]",l+" "+r):return None
    left,right=map(_math,(l,r))
    expr=sp.expand(left-right)
    if not {x,y}<=expr.free_symbols or _degree(expr,x,y)!=2 or expr.free_symbols & {z}:return None
    h=sp.hessian(expr,(x,y))
    if h.free_symbols:return None
    if h[0,0].is_negative is True:
        h,expr=-h,-expr
    if h[0,0].is_positive is not True or h.det().is_positive is not True:return None
    if m[1] in ("圆周","圆") and (h[0,0]!=h[1,1] or h[0,1]!=0):return None
    grad=sp.Matrix([sp.diff(expr,q).subs({x:0,y:0}) for q in (x,y)])
    c=-h.inv()*grad;level=sp.simplify(-expr.subs({x:c[0],y:c[1]},simultaneous=True))
    guard=''
    if level.free_symbols:
        if len(level.free_symbols)!=1:return None
        p,=level.free_symbols
        if sp.simplify(level/p**2).is_positive is not True:return None
        guard=f'; {p}^2 > 0'
    elif level.is_positive is not True:return None
    return (f"z = 0; {_out(expr)} <= 0"+guard,"用二次式配方核对闭合域后，保留圆或椭圆内部而非只取边线。",m[0])


def _closed_cone_from_principal_root(s):
    """One nappe with a specified cross-plane and the entire closed boundary."""
    if re.search(r"交线|切去|挖去|不含|截掉|缺少|另一|部分|一块|外部",s):return None
    m=re.search(r"锥面\s*([xyz])\s*=\s*(.{4,85}?)\s*(?:及|和|与)\s*平面\s*\1\s*=\s*([^；;。，,]{1,35}?)"
                r"\s*所围成(?:的)?(?:区域|立体)的(?:整个|全部)边界曲面\s*[。.]?$",s)
    if not m:return None
    axis=next(v for v in XYZ if str(v)==m[1]);base=tuple(v for v in XYZ if v!=axis)
    rooftop=_math(m[2]);height=_math(m[3])
    if height.free_symbols or height.is_real is not True or height.is_zero is not False:return None
    c=rooftop.as_coefficient(sp.sqrt(sum(v*v for v in base)))
    if c is None or c.free_symbols or c.is_real is not True or c.is_zero is not False or (height*c).is_positive is not True:return None
    lo,hi=sorted((sp.S.Zero,height),key=float)
    radial=_out(sum(v*v for v in base))
    return (f"边界曲面: {_out(lo)} <= {axis} <= {_out(hi)}; {radial} <= ({axis}/({_out(c)}))^2",
            "“整个边界曲面”既包括给定的单侧锥面，也包括截平面上的封闭圆盖。",m[0])


def _bounded_parabolic_patch_in_plane_halfspace(s):
    """Read a complete paraboloid cut without confusing the cut with a cap."""
    if re.search(r"外侧|上侧|下侧|内侧|外法向|去掉|挖去|盖面|封闭|交线|第一卦限",s):return None
    m=re.search(r"[ΣS]\s*(?:为|是|:)\s*(?:旋转)?抛物面\s*z\s*=\s*([^,，。;；]{4,105}?)"
                r"\s*在\s*x[0Oo]y\s*(?:平)?面([上下])方(?:的)?部分\s*[。.]?$",s)
    if not m:return None
    op=">=" if m[2]=='上' else "<="
    q=_explicit_graph_height_and_normal(f"S为抛物面 z={m[1]}(z{op}0)，取上侧")
    if not q:return None
    return q[0],"只保留参考平面上/下方的抛物面片；平面是裁剪条件，不是盖面。题面没有指定法向。",m[0]


def _explicit_graph_height_and_normal(s):
    """Scope the explicit normal to a finite height-cut paraboloid graph."""
    if re.search(r"挖去|去掉|不含|另一|平移后|投影|圆柱|边界曲面|并集",s):return None
    m=re.search(r"[ΣS]\s*(?:是|为|:)\s*(?:旋转)?抛物面\s*([xyz])\s*=\s*([^。,，;；]{3,110}?)"
                r"\s*\(\s*\1\s*(>=|<=|≥|≤)\s*([^(),，;；]{1,45})\)"
                r"\s*[,，]\s*(?:取|用|选)([上下])侧\s*[。.]?$",s)
    if not m or m[1]!='z': return None
    p,c=map(_math,m.group(2,4))
    if p.free_symbols!={x,y} or c.free_symbols or c.is_real is not True or _degree(p,x,y)!=2:return None
    sense=-1 if m[3] in ('>=','≥') else 1
    h=sp.hessian(sense*p,(x,y))
    if h[0,0].is_positive is not True or h.det().is_positive is not True:return None
    gradient=sp.Matrix([sp.diff(sense*p,v).subs({x:0,y:0}) for v in (x,y)])
    center=-h.inv()*gradient
    peak=sp.simplify(p.subs({x:center[0],y:center[1]},simultaneous=True))
    gap=sp.simplify(sense*(c-peak))
    if gap.is_positive is not True:return None
    # Map a unit disk to the proven quadratic footprint. Every drawn
    # vertex, including the rim, lies on the analytic graph.
    transform=(h/2).cholesky().T.inv()*sp.sqrt(gap)
    u,v=sp.symbols("u v",real=True)
    radial=sp.Matrix([u*sp.cos(v),(1 if m[5]=='上' else -1)*u*sp.sin(v)])
    px,py=[sp.simplify(j) for j in center+transform*radial]
    pz=peak+sense*gap*u*u
    f=f"x = {_out(px)}; y = {_out(py)}; z = {_out(pz)}; 0 <= u <= 1; 0 <= v <= 2*pi"
    return (f,"用准确的椭圆足迹和同一高度式构造抛物面；不补盖面，参数的行进顺序保留上下法向。",m[0])


def _single_radius_sphere_explicit_normal(s):
    """Retain a sphere's explicit normal and the radius domain stated in parentheses."""
    if re.search(r"截取|截去|部分|去掉|不含|交线|之外|另外|上方|下方",s):return None
    m=re.search(r"[ΣS]\s*(?:是|为|:)\s*球面\s*([^=。，,;；]{3,105})\s*=\s*([A-Za-z](?:\^\s*2|²))"
                r"\s*\(\s*([A-Za-z])\s*>\s*0\s*[,，、]\s*\3\s*(?:≠|!=)\s*([^(),，;；]{1,35})\)"
                r"\s*[,，]\s*取([外内])侧\s*[。.]*$",s)
    if not m:return None
    a=sp.Symbol(m[3],real=True)
    if m[3] in 'xyzuvt' or _math(m[2])!=a*a:return None
    p,exception=map(_math,m.group(1,4))
    if p.free_symbols!=set(XYZ) or _degree(p,*XYZ)!=2 or exception.free_symbols or exception.is_real is not True:return None
    p=sp.expand(p)
    center=[-p.coeff(v,1)/2 for v in XYZ]
    if any(e.free_symbols for e in center) or sp.expand(p-sum((v-c)**2 for v,c in zip(XYZ,center)))!=0:return None
    return (f"{_out(p)} = {a}^2; {a} > 0; ({_out(a-exception)})^2 > 0; 法向:{m[5]}",
            "保留原题球面及内外法向，也保留半径不得取题设排除值。",m[0])


def _planar_ellipse_interior(s):
    """Name an area (ellipse interior) rather than rendering merely its curve."""
    if re.search(r"旋转|交线|部分|另外|空心|上半|下半|第一[卦象]限",s):return None
    trig=r"\s*(?:\(\s*[tθ]\s*\)|\s*[tθ])"
    scale=r"([+\-]?\s*(?:[0-9]+(?:\.[0-9]+)?|[A-Za-z]))"
    m=re.search(r"椭圆\s*x\s*=\s*"+scale+r"\s*\*?\s*cos"+trig+r"\s*[,，、]\s*y\s*=\s*"+scale+
                r"\s*\*?\s*sin"+trig+r"\s*所围成(?:的)?(?:平面)?图形的面积\s*[A-Z]?\s*[。.]?$",s)
    if not m:return None
    a,b=map(_math,m.groups())
    if any(q.is_zero is True or q.free_symbols&set(XYZ) for q in (a,b)):return None
    if len(set(re.findall(r"[tθ](?=\s*(?:\)|[,，、所]))",m[0])))>1:return None
    d=[f"({_out(r)})^2 > 0" for r in (a,b) if r.free_symbols]
    return ('; '.join(['z = 0',f"x^2/({_out(a)})^2 + y^2/({_out(b)})^2 <= 1",*dict.fromkeys(d)]),
            "题目问椭圆围成的面积，所以输出平面内部，不只画轮廓；半轴未给值时不代填。")


def _explicit_bounded_polar_curve(s):
    """Keep explicitly bounded polar curves, not later density relations."""
    if re.search(r"旋转|立体|空间|极坐标系.{0,9}变换|相交|另取|外部|变换|关于.{0,5}轴对称",s):return None
    q=re.search(r"曲线\s*[LΓC]?\s*(?:的)?极坐标方程(?:是|为|[:：])\s*[ρr]\s*=\s*"
                r"([A-Za-z0-9.^/+\-(){}\sθπ\\]+?)\s*\(([^()]{3,80})\)",s)
    if not q:return None
    if re.search(r"其余部分|且满足|部分在|只取|截去|交线|另", s[q.end():q.end()+80]):return None
    t=sp.Symbol('t',real=True)
    rad=_math(q[1].replace('θ','t'))
    lo,op,mid,oq,hi=_comparison(q[2].replace('θ','t'))
    if mid!=t or op not in ('<','<=') or oq not in ('<','<=') or lo.free_symbols or hi.free_symbols or (hi-lo).is_positive is not True:
        return None
    if not (rad.is_polynomial(t) or rad in (sp.sin(t),sp.cos(t))) or rad.free_symbols&set(XYZ):
        return None
    return (f"x = {_out(rad*sp.cos(t))}; y = {_out(rad*sp.sin(t))}; z = 0; {_out(lo)} {op} t {oq} {_out(hi)}",
            "把明确角度区间内的极坐标曲线转成平面参数式，随后另给的线密度不做半径。",q[0])

def _declared_full_ellipse(s):
    """The whole named conic is one full period, not an inferred partial arc."""
    if re.search(r"一段|半圆|部分|旋转|上方|下方|起点|终点|从点|到点|仅|两圈|多圈",s):
        return None
    amp=r"(?P<amp>[+\-]?\s*(?:\d+(?:\.\d+)?\s*\*?\s*)?[A-Za-z]?)"
    center=r"(?:(?P<center>[+\-]?\d+(?:\.\d+)?)\s*\+\s*)?"
    trig=r"\s*(?:\(\s*t\s*\)|\s*t)"
    xcoord=center.replace('center','cx')+amp.replace('amp','ax')+r"\s*\*?\s*cos"+trig
    ycoord=center.replace('center','cy')+amp.replace('amp','ay')+r"\s*\*?\s*sin"+trig
    m=re.search(r"(?:[CLΓ]\s*(?:是|为)\s*)?(?P<shape>椭圆|圆周)\s*x\s*=\s*"+xcoord+
                r"\s*[,，、]\s*y\s*=\s*"+ycoord+
                r"\s*[,，]?\s*(?:(?:取|沿|按)?\s*(?P<direction>逆时针|顺时针|正向|负向)(?:方向)?)?\s*[。.]?\s*$",s)
    if not m:return None
    def slope(word):
        word=re.sub(r"\s+","",word or "")
        if word in ("","+","-"):word += "1"
        if word.endswith("*"):word = word[:-1]
        return _math(word)
    ax,ay=slope(m['ax']),slope(m['ay'])
    cx,cy=_math(m['cx'] or '0'),_math(m['cy'] or '0')
    if any(q.is_zero is True or q.is_real is False or any(str(a) in 'xyztuv' for a in q.free_symbols) for q in (ax,ay)):
        return None
    if m['shape']=='圆周' and sp.simplify(ax**2-ay**2)!=0:return None
    if m['direction']:
        ax=sp.Abs(ax);ay=sp.Abs(ay)*(-1 if m['direction'] in ('顺时针','负向') else 1)
    t=sp.Symbol('t',real=True)
    formula=f'x = {_out(cx+ax*sp.cos(t))}; y = {_out(cy+ay*sp.sin(t))}; z = 0; 0 <= t <= 2*pi'
    return formula,"题面指定的是整个闭曲线，取一周并保持方向；未给出的半轴长度仍需输入。"


def _explicit_named_parametric_trace(s):
    """Read x,y[,z] in order and a separately scoped explicit parameter interval."""
    if re.search(r"任意|部分曲线|投影|平移|旋转|另一条|多条曲线|取其|参数变换|逆时针|顺时针",s):
        return None
    start=re.search(r"(圆周|摆线|螺旋线|参数曲线|(?:[LΓC]\s*(?:是|为|:)\s*)?曲线)\s*(?:的(?:参数)?方程(?:为|是)\s*)?x\s*=\s*",s)
    if not start:return None
    tail=s[start.end():]
    coord=r"([A-Za-z0-9.*/^+\-(){}\sπθ\\]+?)"
    m=re.match(coord+r"\s*[,、]\s*y\s*=\s*"+coord+r"(?:\s*[,、]\s*z\s*=\s*"+coord+r")?"
               r"(?=\s*(?:\((?=[^()]*(?:<=|<))|的?一拱|上\s*(?:对\s*应|相\s*应\s*于)|从\s*[tθ]\s*=|[,、]\s*(?:其中|参数)\s*))",tail)
    if not m:return None
    # Unknown coefficients stay unknown; never use plot defaults to choose a
    # trace. Short trig books write acos t for a cos(t) in this coordinate grammar.
    values=[]
    for value in m.groups():
        if value is None:break
        value=value.strip()
        value=value.replace("θ","t")
        value=re.sub(r"(?<![A-Za-z])([aAbBrRhHkt])\s*(?=(?:sin|cos)\b)",r"\1*",value)
        value=re.sub(r"(?<![A-Za-z])(?:(sin|cos)\s*\^\s*([1-9])\s*t\b)",r"\1(t)^\2",value)
        # Named parametric traces use a letter followed by sin/cos even in
        # compressed print. Do not reinterpret a genuine inverse with parentheses.
        value=re.sub(r"(?<![A-Za-z])([aAbBrRhHk])(sin|cos)\s*t\b",r"\1*\2(t)",value)
        values.append(_math(value))
    if len(values)==2:
        if start[1]=='螺旋线' or re.search(r'空间|截面|投影|\bz\s*=',s):return None
        values.append(sp.S.Zero)
    if len(values)!=3 or any(v.free_symbols&set(XYZ) for v in values) or not any(str(p)=='t' for v in values for p in v.free_symbols):
        return None
    end=tail[m.end():].strip().replace('θ','t')
    rp=r"[0-9.π/pi+\-*/\s]{1,25}"
    as_chain=re.match(r"^(?:的?一拱)?\s*\(\s*("+rp+r")\s*(<=|<)\s*t\s*(<=|<)\s*("+rp+r")\s*\)",end)
    if as_chain:
        u,v=_math(as_chain[1]),_math(as_chain[4]);op,oq=as_chain[2],as_chain[3]
        remainder=end[as_chain.end():]
    else:
        as_words=re.match(r"^(?:的?一拱|上\s*(?:对\s*应|相\s*应\s*于))?\s*(?:(?:t\s*)?从\s*)(?:t\s*=\s*)?("+rp+r")"
                          r"\s*(?:变(?:化)?)?到(?:达)?\s*(?:t\s*=\s*)?("+rp+r")\s*(?:的)?(?:一段弧|一段曲线|这段弧|这段曲线|部分)",end)
        if not as_words:return None
        u,v=_math(as_words[1]),_math(as_words[2]);op=oq="<="
        remainder=end[as_words.end():]
    if (u.free_symbols or v.free_symbols or u.is_real is not True or v.is_real is not True or
            (v-u).is_positive is not True or re.search(r"再|而|除去|且满足|截|外侧|从.+到|分别|[xyz]\s*[=<>]",remainder)):
        return None
    suffix=remainder.strip(" 。,.，；;")
    if suffix and not re.fullmatch(r"(?:所围成(?:的)?平面图形的面积|(?:求|计算)(?:该段的?|这段的?)?曲线积分)",suffix):
        return None
    message="保留原参数式和印出的起止参数，不用题名替代公式，也不替未知系数填数。"
    if start[1]=='摆线':
        t=sp.Symbol('t',real=True)
        scale=sp.simplify(values[0]/(t-sp.sin(t)))
        if t not in scale.free_symbols and scale!=0 and sp.simplify(values[1]-scale*(t-sp.cos(t)))==0:
            message+="题面称“摆线”，但原式纵坐标印的是 t−cos(t)，不同于通常的 1−cos(t)；这里按印式保留，请核对原题。"
    return ("; ".join([f"{axis} = {_out(q)}" for axis,q in zip("xyz",values)]+[f"{_out(u)} {op} t {oq} {_out(v)}"]),message)

def _parametric_arc(s):
    # A bounded t range and consecutive coordinate assignments are all required.
    if re.search(_MORE+r"|旋转|折线|投影",s):
        return None
    m=re.search(r"(?:曲线|螺旋形弹簧(?:一圈的方程为)?|方程为|摆线的一拱|圆周)\s*x\s*=\s*",s)
    if not m:
        return None
    tail=s[m.end():]
    if re.search(r"螺旋形弹簧|圆周",m[0]):
        # In the two coordinate equations of a named circle/helix, a is
        # the shared amplitude, not the inverse of two trig functions.
        tail=re.sub(r"\bacos\s*t\b","a*cos(t)",tail)
        tail=re.sub(r"\basin\s*t\b","a*sin(t)",tail)
    raw=r"(?P<x>[A-Za-z0-9.^*/+\-(){}\sπ\\]+)\s*[,、;]\s*y\s*=\s*(?P<y>[A-Za-z0-9.^*/+\-(){}\sπ\\]+?)(?:\s*[,、;]\s*z\s*=\s*(?P<z>[A-Za-z0-9.^*/+\-(){}\sπ\\]+?))?"
    bound=r"(?:\s*(?:[,、;]\s*)?(?:其中|上相应于|且|参数)?\s*\(?\s*(?P<limits>[A-Za-z0-9.^*/+\-{}\sπ\\]*[<>]=?\s*t\s*[<>]=?[A-Za-z0-9.^*/+\-{}\sπ\\]+?)\s*\)?(?=[。,.，;；]|$)|\s*上相应于\s*t\s*从\s*(?P<start>[A-Za-z0-9.^*/+\-(){}\sπ\\]+?)\s*(?:变)?到\s*(?P<end>[A-Za-z0-9.^*/+\-(){}\sπ\\]+?)\s*的这段弧)"
    q=re.match(raw+bound,tail)
    if not q:
        return None
    coords=q.groupdict()
    nc=3 if coords['z'] else 2
    if nc==2 and not re.search(r"xOy|平面|摆线|圆周",s[:m.end()]):
        return None
    if m[0].startswith("摆线的一拱") and coords['limits']:
        # Compact typesetting/OCR can omit the separating space in sin t.
        # Scope this alias to the assigned coordinates of an explicitly
        # named arc with a printed t interval, never arbitrary symbols.
        for axis in "xyz"[:nc]:
            coords[axis]=re.sub(r"(?<![A-Za-z_])(sin|cos)t(?![A-Za-z_0-9])",
                                r"\1(t)",coords[axis])
    exprs=[_math(coords[a]) for a in "xyz"[:nc]]
    if nc==2:exprs.append(sp.S.Zero)
    if any(any(str(v) in "xyz" for v in q.free_symbols) for q in exprs) or not any("t" in {str(v) for v in q.free_symbols} for q in exprs):
        return None
    if coords['limits']:
        a,op,t,oq,b=_comparison(coords['limits'])
    else:
        a,b=_math(coords['start']),_math(coords['end'])
        op,oq="<=","<="
        t=sp.Symbol('t',real=True)
    if (str(t)!="t" or op not in ("<","<=") or oq not in ("<","<=") or
         a.is_real is not True or b.is_real is not True or a.free_symbols or b.free_symbols or
         (b-a).is_positive is not True):
        return None
    result="; ".join([f"{u} = {_out(e)}" for u,e in zip("xyz",exprs)]+[f"{_out(a)} {op} t {oq} {_out(b)}"])
    return result,"保留各坐标的参数方程，只截取题目明确给出的 t 区间。"


def _axis_cut_surface(s):
    # Explicit single surface plus two clipping planes, with no interior/solid inference.
    if re.search(_MORE+r"|整个边界|旋转",s):
        return None
    atom=r"[A-Za-z0-9.^*/+\-(){}\sπ\\√]+"
    desc=r"(?:圆柱面|锥面|旋转抛物面|抛物面|球面|椭球面|曲面|抛物柱面)"
    start=re.search(desc+r"\s*("+atom+r"\s*=\s*"+atom+r")\s*(?:\(\s*([a-zA-Z]\s*>\s*0)\s*\)\s*)?(?:被平面|介于(?:平面)?)\s*",s)
    if not start:
        return None
    line=r"([xyz])\s*=\s*("+atom+r"?)"
    caps=re.match(line+r"\s*(?:、|,|与|和|及)\s*(?:平面\s*)?"+line+r"\s*(?:之间的部分|所截(?:得|出)的部分|截(?:得|出)的部分)(?=[。,.，;；]|$)",s[start.end():])
    if not caps or caps[1]!=caps[3]:
        return None
    a,b=_math(caps[2]),_math(caps[4])
    if a.is_real is not True or b.is_real is not True or a==b:
        return None
    if not (a.free_symbols or b.free_symbols):
        lower,upper=sorted((a,b),key=float)
    elif (a==0 and b.is_Symbol) or (b==0 and a.is_Symbol):
        lower,upper=(a,b) if a==0 else (b,a)
    else:
        return None
    first,second=start[1].split('=',1)
    residual=sp.expand(_math(first)-_math(second))
    if not residual.free_symbols&set(XYZ):
        return None
    side=f"; {start[2]}" if start[2] else ""
    return f"{_out(residual)} = 0; {_out(lower)} <= {caps[1]} <= {_out(upper)}"+side,"把曲面保留为等式，只用两个平面限制显示位置，不凭空添加底面或立体。"


def _explicit_axis_chain_task(s):
    """A complete colonic declaration containing exactly three numeric axis chains."""
    q=s.translate(str.maketrans({'：':':','，':',','、':',','；':';','≤':'<=','≥':'>=',
                              '＞':'>','＜':'<','−':'-','－':'-','＋':'+','．':'.','Ω':'Ω'}))
    q=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",q.strip())
    m=re.fullmatch(r"(?:积分|空间)?(?:区域|积分域|立体)\s*(?:Ω|D)?\s*(?:是|为)?\s*由(?:以下|下列)不等式(?:给出|确定|界定)\s*:\s*([^。!?！？]{12,200}?)[。.]?",q)
    if not m:return None
    clauses=re.split(r"[,;]",m[1])
    if len(clauses)!=3:return None
    decimal=r"[+-]?(?:0|[1-9]\d{0,5})(?:\.\d{1,5})?"
    chain=re.compile(r"\s*("+decimal+r")\s*(<=|<|>=|>)\s*([xyz])\s*(<=|<|>=|>)\s*("+decimal+r")\s*")
    done={}
    for part in clauses:
        row=chain.fullmatch(part)
        if not row:return None
        lt,gt=row.group(2,4)
        if row[3] in done or lt[0]!=gt[0]:return None
        l,h=map(sp.Rational,row.group(1,5))
        if lt[0]=='>':
            l,h=h,l;lt,gt='<'+gt[1:],'<'+lt[1:]
        if not l<h:return None
        done[row[3]]=f"{_out(l)} {lt} {row[3]} {gt} {_out(h)}"
    return '; '.join(done[i] for i in 'xyz'),"逐轴保留题面写出的上下界和严格符号，不用图框补写条件。",m[0]


def _explicit_verbal_dimension_task(s):
    """Read complete number-and-unit dimensions without inventing missing ones."""
    # Chinese line layout, rather than removal of spaces inside printed
    # Arabic numerals.
    q=re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])","",s.strip())
    units={"毫米":sp.Rational(1,10),"mm":sp.Rational(1,10),"厘米":sp.S.One,"cm":sp.S.One,
           "分米":sp.Integer(10),"dm":sp.Integer(10),"米":sp.Integer(100),"m":sp.Integer(100)}
    number=r"(0|[1-9]\d{0,5})(?:\.([0-9]{1,4}))?"
    unit=r"(毫米|厘米|分米|米|mm|cm|dm|m)?"
    key=r"((?:底面|底部)?(?:直径|半径)|高度|高)"
    measure=key+r"\s*(?:为|是|等于|[:：])?\s*"+number+r"\s*"+unit
    sep=r"(?:[,，、;；]\s*(?:且|并且)?|且|并且|以及|和)"
    m=re.fullmatch(r"(?:已知|现有|设有|有|取)?(?:一个|一只|一件)?(?:均匀)?(?:实心)?"
                   r"((?:正|直)?圆柱(?:体)?|(?:正|直)?圆锥(?:体)?)"
                   r"\s*(?:[,，:：]\s*)?"+measure+r"\s*"+sep+r"\s*"+measure
                   +r"\s*[,，;；。]\s*(?:试)?(?:求|计算)(?:它的|其|该圆柱体?的|该圆锥体?的|圆柱体?的|圆锥体?的)?体积[。.?？]?",q)
    if not m:return None
    def value(kind,dot,frac,u):
        n=sp.Rational(dot+("."+frac if frac else ""))
        return kind[-2:],n*(units[u] if u else 1),u
    a,b=value(*m.group(2,3,4,5)),value(*m.group(6,7,8,9))
    if bool(a[2])!=bool(b[2]) or min(a[1],b[1])<=0:return None
    if a[0] in ("高","高度"):a,b=b,a
    if a[0] not in ("直径","半径") or b[0] not in ("高","高度"):return None
    r,h=a[1]/(2 if a[0]=="直径" else 1),b[1]
    note=("尺寸统一成厘米后，" if a[2] else "")+("底面直径除以二得到半径，" if a[0]=="直径" else "")
    if "圆锥" in m[1]:
        formula=f"0 <= z <= {_out(h)}; x^2+y^2 <= ({_out(r/h)}*z)^2"
        note+="以锥顶为原点，沿 z 轴的截面半径从零线性增至底面半径。"
    else:
        formula=f"0 <= z <= {_out(h)}; x^2+y^2 <= {_out(r*r)}"
        note+="以底面圆心为原点，沿 z 轴保持底面半径不变。"
    return formula,note,m[0]


def _canonical_dimension_solid(s):
    """Literal physical dimensions define a shape up to an explained frame."""
    if re.search(r"空心|中空|挖去|半个圆柱|一部分|偏心|斜圆柱|倾斜|小孔|孔洞|无盖|截掉|缺口|不规则|旋转",s):
        return None
    atom=r"([A-Za-z]|[0-9]+(?:\.[0-9]+)?)"
    composite=re.search(r"由(?:一|一个)?圆锥.*?与(?:该|此)锥体共底的半球体拼成"
                        r"[^。]{0,30}?锥高等(?:于)?底半径\s*"+atom,s)
    if composite and not re.search(r'其他半球|另一个|三个|移走|切除|补集',s):
        rad=_math(composite[1])
        if rad.is_positive is not True and not rad.is_Symbol:return None
        r=_out(rad)
        guard=f"; {r}>0" if rad.is_Symbol else ""
        return (f"-({r}) <= z <= {r}; x^2+y^2 <= ({r}-Max(z,0))^2-Min(z,0)^2{guard}",
                "取接合底面 z=0：上半的半径是 a-z，下半的半径来自球面。共同底面不当成外边界。",composite[0])
    cone=re.search(r"(?:均匀)?(?:正圆锥体|圆锥体)(?:的)?\s*高(?:度)?(?:为|是)?\s*"+atom+
                   r"\s*[,、]\s*半顶角(?:为|等于)\s*(α|alpha)\s*(?=[,。;]|$)",s)
    if cone and not re.search(r"倒置|与另外|另一个|空心|斜锥|只取表面",s):
        h=_math(cone[1])
        if h.is_positive is not True and not h.is_Symbol:return None
        extra=f"; {h}>0" if h.is_Symbol else ""
        return (f"0 <= z <= {_out(h)}; x^2+y^2 <= z^2*tan(alpha)^2; 0<alpha<pi/2"+extra,
                "以锥顶为原点、沿 z 轴取高度。题面 α 对应参数 alpha，输入弧度；不代填半顶角。",cone[0])
    pairs=(
        r"半径(?:为|是)?\s*"+atom+r"\s*[,、]?\s*高(?:度)?(?:为|是)?\s*"+atom+r"\s*的(?:均匀)?(?:正圆柱体|圆柱体)",
        r"(?:均匀)?(?:正圆柱体|圆柱体)(?:的)?\s*半径(?:为|是)?\s*"+atom+r"\s*[,、]\s*高(?:度)?(?:为|是)?\s*"+atom)
    for expr in pairs:
        m=re.search(expr,s)
        if not m:continue
        if re.search(r"中心(?:点|轴)?\s*(?:位于|为|在)\s*\(|中心\s*在\s*[xyz]|两个圆柱体|另一个|并集",s):
            return None
        rad,height=map(_math,m.groups())
        if any(q.is_positive is not True and not q.is_Symbol for q in (rad,height)):
            return None
        restrictions=[f"{q}>0" for q in dict.fromkeys((rad,height)) if q.is_Symbol]
        z1=_out(height/2)
        return ('; '.join([f'x^2+y^2 <= {_out(rad*rad)}',f'-({z1}) <= z <= {z1}',*restrictions]),
                "题面给半径与高度但没有绝对坐标，取柱轴为 z 轴、圆柱中心为原点；形状与题意相同。",m[0])
    m=re.search(r"(?:一|该)?(?:球形行星|球形物体|球体)\s*的?\s*半径(?:为|是|等于)\s*"+atom,s)
    if m and not re.search(r"半球|球壳|球心[^。]{0,12}在\s*\(|截平|表面的面积|切去",s):
        r=_math(m[1])
        if r.is_positive is not True and not r.is_Symbol:return None
        suffix=f"; {r}>0" if r.is_Symbol else ""
        return (f"x^2+y^2+z^2 <= {_out(r*r)}"+suffix,
                "只用明确给出的球半径，取球心为原点；密度、质量等是物性而不是几何约束。",m[0])
    return None

def _round_solid(s):
    if re.search(_MORE+r"|球面|球壳|表面|部分|截|空心|旋转",s):
        return None
    m=re.search(r"球心(?:在|为)原点\s*[,、]?\s*半径(?:为|等于)\s*([Rahb]|(?:\d+(?:\.\d+)?))\s*的球(?=[。,.，;；]|$)",s)
    if not m:
        return None
    radius=_math(m[1])
    if radius.is_positive is not True and not radius.is_Symbol:
        return None
    side=f"; {_out(radius)} > 0" if radius.is_Symbol else ""
    return f"x^2 + y^2 + z^2 <= {_out(radius**2)}"+side,"实心球取到原点的距离不超过半径，而不是只保留球面。"


def _degree(e,*symbols):
    try:
        return sp.Poly(e,*symbols).total_degree()
    except sp.PolynomialError:
        return float('inf')


def bounded_quadratic_graph_pair(fields):
    """Certify a bounded overlap between two complete quadratic graphs."""
    if len(fields)!=2 or any(g.free_symbols-set(XYZ) for g in fields):
        return None
    for height in XYZ:
        uv=tuple(v for v in XYZ if v!=height)
        linear=[sp.expand(g).coeff(height) for g in fields]
        if any(c.is_real is not True or c.is_zero is not False or c.free_symbols for c in linear):
            continue
        graphs=[sp.expand(height-g/c) for g,c in zip(fields,linear)]
        if any(height in g.free_symbols or _degree(g,*uv)>2 for g in graphs):
            continue
        for lo,hi in (graphs,graphs[::-1]):
            gap=lo-hi
            h=sp.hessian(gap,uv)
            if h[0,0].is_positive is not True or h.det().is_positive is not True:
                continue
            c=[sp.diff(gap,u).subs(dict.fromkeys(uv,0)) for u in uv]
            center=h.inv()*-sp.Matrix(c)
            if sp.simplify(gap.subs(dict(zip(uv,center)))).is_negative is not True:
                continue
            return [f"{height} >= {_out(lo)}",f"{height} <= {_out(hi)}"]
    return None

def _sphere_top(s):
    if re.search(_MORE+r"|整个边界|旋转|外部",s):
        return None
    q=re.search(r"球面\s*([^=,、;。]+)\s*=\s*([^=,、;。]+?)\s*被平面\s*z\s*=\s*([A-Za-z0-9.+\-π]+)\s*(?:\(([^()]+)\)\s*)?截(?:出|得)(?:的)?(?:顶部|上部)(?=[。,.，;；]|$)",s)
    if not q:
        return None
    xx,yy,zz=XYZ
    radial=xx**2+yy**2+zz**2
    lhs,rhs,h=map(_math,q.groups()[:3])
    if lhs!=radial or rhs.free_symbols&set(XYZ) or h.free_symbols&set(XYZ):
        return None
    if q[4]:
        a,op,t,oq,b=_comparison(q[4])
        if a!=0 or t!=h or b**2!=rhs or not b.is_Symbol or op not in ("<","<=") or oq!="<":
            return None
        restriction=f"; 0 {op} {_out(h)} < {_out(b)}"
    elif not rhs.free_symbols and not h.free_symbols and (sp.sqrt(rhs)-h).is_positive is True and (sp.sqrt(rhs)+h).is_positive is True:
        restriction=""
    else:
        return None
    return f"x^2 + y^2 + z^2 = {_out(rhs)}; z >= {_out(h)}"+restriction,"保留球面等式和截平面以上的部分，不为球冠加底面。"


def _plane_inside_cylinder(s):
    if re.search(_MORE+r"|整个边界|旋转",s):
        return None
    q=re.search(r"平面\s*([^=,、;。]+)\s*=\s*([^=,、;。]+?)\s*被(?:圆)?柱面\s*([^=,、;。]+)\s*=\s*([^=,、;。]+?)\s*所?截(?:得|出)的部分(?=[。,.，;；]|$)",s)
    if not q:
        return None
    a,b,c,d=map(_math,q.groups())
    plane=sp.expand(a-b)
    if (plane.free_symbols-set(XYZ) or sp.Poly(plane,*XYZ).total_degree()!=1 or
          plane.coeff(z).is_zero is not False or c!=x**2+y**2 or d.is_positive is not True or d.free_symbols):
        return None
    return f"{_out(plane)} = 0; x^2 + y^2 <= {_out(d)}","保留斜平面等式，取圆柱内部截下的片，不把它填成三维实体。"


def _capped_elliptic_cylinder_surface(s):
    """Certify the entire boundary of an elliptic cylinder between two caps."""
    # Explicitly require the entire boundary. Lateral walls, holes, cuts,
    # additional clipping, and ambiguously named regions are not the same.
    clause=re.search(
        r"(?:[ΣS]\s*(?:是|为)|^\s*(?:求)?)\s*(?:由)?\s*(?:圆柱面|椭圆柱面|柱面)\s*"
        r"([^=,，、;；。]+)\s*=\s*([^=,，、;；。]+?)\s*(?:与|及|和|[,，、])\s*平面\s*"
        r"([xyz])\s*=\s*([^=,，、;；。]+?)\s*(?:与|及|和|[,，、])\s*(?:平面\s*)?"
        r"([xyz])\s*=\s*([^=,，、;；。]+?)\s*所?围成的"
        r"(?:空间)?(?:闭区域|立体|区域|闭立体)(?:\s*[ΩΩV])?\s*的"
        r"(?:整个边界曲面|整个表面|全表面)(?:的外侧)?\s*[。.!？?]*\s*$",s)
    if re.search(r"挖去|除去|去掉|第一卦限|内部|内侧|外部|交线|旋转|部分|分别|公共部分",s):
        return None
    closed_inequality=False
    if clause:
        left,right,v,begin,last,end=clause.groups()
    else:
        clause=re.search(
            r"(?:[ΣS]\s*(?:是|为)|^\s*)介于\s*(?:平面\s*)?([xyz])\s*=\s*"
            r"([^=,，、;；。]+?)\s*(?:与|和|及|[,，、])\s*(?:平面\s*)?"
            r"([xyz])\s*=\s*([^=,，、;；。]+?)\s*之间的"
            r"(?:圆柱体|椭圆柱体|有限柱体)\s*([^<>=,，、;；。]+?)\s*(<=|>=)\s*"
            r"([^<>=,，、;；。]+?)\s*的(?:整个边界曲面|整个表面|全表面)(?:的外侧)?\s*[。.!？?]*\s*$",s)
        if not clause:
            return None
        v,begin,last,end,left,operator,right=clause.groups()
        closed_inequality=True
        if operator=='>=':
            left,right=right,left
    if v!=last:
        return None
    axis={'x':x,'y':y,'z':z}[v]
    uv=[q for q in XYZ if q!=axis]
    denominators,domains=[],[]
    lhs=_expression(normalize_math(left),denominators=denominators,domains=domains)
    rhs=_expression(normalize_math(right),denominators=denominators,domains=domains)
    if denominators or domains:
        return None
    field=sp.expand(lhs-rhs)
    if field.free_symbols!=set(uv) or _degree(field,*uv)!=2:
        return None
    a,b=map(_math,(begin,end))
    if (a.free_symbols or b.free_symbols or a.is_real is not True or b.is_real is not True
            or (a-b).is_zero is not False):
        return None
    low,high=(a,b) if (b-a).is_positive is True else (b,a)
    if (high-low).is_positive is not True:
        return None
    h=sp.hessian(field,uv)
    if h[0,0].is_negative is True and not closed_inequality:
        field,h=-field,-h
    if h[0,0].is_positive is not True or h.det().is_positive is not True:
        return None
    gradient=sp.Matrix([sp.diff(field,q).subs(dict.fromkeys(uv,0)) for q in uv])
    center=h.inv()*-gradient
    if sp.simplify(field.subs(dict(zip(uv,center)))).is_negative is not True:
        return None
    # Pass the closed half-spaces to the solid-boundary generator. This
    # retains the exact caps and lets it sample the side at uniform angles.
    return (f"边界曲面: {_out(field)} <= 0; {_out(low)} <= {axis} <= {_out(high)}",
            "保留椭圆柱侧面和两端的平面盖，内部点不属于整个边界曲面。")


def _coordinate_tetrahedron_surface(s):
    """All four faces of a tetrahedron defined by the coordinate planes and an oblique plane."""
    plane=r"([xyz0-9.*/+()\s-]+?=[xyz0-9.*/+()\s-]+?)"
    m=re.search(r"(?:[ΣS]\s*(?:是|为)|^\s*)\s*"
                r"(?:三(?:个)?坐标(?:平)?面)\s*(?:与|和|及)\s*平面\s*"+plane+
                r"\s*所?围成的(?:直角)?四面体的(?:整个表面|全表面|整个边界曲面)"
                r"(?:的外侧)?\s*[。.!？?]*\s*$",s)
    if not m:
        return None
    a,b=m[1].split('=',1)
    field=sp.expand(_math(a)-_math(b))
    if field.free_symbols!=set(XYZ) or _degree(field,*XYZ)!=1:
        return None
    offset=-field.subs(dict.fromkeys(XYZ,0))
    if offset.is_zero is not False:
        return None
    # This yields the half-space that contains the origin and each of the
    # three coordinate-plane inequalities on the side of its intercept.
    inward=[sp.simplify(-field/offset)]
    for axis in XYZ:
        intercept=offset/field.coeff(axis)
        if intercept.is_positive is True:
            inward.append(axis)
        elif intercept.is_negative is True:
            inward.append(-axis)
        else:
            return None
    prod="*".join(f"({_out(term)})" for term in inward)
    return "; ".join([prod+" = 0",*(_out(term)+" >= 0" for term in inward)]), "只取四个受相邻平面裁剪的面，保留外侧，不填充四面体。"


def _explicit_solid_boundary(s):
    """Extract explicit inequalities from a declared full solid boundary."""
    m=re.search(r"(?:其中\s*|设\s*|^\s*)[ΣS]\s*(?:是|为|:)\s*"
                r"(?:空间区域|空间闭区域|封闭区域|闭区域|立体)\s*"
                r"((?:sqrt|[xyz0-9.\^*/+(){}\s\\√<>=≤≥π,，、;；-])+?)\s*"
                r"的(?:整个|完整|全部)?边界曲面(?:的外侧)?\s*[。.!？?]*\s*$",s)
    if not m or not re.search(r"<=|>=|≤|≥",m[1]):
        return None
    conditions=re.sub(r"[,，、]", "; ",m[1])
    candidate="边界曲面: "+conditions.strip()
    from .problem_parser import parse_problem
    spec=parse_problem(candidate)
    if not spec.metadata.get("boundary_of_solid"):
        return None
    return candidate,"这些不等式界定一个有限立体；仅生成真实边界，不计算为填充区域。"


def _box_surface(s):
    q=re.search(r"(?:立方体|长方体)\s*([^。；]+?)\s*的(?:全表面|整个表面)(?=[。,.，;；]|$)",s)
    if not q:
        return None
    if re.search(_MORE+r"|去除|旋转",s[q.start():]):
        return None
    ranges=re.split(r"[,、;]",q[1])
    if len(ranges)!=3:
        return None
    byname={}
    guards=set()
    for row in ranges:
        lo,op,v,oq,hi=_comparison(row)
        if v not in XYZ or v in byname or op!='<=' or oq!='<=' or (lo.free_symbols|hi.free_symbols)&set(XYZ):
            return None
        gap=sp.expand(hi-lo)
        if gap.is_Symbol:
            guards.add(f"{_out(gap)} > 0")
        elif gap.is_positive is not True:
            return None
        byname[v]=(lo,hi)
    factors=[f"({_out(v-b)})" for v,(lo,hi) in sorted(byname.items(),key=lambda p:str(p[0])) for b in (lo,hi)]
    return "; ".join(["*".join(factors)+" = 0",*[f"{_out(lo)} <= {v} <= {_out(hi)}" for v,(lo,hi) in byname.items()],*sorted(guards)]),"六个面都保留，内部不算曲面；每个面同时受另外两个轴范围限制。"


def _numeric_surface_band(s):
    """Clip a named smooth graph between two parallel coordinate planes."""
    if re.search(r"整个|全表面|立体|另|且|相交|以上|以下|内侧|外侧|除去|或|公共|第一",s):
        return None
    atom=r"[A-Za-z0-9.^*/+\-(){}\sπ\\√]+"
    cap=r"([xyz])\s*=\s*("+atom+r"?)"
    match=re.search(
        r"(?:[ΣS]\s*(?:是|为)|^\s*)(?:旋转抛物面|抛物面|曲面)\s*"
        r"([xyz])\s*=\s*("+atom+r"?)\s*介于\s*(?:平面\s*)?"+cap+
        r"\s*(?:与|和|及|[,，、])\s*(?:平面\s*)?"+cap+
        r"\s*之间(?:的)?部分(?:的(上侧|下侧))?\s*[。.!？?]*\s*$",s)
    if not match:
        return None
    dep,rhs,cap1,a,cap2,b,side=match.groups()
    if dep!=cap1 or cap1!=cap2 or (side and dep!='z'):
        return None
    var={'x':x,'y':y,'z':z}[dep]
    uv=[q for q in XYZ if q!=var]
    den,dom=[],[]
    graph=_expression(normalize_math(rhs),denominators=den,domains=dom)
    if graph.free_symbols!=set(uv) or den or dom or _degree(graph,*uv)!=2:
        return None
    h=sp.hessian(graph,uv)
    lo,hi=map(_math,(a,b))
    if lo.free_symbols or hi.free_symbols or lo.is_real is not True or hi.is_real is not True:
        return None
    if (hi-lo).is_negative is True:
        lo,hi=hi,lo
    if (hi-lo).is_positive is not True:
        return None
    if h.det().is_positive is not True or h[0,0].is_zero is not False:
        return None
    grad=sp.Matrix([sp.diff(graph,q).subs(dict.fromkeys(uv,0)) for q in uv])
    vertex=graph.subs(dict(zip(uv,h.inv()*-grad)))
    if not ((h[0,0].is_positive is True and (hi-vertex).is_positive is True)
            or (h[0,0].is_negative is True and (vertex-lo).is_positive is True)):
        return None
    orientation=("; 法向:z+" if side=="上侧" else "; 法向:z-") if side else ""
    return (f"{dep} = {_out(graph)}; {_out(lo)} <= {dep} <= {_out(hi)}"+orientation,
            "仅保留指定两平面之间的曲面片，不添加底面或顶面，并保留明示的法向。")


def _symbolic_circle_axis_endpoints(s):
    """A stated half-circle selected by its two opposite symbolic x-intercepts."""
    if re.search(r"投影|旋转|另取|去掉|沿直线|之间的另一|空间|部分|截去",s):return None
    point=r"(?:点\s*)?(?:[A-Z0Oo]\s*)?\(([^(),，]{1,35})[,，]\s*([^(),，]{1,25})\)"
    m=re.search(r"[LΓC]\s*(?:是|为|:)\s*从\s*"+point+r"\s*(?:到|至)\s*"+point+
                r"\s*的([上下])半圆(?:周|弧)\s*([^=。,，;；]{2,65})\s*=\s*([^=。,，;；]{2,50}?)"
                r"\s*[（(]\s*([A-Za-z])\s*>\s*0\s*[)）]\s*[。.]*$",s)
    if not m or m[8] in 'xyzuvt':return None
    a=sp.Symbol(m[8],real=True);r1,r2,r3,r4=map(_math,m.group(1,2,3,4))
    if r2!=0 or r4!=0 or r1==r3:return None
    l,r=map(_math,m.group(6,7));p=sp.expand(l-r)
    c=p.coeff(x,2)
    if c.is_zero is not False or c.free_symbols or p.free_symbols!={x,y,a}:return None
    # The supplied full equation must equal the circle through the two actual
    # x-axis endpoints, not just hit those endpoints as any conic might.
    if sp.expand(p/c-((x-r1)*(x-r3)+y*y))!=0:return None
    diff=sp.simplify((r1-r3)/a)
    if diff.free_symbols or diff.is_real is not True or diff.is_zero is not False:return None
    center=(r1+r3)/2;radius=sp.Abs(diff)*a/2
    upper=m[5]=="上";t=sp.Symbol('t',real=True)
    px=center+(1 if diff.is_positive is True else -1)*radius*sp.cos(t)
    py=(1 if upper else -1)*radius*sp.sin(t)
    return (f"x = {_out(px)}; y = {_out(py)}; z = 0; 0 <= t <= pi; {a} > 0",
            "核对圆方程与两个明示的轴端点，按上半/下半和起终点方向只建半圆弧。",m[0])


def _named_radius_semicircle(s):
    """An origin-centered half circle with an explicit direction."""
    if re.search(r"截去|部分|空间|投影|绕轴|外侧|内侧|再沿|另外|从点",s):return None
    m=re.search(r"[LΓC]\s*(?:是|为|:)\s*半径为\s*([A-Za-z0-9.]{1,14})\s*[,，、]\s*圆心为原点\s*[,，、]\s*"
                r"(?:按|沿|取)\s*(逆时针|顺时针)(?:方向)?(?:绕行|运动)?的\s*([上下])半圆(?:周|弧)?\s*[。.]?$",s)
    if not m:return None
    r0=sp.Symbol(m[1],real=True) if re.fullmatch(r"[A-Za-z]",m[1]) and m[1] not in "xyzuvt" else _math(m[1])
    if not r0.free_symbols and r0.is_positive is not True:return None
    start=0 if m[3]=='上' else sp.pi
    t=sp.Symbol('t',real=True);phase=start+t if m[2]=='逆时针' else start+sp.pi-t
    guards=f"; {r0} > 0" if r0.free_symbols else ""
    return (f"x = {_out(r0*sp.cos(phase))}; y = {_out(r0*sp.sin(phase))}; z = 0; 0 <= t <= pi"+guards,
            "按明示的上半或下半圆与走向建弧；半径仍按题设。",m[0])


def _axis_motion_segment(s):
    """The explicitly named axis and two ordered, certified planar points."""
    if re.search(r"折线|延长|反向|之外|投影|截去|再沿|另外|曲线",s):return None
    p=r"(?:点\s*)?[A-Z]?\s*\(\s*([^,()]{1,18})\s*,\s*([^,()]{1,18})\s*\)"
    m=re.search(r"从\s*"+p+r"\s*沿\s*([xy])\s*轴\s*(?:移|走|运动)?到\s*"+p+r"\s*的(?:一段)?直线段\s*[.。]?$",s)
    if not m:return None
    left,right=(list(map(_math,m.group(i,i+1))) for i in (1,4));axis=0 if m[3]=='x' else 1
    if left==right or left[1-axis]!=0 or right[1-axis]!=0:return None
    aa,bb=left[axis],right[axis]
    if (aa.free_symbols|bb.free_symbols)&set(XYZ) or any(v.is_real is not True for v in (aa,bb)):return None
    delta=bb-aa;t=sp.Symbol('t',real=True)
    guard=f"; ({_out(delta)})^2 > 0" if delta.free_symbols else ""
    return (f"{m[3]} = {_out(aa+t*delta)}; {'y' if axis==0 else 'x'} = 0; z = 0; 0 <= t <= 1"+guard,
            "先核对两端点都在明示的坐标轴上，再从起点走到终点。",m[0])


def _directed_half_circle_arc(s):
    """Use the selected y half of a numeric circle and two certified endpoints."""
    if re.search(r'反向|绕一周|投影|另有|截去|顺时针|逆时针',s):
        return None
    point=r'(?:点\s*)?[A-Z]?\s*(\([^()]{1,75}\))'
    m=re.search(r'(?:其中\s*)?[LΓC]\s*(?:是|为|:)\s*沿\s*([上下])半圆(?:周|弧)?\s*'
                r'([^。；;,=]{1,120})\s*=\s*([^。；;,=]{1,120}?)\s*(?:从|由)\s*'+point+
                r'\s*到\s*'+point+r'\s*(?:的(?:一段弧|弧段))?\s*[。.]?\s*$',s)
    if not m:
        return None
    a,b=map(_math,(m[2],m[3]))
    g=sp.expand(a-b)
    c=g.coeff(x,2)
    if not c or c.free_symbols or g.free_symbols!={x,y} or _degree(g,x,y)!=2 or _degree(sp.expand(g-c*(x*x+y*y)),x,y)>1:
        return None
    cx,cy=-g.coeff(x,1)/(2*c),-g.coeff(y,1)/(2*c)
    r2=sp.simplify(-g.subs({x:cx,y:cy})/c)
    if r2.is_positive is not True:
        return None
    side=1 if m[1]=='上' else -1
    endpoints=[_components(pt[1:-1],2) for pt in (m[4],m[5])]
    angles=[]
    for px,py in endpoints:
        dx,dy=px-cx,py-cy
        if sp.simplify(dx*dx+dy*dy-r2)!=0 or (side*dy).is_nonnegative is not True:
            return None
        if dy.is_zero is True:
            angles.append(sp.S.Zero if dx.is_positive is True else side*sp.pi)
        else:
            angles.append(sp.atan2(dy,dx))
    # Keep exact angles when they are simple multiples of pi, and otherwise
    # serialize only atan2 as a numeric parameter limit. The center/radius
    # and both endpoint checks stay symbolic.
    lo,hi=sorted(angles,key=float)
    if float(hi-lo)<=1e-11:return None
    t=sp.Symbol('t',real=True)
    def angle(a):
        return sp.Float(float(a),17) if a.has(sp.atan,sp.atan2) else a
    w=angle(lo)+angle(hi)-t if angles[0]==hi else t
    rad=sp.sqrt(r2)
    formula=f"x = {_out(cx+rad*sp.cos(w))}; y = {_out(cy+rad*sp.sin(w))}; z = 0; {_out(angle(lo))} <= t <= {_out(angle(hi))}"
    return formula,"按题目指定的半圆、两个端点和先后顺序提取圆弧。",m[0]


def _directed_circle_arc_on_two_endpoints(s):
    """Use a verified center, two on-circle points, and explicit direction."""
    if re.search(r"立体|投影|绕|旋转|两周|螺旋|分别|三点|内外|卦限",s):return None
    s=re.sub(r"(?<=[+\-*/(])\s*\n\s*(?=[+-]?[0-9xyz(])","",s)
    pt=r"(?:点\s*)?[A-Z0]?\s*\(([^,()]+),([^,()]+)\)"
    atom=r"([A-Za-z0-9.*/^+(){}\sπ\\-]+?)"
    m=re.search(r"(?:L|Γ|C)\s*(?:为|是|:)\s*从\s*"+pt+
                r"\s*沿(?:圆周|圆弧|圆)\s*"+atom+r"\s*=\s*"+atom+
                r"\s*(?:取|按|沿)\s*(逆时针|顺时针)(?:方向)?\s*(?:到|至)\s*"+pt+
                r"\s*(?:的(?:圆弧|一段弧))?(?=[。.,，;；]|$)",s)
    if not m:return None
    if re.search(r"另|第二段|再沿|并取|且满足|限定|部分|截去",s[m.end():]):return None
    xx,yy,le,ri,turn,u,v=m.groups()
    fields=sp.expand(_math(le)-_math(ri))
    k=fields.coeff(x,2)
    if not k or k.free_symbols:return None
    if _degree(fields-k*(x*x+y*y),x,y)>1 or fields.free_symbols!={x,y}:return None
    start=sp.Matrix(_components(xx+","+yy,2));end=sp.Matrix(_components(u+","+v,2))
    center=sp.Matrix([-fields.coeff(w,1)/(2*k) for w in (x,y)])
    R2=-fields.subs(dict(zip((x,y),center)),simultaneous=True)/k
    if R2.is_positive is not True:return None
    ea,eb=start-center,end-center
    if any(sp.simplify(p.dot(p)-R2).is_zero is not True for p in (ea,eb)):return None
    V=sp.Matrix([-ea[1],ea[0]])*(1 if turn=='逆时针' else -1)
    cost=sp.simplify(ea.dot(eb)/R2);sint=sp.simplify(V.dot(eb)/R2)
    if sp.simplify(cost*cost+sint*sint-1)!=0:return None
    if cost==1 and sint.is_zero is True:return None
    if cost==-1 and sint.is_zero is True:phi=sp.pi
    else:
        n=math.atan2(float(sint),float(cost))%(2*math.pi)
        if n<1e-10 or 2*math.pi-n<1e-10:return None
        phi=sp.Float(n,17)
    t=sp.Symbol('t',real=True)
    q=center+ea*sp.cos(t)+V*sp.sin(t)
    return f"x = {_out(q[0])}; y = {_out(q[1])}; z = 0; 0 <= t <= {_out(phi)}","两端点都核对位于题给圆上，按明示方向走到终点，不一律取短弧。",m[0]

def _implicit_finite_parabola_arc(s):
    """Rearrange a numeric parabola, verifying both printed endpoints."""
    if re.search(r"投影|空间|旋转|绕|平移|分别|有向角|卦限",s):return None
    point=r"(?:点\s*)?[A-Z]?\s*\(([^,，()]+)[,，]([^,，()]+)\)"
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"[LΓC]\s*(?:是|为|:)\s*(?:在\s*)?抛物线\s*("+atom+r")\s*=\s*("+atom+
                r")\s*上\s*(?:从|由)\s*"+point+r"\s*(?:到|至)\s*"+point+
                r"\s*的(?:一段)?(?:弧|曲线)[。.]?$",s)
    if not m:return None
    a,b,xi,yi,xj,yj=m.groups()
    field=sp.expand(_math(a)-_math(b))
    if field.free_symbols!={x,y} or _degree(field,x,y)!=2:return None
    for dep,ind in ((x,y),(y,x)):
        diff=sp.diff(field,dep)
        if diff.free_symbols or diff.is_nonzero is not True:continue
        rhs=sp.expand(dep-field/diff)
        if rhs.free_symbols!={ind} or _degree(rhs,ind)!=2:continue
        # Reuse the certified finite graph grammar after exact algebra.
        return _planar_graph_endpoints(f"L为抛物线 {dep}={_out(rhs)} 上从点({xi},{yi})到点({xj},{yj})的一段弧。")
    return None

def _explicit_three_point_arc(s):
    """The ordered middle point chooses the major/minor arc without guessing."""
    if re.search(r"交线|投影|空间|立体|分别|任意|整圆|第一[卦象]限|外侧|反向|从上方看",s):
        return None
    pt=r'(?:点\s*)?[A-Z]?\s*\(([^,()]+),([^,()]+)\)'
    m=re.search(r'(?:其中\s*)?[LΓC]\s*(?:是|为|:)\s*从\s*'+pt+
                r'\s*(?:经(?:过)?|到)\s*'+pt+r'\s*(?:再到|又到|到达|至|到)\s*'+pt+
                r'\s*的(?:一段)?圆弧[。.]?$',s)
    if not m:return None
    pts=[sp.Matrix(_components(a+','+b,2)) for a,b in zip(m.groups()[::2],m.groups()[1::2])]
    a,b,c=pts
    e1,e2=b-a,c-a
    M=2*sp.Matrix([list(e1),list(e2)])
    if M.det().is_nonzero is not True:return None
    center=M.inv()*sp.Matrix([b.dot(b)-a.dot(a),c.dot(c)-a.dot(a)])
    vectors=[q-center for q in pts]
    r=sp.sqrt(vectors[0].dot(vectors[0]))
    if r.is_positive is not True or any(sp.simplify(q.dot(q)-r*r)!=0 for q in vectors):return None
    u=vectors[0]/r
    perp=sp.Matrix([-u[1],u[0]])
    angles=[math.atan2(float(v.dot(perp)),float(v.dot(u)))%(2*math.pi) for v in vectors[1:]]
    b0,c0=angles
    if min(b0,c0,2*math.pi-max(b0,c0),abs(b0-c0))<1e-8:return None
    direction=1 if b0<c0 else -1
    delta=c0 if direction==1 else 2*math.pi-c0
    t=sp.Symbol('t',real=True)
    tr=center+r*(u*sp.cos(t)+direction*perp*sp.sin(t))
    return (f"x = {_out(tr[0])}; y = {_out(tr[1])}; z = 0; 0 <= t <= {delta:.17g}",
            "用三个依次经过的点确定圆心、半径与唯一走向，保留经过中间点的长弧或短弧。",m[0])

def _planar_graph_endpoints(s):
    """A directed, finite graph segment with both endpoints verified on it."""
    point=r"(?:点\s*)?[A-Z]?\s*\(([^,，()]+)[,，]([^,，()]+)\)"
    graph=r"((?:[+\-]?\d+(?:\.\d+)?\s*\*?\s*)?[xy])\s*=\s*([A-Za-z0-9.^*/+\-(){}\sπ\\√]+?)"
    tail=r"\s*(?:的(?:一段弧|一段曲线|弧段|曲线段))?\s*[。.!？?]*\s*$"
    prefix=r"(?:其中\s*)?[A-ZΓγ]\s*(?:[:：]|是|为)\s*"
    clause=re.search(prefix+r"从\s*"+point+r"\s*沿(?:曲线|抛物线|圆弧|函数图像)\s*"+graph+r"\s*到\s*"+point+tail,s)
    if clause:
        a,b,dep,rhs,c,d=clause.groups()
    else:
        clause=re.search(prefix+r"沿(?:曲线|抛物线|圆弧|函数图像)\s*"+graph+r"\s*从\s*"+point+r"\s*到\s*"+point+tail,s)
        if not clause:
            clause=re.search(prefix+r"(?:在\s*)?(?:圆周|圆弧|抛物线|曲线)\s*"+graph+
                             r"\s*上\s*(?:由|从)\s*"+point+r"\s*到\s*"+point+tail,s)
        if not clause:
            clause=re.search(prefix+r"(?:在\s*)?(?:圆周|圆弧|抛物线|曲线)\s*"+graph+
                             r"\s*上\s*"+point+r"\s*(?:与|和|至)\s*"+point+
                             r"\s*(?:之间|间)\s*的(?:一段弧|一段曲线|弧段|曲线段)\s*[。.!？?]*\s*$",s)
        if not clause:
            return None
        dep,rhs,a,b,c,d=clause.groups()
    if re.search(r"投影|空间|旋转|绕|平移|另|分别|有向角|卦限",s[:clause.start()]):
        return None
    p,q=(_components(a+","+b,2),_components(c+","+d,2))
    dependent=x if dep.endswith('x') else y
    scale=sp.simplify(_math(dep)/dependent)
    if scale.free_symbols or scale.is_real is not True or scale.is_nonzero is not True:
        return None
    independent=y if dependent==x else x
    idx=0 if independent==x else 1
    lower,upper=p[idx],q[idx]
    backwards=(upper-lower).is_negative is True
    if backwards:
        lower,upper=upper,lower
    if (upper-lower).is_positive is not True:
        return None
    rhs=re.sub(r"(?<![A-Za-z_])(sin|cos)\s+([xy])\b",r"\1(\2)",rhs)
    den,dom=[],[]
    f=_expression(normalize_math(rhs),denominators=den,domains=dom)/scale
    if den or f.free_symbols!={independent}:
        return None
    roots=[r for r in f.atoms(sp.Pow) if r.exp==sp.S.Half and independent in r.free_symbols]
    affine_radical=False
    if len(roots)==1 and _degree(roots[0].base,independent)<=2:
        c=f.coeff(roots[0]); offset=sp.simplify(f-c*roots[0])
        affine_radical=c.is_nonzero is True and not (c.free_symbols|offset.free_symbols)
    if not (f.is_polynomial(independent) or f in (sp.sin(independent),sp.cos(independent)) or affine_radical):
        return None
    for guard,op in dom:
        if _degree(guard,independent)>2:
            return None
        ends=[guard.subs(independent,u) for u in (lower,upper)]
        c2=guard.expand().coeff(independent,2)
        if c2.is_negative is True:
            center=-guard.expand().coeff(independent)/(2*c2)
            if (center-lower).is_nonnegative is True and (upper-center).is_nonnegative is True:
                ends.append(guard.subs(independent,center))
            elif (center-lower).is_negative is not True and (upper-center).is_negative is not True:
                return None
        elif c2.is_nonnegative is not True:
            return None
        if not all((g.is_negative if op=='<' else g.is_nonpositive) is True for g in ends):
            return None
    if any(sp.simplify(f.subs(independent,r[idx])-r[1-idx]).is_zero is not True for r in (p,q)):
        return None
    # Use a regular angular trace when the graph is a branch of an
    # ellipse. Direct sqrt parameterization may otherwise omit a true
    # zero-radicand endpoint in the finite renderer.
    t=sp.Symbol('t',real=True)
    powers=[v for v in f.atoms(sp.Pow) if v.exp==sp.S.Half and independent in v.free_symbols]
    if len(powers)==1:
        root=powers[0]
        gain=f.coeff(root)
        y0=sp.simplify(f-gain*root)
        base=sp.expand(root.base)
        k=-base.coeff(independent,2)
        if (not (gain.free_symbols|y0.free_symbols) and gain.is_nonzero is True and
                k.is_positive is True and _degree(base,independent)==2):
            x0=sp.simplify(base.coeff(independent,1)/(2*k))
            peak=sp.simplify(base.subs(independent,x0))
            if peak.is_positive is True:
                r1,r2=sp.sqrt(peak/k),sp.Abs(gain)*sp.sqrt(peak)
                branch=1 if gain.is_positive is True else -1
                angles=[]
                for pt in (p,q):
                    a=sp.simplify((pt[idx]-x0)/r1)
                    b=sp.simplify((pt[1-idx]-y0)/r2)
                    if sp.simplify(a*a+b*b)!=0 and sp.simplify(a*a+b*b-1)==0 and (branch*b).is_nonnegative is True:
                        angles.append((sp.S.Zero if a.is_positive is True else branch*sp.pi)
                                      if b.is_zero is True else sp.atan2(b,a))
                if len(angles)==2 and abs(float(angles[1]-angles[0]))>1e-10:
                    aa,bb=sorted(angles,key=float)
                    to_value=lambda u: sp.Float(float(u),17) if u.has(sp.atan,sp.atan2) else u
                    l,h=map(to_value,(aa,bb))
                    angle=l+h-t if angles[0]==bb else t
                    return (f"{independent} = {_out(x0+r1*sp.cos(angle))}; {dependent} = {_out(y0+r2*sp.sin(angle))}; z = 0; {_out(l)} <= t <= {_out(h)}",
                            "先核对原弧段端点，再按椭圆角度跟踪，保留包括根式零点在内的实际端点。",clause[0])
    parameter=lower+upper-t if backwards else t
    value=f.subs(independent,parameter)
    printed=_out(value)
    if value.is_Pow and value.exp==sp.Rational(1,2):
        radicand=sp.expand(value.base)
        scale=-radicand.coeff(t,2)
        if scale.is_positive is True and sp.expand(radicand-scale*(t-lower)*(upper-t))==0:
            # Both factors have the same required nonnegative sign across the
            # interval. Preserve that evidence for the renderer's interval
            # checks, including the two root endpoints.
            printed=f"sqrt({_out(scale)}*(t-({_out(lower)}))*(({_out(upper)})-t))"
    return (f"{dependent} = {printed}; {independent} = {_out(parameter)}; z = 0; "
            f"{_out(lower)} <= t <= {_out(upper)}",
            "先核对两端点都在给定曲线上，再保留题意指定的弧段和方向。",clause[0])


def _declared_planar_arc(s):
    """Embed a declared two-coordinate graph with an explicit finite interval."""
    # An introduced path is required. Never treat a relation in the integrand,
    # a proof obligation, or an unspecified curve as a geometry definition.
    start=re.search(r"(?:^|设\s*|其中\s*|已知\s*)曲线\s*(?:[A-ZΓγ]\s*)?(?:[:：]|为|是)\s*",s)
    if not start:
        return None
    if re.search(r"平面|曲面|区域|投影|旋转|空间|平移|坐标系|[xyz]\s*=",s[:start.start()]):
        return None
    tail=s[start.end():].strip()
    suffix=re.search(r"[,，。;；]\s*(?:求(?:该曲线的)?(?:长度|弧长)|计算(?:沿该曲线的)?曲线积分|(?:证明|试证)\s*[:：])",tail)
    if suffix:
        instruction=tail[suffix.start():]
        if re.search(r"限制|满足|部分|截|投影|旋转|绕|交线|抛开|除|从.+到|端点|位于|再取|其中|另|且|当|若|象限|卦限",instruction):
            return None
        if '证明' in instruction or '试证' in instruction:
            # Proof text must visibly be an integral comparison, not a
            # separate definition of where the curve exists.
            if not re.search(r"[∫∮]|\\(?:int|oint)\b",instruction):
                return None
        elif not re.fullmatch(r"[,，。;；]\s*(?:求(?:该曲线的)?(?:长度|弧长)|计算(?:沿该曲线的)?曲线积分)[。.!？?\s]*",instruction):
            return None
        tail=tail[:suffix.start()]
    tail=re.sub(r"([xy])\s*(?:∈|\\in)\s*([\[(])\s*([^,，]{1,35})[,，]\s*([^]\)]{1,35})\s*([\])])\s*$",
                lambda m:m[3]+("<=" if m[2]=="[" else "<")+m[1]+("<=" if m[5]=="]" else "<")+m[4], tail)
    parts=re.split(r"[,，、;；]",tail.rstrip("。.!？? "))
    if len(parts)!=2 or parts[0].count('=')!=1:
        return None
    lhs,rhs=parts[0].split('=',1)
    if lhs.strip() not in ('x','y'):
        return None
    dependent=x if lhs.strip()=='x' else y
    independent=y if dependent==x else x
    if re.search(r"(?<![A-Za-z])(?:sin|cos)\s+[xy]\b",rhs):
        rhs=re.sub(r"(?<![A-Za-z])(sin|cos)\s+([xy])\b",r"\1(\2)",rhs)
    normalized=normalize_math(rhs)
    # No removable holes or lost denominators from algebraic simplification.
    domain_denominators=[]
    domain_guards=[]
    expression=_expression(normalized,denominators=domain_denominators,domains=domain_guards)
    if (not expression.free_symbols or expression.free_symbols!={independent}
            or domain_denominators or domain_guards):
        return None
    if not expression.is_polynomial(independent) and expression not in (sp.sin(independent),sp.cos(independent)):
        return None
    lo,op,v,oq,hi=_comparison(parts[1])
    if (v!=independent or lo.free_symbols or hi.free_symbols
            or lo.is_real is not True or hi.is_real is not True or (hi-lo).is_positive is not True
            or op not in ('<','<=') or oq not in ('<','<=')):
        return None
    parameterized=re.sub(rf"(?<![A-Za-z_]){independent}(?![A-Za-z_])","t",normalized)
    # An explicit parameter interval lets the engine sample the actual ends,
    # rather than clipping an interpolated curve against a coarse mesh.
    return (f"{dependent} = {parameterized}; {independent} = t; z = 0; {_out(lo)} {op} t {oq} {_out(hi)}",
            "按题干在平面内画出这条曲线，只保留自变量指定的区间。",tail)


def _directed_superellipse(s):
    """Solve a declared full real even-root oval, preserving any specified traversal."""
    base=r'[LΓC]\s*(?:[:：]\s*沿曲线|(?:是|为)\s*(?:内摆线|曲线|星形线))\s*'
    prefix_direction=re.search(
        r'[LΓC]\s*(?:是|为)\s*(正向|负向)(?:内摆线|星形线)\s*(.{10,150}?)\s*=\s*(.{1,85}?)'
        r'\s*[（(]\s*([A-Za-z])\s*>\s*0\s*[)）]\s*[。.]?$',s)
    positive_size=None
    if prefix_direction:
        m=prefix_direction
        direction='逆时针' if m[1]=='正向' else '顺时针'
        le,ri=m.group(2,3);positive_size=m[4]
    else:
        m=re.search(base+r'(.{10,150}?)\s*=\s*(.{1,85}?)\s*[,，]?\s*(?:沿|取)?'
                    r'\s*(逆时针|顺时针)\s*(?:方向)?\s*[。.]?$',s)
        if not m:
            m=re.search(base+r'(.{10,150}?)\s*=\s*([A-Za-z0-9.^*()+/{} -]{1,85}?)\s*[。.]?$',s)
            if not m or not re.search(r'\bds\b|弧长|曲线长度',s[:m.start()]):return None
            direction=None
        else:direction=m[3]
        le,ri=m.group(1,2)
    if re.search(r'部分|象限|卦限|交线|从点|投影|旋转|不同|另外|所围成的图形',s[:m.start()]):return None
    le,ri=map(normalize_math,(le,ri))
    ri=re.sub(r"\(\s*([A-Za-z])\s*\)(?=\s*\*\*)",r"\1",ri)
    exp=r'\s*\(\s*2\s*/\s*[357]\s*\)'
    if not re.search(r'\*\*'+exp,le):return None
    left=_math(re.sub(r'(?<![A-Za-z])([xy])\s*\*\*(?='+exp+r')',r'Abs(\1)**',le))
    level=_math(re.sub(r'(?<![A-Za-z])([A-Za-z])\s*\*\*(?='+exp+r')',r'Abs(\1)**',ri))
    if left.free_symbols!={x,y} or (level.free_symbols and len(level.free_symbols)!=1):return None
    t=sp.Symbol('t',real=True)
    for n in (3,5,7):
        power=sp.Rational(2,n);a=left.coeff(sp.Abs(x)**power);b=left.coeff(sp.Abs(y)**power)
        if (a.is_positive is not True or b.is_positive is not True or a.free_symbols or b.free_symbols
                or sp.expand(left-a*sp.Abs(x)**power-b*sp.Abs(y)**power)!=0):
            continue
        constraint=''
        if level.free_symbols:
            p,=level.free_symbols
            if str(p) in 'xyzuvt':continue
            ratio=sp.simplify(level/sp.Abs(p)**power)
            if ratio.free_symbols or ratio.is_positive is not True:continue
            if positive_size and positive_size!=str(p):continue
            level=ratio;length_scale=p if positive_size else sp.Abs(p)
            constraint=f'; {p} > 0' if positive_size else f'; {p}^2 > 0' 
        elif level.is_positive is True and not positive_size:
            length_scale=sp.S.One
        else:continue
        u=length_scale*(level/a)**(1/power)*sp.cos(t)**n
        v=length_scale*(level/b)**(1/power)*sp.sin(t)**n*(-1 if direction=='顺时针' else 1)
        return (f'x = {_out(u)}; y = {_out(v)}; z = 0; 0 <= t <= 2*pi'+constraint,
                "按完整实平面闭曲线处理奇次根；不把分数幂误当成除法，只在题面明确处保留指定走向。",m[0])
    return None

def _undirected_named_ellipse_for_choices(s):
    """Read the named ellipse before the integral; answer choices impose no direction."""
    m=re.search(r"^(?:选择题\s*[:：]\s*)?设\s*[LΓC]\s*(?:[:：]|为|是)\s*"
                r"([^=,，;；。]{5,100})\s*=\s*1\s*[,，]\s*则\s*∮",s)
    if not m or not re.search(r"(?:走向|取向|方向)(?:有|无)关",s):return None
    if re.search(r"沿(?:逆时针|顺时针)|取(?:逆时针|顺时针)|象限|部分|投影|另一|交线",s):return None
    e=sp.expand(_math(m[1]))
    a,b=e.coeff(x,2),e.coeff(y,2)
    if a==0 or b==0 or sp.expand(e-a*x*x-b*y*y)!=0:return None
    p2=sp.simplify(1/a);q2=sp.simplify(1/b)
    if not (p2.is_Pow and p2.exp==2 and p2.base.is_Symbol and q2.is_Pow and q2.exp==2 and q2.base.is_Symbol):return None
    p,q=p2.base,q2.base
    if p==q or p in XYZ or q in XYZ or str(p) in "tuv" or str(q) in "tuv":return None
    return (f"{_out(e)} = 1; z = 0; {p}^2 > 0; {q}^2 > 0",
            "只提取题面确定的椭圆轨迹；题目在比较取向的影响，未指定走向，不为选项添加方向。",m[0])


def _ideal_spherical_shell_with_user_radius(s):
    """Draw the proof's spherical shell in its own centered coordinates."""
    if re.search(r"半球|截去|切去|部分|两个|另一|内外半径|厚度为|开孔|旋转",s):return None
    m=re.search(r"(?:证明|论证|验证)\s*[:：]?\s*(?:一个|一薄层)?(?:薄的?|理想)?均匀的?球壳"
                r"对(?:一个)?在球外的?质点产生的引力[^。]{2,140}集中于(?:它的)?中心",s)
    if not m:return None
    return ("x^2+y^2+z^2=R^2; R>0",
            "取球壳中心为局部坐标原点，仅画题目指定的薄球壳；半径由用户填写，不指定球外质点的位置。",m[0])


def _positive_logarithmic_spiral_inside_own_circle(s):
    """Use the declared same-radius cap, never replace the open tail with an endpoint."""
    if re.search(r"投影|旋转|截去|去掉|之外|外部|另一条|下限|大于等于|坐标平移",s):return None
    m=re.search(r"[LΓC]\s*(?:为|是|:)\s*对数螺线\s*[ρr]\s*=\s*([A-Za-z])\s*e\s*\^\s*"
                r"(?:\{\s*([A-Za-z])\s*\*?\s*θ\s*\}|\(\s*([A-Za-z])\s*\*?\s*θ\s*\)|"
                r"([A-Za-z])\s*\*?\s*θ)\s*[（(]\s*([A-Za-z])\s*>\s*0\s*[)）]"
                r"\s*在圆\s*[ρr]\s*=\s*\1\s*内的部分\s*[。.]?$",s)
    if not m or (m[2] or m[3] or m[4])!=m[5] or m[1]==m[5] or any(p in 'xyzuvt' for p in m.group(1,5)):return None
    a,k=m.group(1,5)
    return (f"x = {a}*t*cos(log(t)/{k}); y = {a}*t*sin(log(t)/{k}); z = 0; 0 < t <= 1; {a}>0; {k}>0",
            "用 t=exp(kθ) 保留圆内的精确区间 0<t≤1。原点是极限点而不是曲线端点，图中只略去无限靠近原点的尾部。",m[0])


def _directed_planar_conic(s):
    """A named planar, whole directed ellipse; require a proven positive ellipse."""
    q=re.search(
        r"(?:[A-ZΓγ]\s*(?:[:：]\s*沿曲线|(?:是|为)\s*(?:椭圆|圆周|圆)))\s*"
        r"([^=,，;；。]+?)\s*=\s*([^=,，;；。]+?)\s*(?:[,，]\s*)?"
        r"(?:(?:(?:[A-ZΓγ]\s*的)?(?:方向|走向)\s*(?:为|是)\s*|(?:取|沿|按)\s*)?(逆\s*时\s*针|顺\s*时\s*针)\s*(?:方向)?\s*)?"
        r"(?:\(\s*([abRhkr]\s*>\s*0)\s*\))?\s*[。.!？?]*\s*$",s)
    if not q or re.search(r"空间|平面|象限|卦限|部分|从点|交线|旋转|裁剪",s[:q.start()]):
        return None
    left,right,direction,guard=q.groups()
    if direction:
        direction=''.join(direction.split())
    elif not re.search(r"\bds\b|弧长",s[:q.start()]):
        return None  # Direction-sensitive instructions cannot be discarded.
    printed=normalize_math(left+"="+right)
    if re.search(r"\)\s*\d|\*\*\s*\d+\s*/\s*\d+",printed):
        # A flattened superscript can look like multiplication or division.
        # A positive-definite result is not proof of the intended exponent.
        # Parenthesized squares, e.g. (x^2)/3, remain unambiguous.
        return None
    den,domain=[],[]
    scoped=lambda equation: re.sub(r"(?<![A-Za-z])([aAbBrR])([xy])(?![A-Za-z])",r"\1*\2",equation)
    expr=sp.expand(_expression(normalize_math(scoped(left)),denominators=den,domains=domain)-
                   _expression(normalize_math(scoped(right)),denominators=den,domains=domain))
    if den or domain or _degree(expr,x,y)!=2 or not {x,y}<=expr.free_symbols:
        return None
    if guard:
        name=guard.split('>')[0].strip()
        p=sp.Symbol(name,real=True)
        allowed={p}
    else:
        allowed=set()
    free=expr.free_symbols-{x,y}
    unknown_radius=(next(iter(free)) if not guard and len(free)==1 and not direction and "圆周" in q[0] else None)
    if free!=allowed and unknown_radius is None:
        return None
    h=sp.hessian(expr,(x,y))
    if h.free_symbols:
        return None
    if h[0,0].is_negative is True:
        h,expr=-h,-expr
    if h[0,0].is_positive is not True or h.det().is_positive is not True:
        return None
    grad=sp.Matrix([sp.diff(expr,v).subs({x:0,y:0}) for v in (x,y)])
    cx,cy=h.inv()*-grad
    if (cx.free_symbols|cy.free_symbols)-({unknown_radius} if unknown_radius is not None else set()):
        return None
    level=sp.simplify(-expr.subs({x:cx,y:cy}))
    if unknown_radius is not None:
        p=unknown_radius
        level=sp.simplify(level/p**2)
        if level.free_symbols or level.is_positive is not True:
            return None
        scale=sp.Abs(p)
    elif guard:
        if sp.simplify(level/p**2).is_positive is not True or sp.simplify(level/p**2).free_symbols:
            return None
        scale=p
        level=sp.simplify(level/p**2)
    elif level.is_positive is True:
        scale=sp.S.One
    else:
        return None
    a,b,c=h[0,0]/2,h[0,1]/2,h[1,1]/2
    t=sp.Symbol('t',real=True)
    sign=-1 if direction=='顺时针' else 1
    v=sign*scale*sp.sqrt(level/(c-b*b/a))*sp.sin(t)
    u=scale*sp.sqrt(level/a)*sp.cos(t)-b*v/a
    return (f"x = {_out(cx+u)}; y = {_out(cy+v)}; z = 0; 0 <= t <= 2*pi"
            +(f"; {p} > 0" if guard else ""),
            "将完整椭圆参数化，保留题目注明的顺时针或逆时针方向。",q[0])


def _declared_intersection(s):
    if re.search(_MORE+r"|投影|不同曲线|空心|旋转",s):
        return None
    math=r"[A-Za-z0-9.^*/+\-(){}\sπ\\]+"
    eq=math+r"\s*=\s*"+math
    # Explicit intersection, or a named curve followed by exactly two equations.
    prefix=r"(?:曲线\s*[ΓγL]?\s*(?:是由|由|是|为)?\s*|[ΓγL]\s*(?:(?:是|为)\s*(?:圆周|曲线)|:)\s*)"
    t=re.search(prefix+r"("+eq+r")\s*(?:与|和|及|[,、])\s*("+eq+r")\s*(?:(?:的|所确定的)?交线|\s*\(椭圆\))?(?=[,，。.;；]|$)",s)
    if not t:
        return None
    after=s[t.end():]
    before=s[:t.start()]
    if re.search(r"[xyz]\s*[=<>]|\b(?:第一|第二|第三|第四)象限\b",after) or re.search(r"由曲线[^。]*围成",before):
        return None
    rows=[]
    for rel in t.groups():
        l,r=map(_math,rel.split('=',1))
        f=sp.expand(l-r)
        if f.free_symbols-set(XYZ) or not f.free_symbols:
            return None
        rows.append(_out(f)+" = 0")
    from .problem_parser import parse_problem
    formula="; ".join(rows)
    if parse_problem(formula).kind not in ("curve","line"):
        return None
    return formula,"两条独立等式同时成立才是交线；积分方向不作为几何边界。"


def parabolic_strip_cap(fields):
    """A parabola and a line close a projected strip; two graphs bound height."""
    if len(fields)!=4 or any(e.free_symbols-set(XYZ) for e in fields):
        return None
    for h,v,u in itertools.permutations(XYZ):
        walls=[e for e in fields if h not in e.free_symbols]
        roofs=[e for e in fields if h in e.free_symbols]
        if len(walls)!=2:
            continue
        def solve(e,s):
            k=sp.expand(e).coeff(s)
            if k.is_zero is not False or k.free_symbols:
                return None
            value=sp.expand(s-e/k)
            return None if s in value.free_symbols else value
        for left,right in (walls,walls[::-1]):
            profile=solve(left,v)
            level=solve(right,v)
            if profile is None or level is None or level.free_symbols or profile.free_symbols!={u}:
                continue
            if _degree(profile,u)!=2:
                continue
            g=sp.Poly(profile,u)
            if g.degree()!=2 or g.LC().is_zero is not False:
                continue
            apex=profile.subs(u,-g.nth(1)/(2*g.LC()))
            if g.LC().is_positive is True and (level-apex).is_positive is True:
                vlo,vhi=apex,level
                wall=f"{_out(profile)} <= {v} <= {_out(level)}"
            elif g.LC().is_negative is True and (apex-level).is_positive is True:
                vlo,vhi=level,apex
                wall=f"{_out(level)} <= {v} <= {_out(profile)}"
            else:
                continue
            tops=[solve(e,h) for e in roofs]
            if any(e is None or e.free_symbols-{v} or _degree(e,v)>1 for e in tops):
                continue
            for low,high in (tops,tops[::-1]):
                gap=high-low
                ends=[sp.simplify(gap.subs(v,b)) for b in (vlo,vhi)]
                if all(c.is_nonnegative is True for c in ends) and any(c.is_positive is True for c in ends):
                    return [wall,f"{_out(low)} <= {h} <= {_out(high)}"]
    return None

def _oriented_ellipsoid_patch(s):
    """Attach radial orientation to a clipped ellipsoid, not to its caps."""
    if re.search(r"所围|边界曲面|全表面|整个表面|交线|投影|补上|添加底|或",s):
        return None
    declared=r"[ΣS]\s*(?:是|为|取)\s*(?:球面|椭球面)\s*"
    plain=re.search(declared+r"([^。;；]{1,160}?)\s*(?:的)?([外内])侧\s*在\s*([^。;；]{1,140}?)\s*(?:内|区域内)?(?:的)?部分\s*[。.]?$",s)
    bracketed=re.search(declared+r"([^。;；]{1,160}?)\s+\(([^()]{1,100})\)\s*(?:的)?([外内])侧\s*[。.]?$",s)
    if plain:
        equation,direction,limits=plain.groups()
    elif bracketed:
        equation,limits,direction=bracketed.groups()
    else:
        return None
    if equation.count('=')!=1 or any(c in equation for c in "<>,"):
        return None
    a,b=map(_math,equation.split('='))
    if (a-b).free_symbols != set(XYZ):
        return None
    clips=[]
    for clip in re.split(r"[,、，和且及与]+",limits):
        clip=normalize_math(clip.strip())
        terms=re.split(r"(<=|>=|<|>)",clip)
        if len(terms) not in (3,5):
            return None
        op=terms[1::2]
        parsed=[_math(k) for k in terms[::2]]
        if len(terms)==5 and op not in (['<','<'],['<=','<='],['<','<='],['<=','<'],['>','>'],['>=','>='],['>','>='],['>=','>']):
            return None
        for left,right in zip(parsed,parsed[1:]):
            residual=left-right
            if not residual.free_symbols or residual.free_symbols-set(XYZ) or not residual.is_polynomial(*XYZ) or sp.Poly(residual,*XYZ).total_degree()!=1:
                return None
        clips.append(" ".join(str(k) for k in terms).replace("**","^"))
    if not clips or len(clips)>4:
        return None
    formula="; ".join([f"{_out(a)} = {_out(b)}",*clips,f"法向:{direction}"])
    from .problem_parser import parse_problem
    spec=parse_problem(formula)
    if spec.kind!="surface" or len(spec.inequalities)<len(clips):
        return None
    return formula,"保留题干明示的坐标限制与内外侧。只建曲面片，不填入立体或添加截面。"


def _half_cylinder_between_planes(s):
    if re.search(r"部分之外|挖去|除去|整个边界|所有面|另|不同|及其交线",s):return None
    atom=r"[A-Za-z0-9.*/^+\-(){}\sπ\\]+?"
    m=re.search(r"(?:[ΣS]\s*(?:是|为|取)\s*)?(?:圆柱面|柱面)\s*("+atom+r")\s*=\s*("+atom+
                r")\s*\(\s*z\s*(<=|>=)\s*0\s*\)\s*被\s*平\s*面\s*([xy])\s*=\s*("+atom+r")"
                r"\s*(?:及|与|和|、|,)\s*(?:平\s*面\s*)?\4\s*=\s*("+atom+
                r")\s*(?:所)?截\s*(?:下|出|得)(?:的)?(?:有限)?部分(?:的([上下])侧)?[。.]?$",s)
    if not m:return None
    face,level,sense,axis,start,end,post=m.groups()
    var=x if axis=='y' else y
    f,g,a,b=map(_math,(face,level,start,end))
    if not (f==var*var+z*z and not(g.free_symbols|a.free_symbols|b.free_symbols)
                and g.is_positive is True and (b-a).is_zero is False):
        return None
    if (b-a).is_negative is True:a,b=b,a
    before=s[:m.start()]
    sides=re.findall(r"(?:流向|指向|朝向)\s*([上下])侧",before)
    if post:sides.append(post)
    if len(set(sides))>1:return None
    out_sign="" if not sides else "; 法向:z"+("+" if sides[0]=="上" else "-")
    graph=sp.sqrt(g-var*var)*(1 if sense==">=" else -1)
    return (f"z = {_out(graph)}; {_out(a)} <= {axis} <= {_out(b)}"+out_sign,
            "先确定圆柱的半边，再沿柱轴截取；没有给曲面补端盖，也保留题面的法向。")

def _oriented_implicit_graph_patch(s):
    """Rearrange an explicit quadratic height graph without dropping its side."""
    if re.search(r"全表面|整个边界|挖去|切去|旋转|交线|别的部分|外侧",s):return None
    atom=r"[A-Za-z0-9.^*/+(){}\sπ\\-]+?"
    m=re.search(r"(?:[SΣ](?:\s*\+)?\s*(?:是|为|取)|^\s*)(?:抛物面|曲面)?\s*("+atom+r")\s*=\s*("+atom+
                r")\s*\(\s*(z\s*(?:>=|<=|>|<)\s*[0-9.\-]+)\s*\)\s*的([上下])侧(?=[。,.，;；]|$)",s)
    if not m:return None
    a,b=map(_math,m.groups()[:2])
    f=sp.expand(a-b)
    k=sp.diff(f,z)
    if k.free_symbols or k.is_nonzero is not True:return None
    height=sp.expand(z-f/k)
    if height.free_symbols!={x,y} or _degree(height,x,y)!=2:return None
    predicate=normalize_math(m[3])
    # Retain the exact coordinate threshold, do not treat it as a cap.
    return (f"z = {_out(height)}; {predicate}; 法向:z"+('+' if m[4]=='上' else '-'),
            "先把等式整理成高度图形，再保留题面的截取范围和法向，不给曲面补出底面。",m[0])

def _directed_implicit_cone_patch(s):
    """Keep the source's chosen cone nappe and its stated normal."""
    if re.search(r"并集|交线|整个边界|立体|截去|挖空|外侧|内侧|投影",s):return None
    atom=r"[A-Za-z0-9.^*/+(){}\sπ\\-]+?"
    m=re.search(r"(?:[ΣS]\s*(?:为|是|取)\s*|^\s*)(?:圆锥面|锥面)\s*("+atom+r")\s*=\s*("+atom+
                r")\s*\(([^()]+)\)\s*的([上下])侧(?=[。.,，；;]|$)",s)
    if not m:return None
    a,b=_math(m[1]),_math(m[2])
    f=sp.expand(a-b)
    c=-f.coeff(z,2)
    if c.is_nonzero is not True or c.free_symbols:return None
    base=sp.expand(f/c+z*z)
    p,q=base.coeff(x,2),base.coeff(y,2)
    if p.is_positive is not True or q.is_positive is not True or base!=p*x*x+q*y*y:return None
    lo,op,z0,oq,hi=_comparison(m[3])
    if z0!=z or op not in ('<','<=') or oq not in ('<','<=') or any(v.free_symbols for v in (lo,hi)) or (hi-lo).is_positive is not True:return None
    if lo.is_nonnegative is True:
        root=sp.sqrt(base)
    elif hi.is_nonpositive is True:
        root=-sp.sqrt(base)
    else:return None
    return (f"z = {_out(root)}; {_out(lo)} {op} z {oq} {_out(hi)}; 法向:z"+('+' if m[4]=='上' else '-'),
            "由高度范围选定双锥的一支，同时保留题目要求的上下侧法向。")

def _declared_axial_graph_surface(s):
    """Keep an explicit quadratic/radical graph, its caps as cuts, and its face."""
    if re.search(r'整个边界|全表面|交线|旋转|围成|挖去|去掉|除去|分别|位于另|另外|部分之外',s):
        return None
    names=r'(?:抛物面壳|抛物面|圆锥面|锥面|上半球面|下半球面|半球面|球面)'
    starts=list(re.finditer(r'(?:^\s*(?:求)?|[ΣS]\s*(?:为|是|取|:)\s*)'+names+r'\s*([xyz])\s*=\s*',s))
    if len(starts)!=1:return None
    m=starts[0]
    tail=s[m.end():]
    z0=next(q for q in XYZ if str(q)==m[1])
    rest_axes=tuple(q for q in XYZ if q!=z0)
    # A parenthesis is a geometric qualification only when its contents are
    # explicit inequalities. Every term must survive parsing.
    lim=re.search(r"\s*\(([^()]{2,65}[<>][^()]{0,65})\)\s*(?:的([上下])侧)?",tail)
    if lim:
        equ=tail[:lim.start()]
        limits=[w.strip() for w in lim[1].split(',')]
        footer=tail[lim.end():]
        clause=lim[2]
    else:
        explicit=re.search(r'\s*(?:在\s*([xyz]\s*(?:>=|<=|>|<)\s*[+\-]?\d+(?:\.\d+)?)\s*(?:的)?部分)?\s*的([上下])侧',tail)
        if not explicit:return None
        equ=tail[:explicit.start()]
        footer=tail[explicit.end():]
        clause=explicit[2]
        limits=[explicit[1]] if explicit[1] else []
    if not equ.strip() or re.search(r"且满足|还|约束|另一|截|外部|象限|卦限|(?<![A-Za-z0-9_])[xyz]\s*[<>=]",footer):
        return None
    e=_math(equ.strip())
    if e.free_symbols&set(XYZ)!=set(rest_axes):return None
    if e.is_polynomial(*rest_axes):
        if _degree(e,*rest_axes)!=2:return None
    else:
        t=e.as_coeff_Mul()[1]
        if not (t.is_Pow and t.exp==sp.S.Half and _degree(t.base,*rest_axes)==2):
            return None
    params=e.free_symbols-set(XYZ)
    for i,bound in enumerate(limits):
        pieces=re.split(r"(<=|>=|<|>)",normalize_math(bound))
        if len(pieces) not in (3,5):return None
        a=[_math(p) for p in pieces[::2]]
        support=set().union(*(q.free_symbols for q in a))
        if not support&set(XYZ) or support-set(XYZ)-params-{sp.Symbol('h',real=True),sp.Symbol('H',real=True)}:
            return None
        limits[i]=normalize_math(bound).replace('**','^')
    c=re.search(r"[,，。]\s*([A-Za-z])\s*(?:为|是)\s*大于\s*(?:零|0)\s*的常数",footer)
    if c:
        if sp.Symbol(c[1],real=True) not in params:return None
        limits.append(c[1]+">0")
    if clause:
        if z0!=z:return None  # 上/下 are always relative to Cartesian z.
        limits.append("法向:z"+("+" if clause=="上" else "-"))
    return "; ".join([f"{z0} = {_out(e)}",*limits]),"只保留图形曲面，把截取条件作为范围，并保留上侧或下侧法向。"


def _declared_surface(s):
    # The geometry noun, not the integral or a normal-vector expression,
    # anchors the single equality. Outside this narrow grammar abstain.
    desc=r"(?:旋转抛物面|抛物面壳|上半球面|下半球面|半球面|圆锥面|圆柱面|抛物柱面|柱面|锥面|椭球面|单位球面|球面|抛物面|平面|曲面)"
    if re.search(r"全表面|整个表面|整个边界|交线|旋转一周|挖去|除去|连接|介于|被平面|被柱面|被圆柱面|所围|分别|外部|之外|另外|且满足",s):
        return None
    subj=r"(?:[ΣS](?:\^\{\+\})?\s*(?:是|为|取|:)\s*|^\s*(?:求)?(?="+desc+r"))"
    match=re.search(subj+r"("+desc+r")\s*",s)
    if not match:
        return None
    text=s[match.end():]
    name=match[1]
    # Stop before normal/flux/density commentary, not before a mathematical bound.
    end=re.search(r"(?:[,，。;；]\s*(?=在?点|P\b|点|取[上下]|其|此|求|若|[ρμ]|[∬∯ΣS]|则)|\s*上任意?一点|\s*上任一点|\s*的质量|\s*则(?=\s*[∬∯])|[。；])",text)
    if end:
        text=text[:end.start()]
    text=text.strip().rstrip(',;: ')
    axial_side=re.search(r"的([上下])侧\s*$",text)
    if not text or re.search(r"投影|内的部分|裁剪",text) and '第一卦限' not in text:
        return None
    qualifier=[]
    def octant(m):
        qualifier.extend(['x >= 0','y >= 0','z >= 0']);return ''
    text=re.sub(r"\s*(?:在第一卦限内(?:的)?|的第一卦限)部分(?:的[上下]侧)?\s*$",octant,text)
    def upper(m):
        qualifier.append('z >= 0');return ''
    text=re.sub(r"\s*在\s*xOy\s*面(?:的)?上方(?:的)?部分\s*$",upper,text)
    # When the problem explicitly selects z>0, keep that strict inequality.
    cut=re.search(r"\s*(\([^()]*[<>][^()]*\))\s*(?:的(?:上侧|下侧))?\s*$",text)
    extracted=None
    if cut:
        extracted=cut[1][1:-1]
        text=text[:cut.start()]
    if re.search(r"的上半部分\s*$",text):
        text=re.sub(r"\s*的上半部分\s*$",'',text)
        if not extracted:
            qualifier.append('z >= 0')
    radial=re.search(r"的(外|内)侧\s*$",text) if name in ("球面","椭球面") else None
    text=re.sub(r"\s*的(?:上侧|下侧|外侧|内侧)\s*$","",text)
    if name in ('上半球面','下半球面'):
        explicit_side=re.fullmatch(r"(.+?)[,，、]\s*(z\s*(?:>=|<=|>|<|≥|≤)\s*0)\s*",text,re.S)
        if explicit_side:
            side=normalize_math(explicit_side[2]).replace(' ','')
            if ((name=='上半球面') != side.startswith('z>')): return None
            qualifier.append(side)
            text=explicit_side[1]
        elif not extracted:
            qualifier.append('z >= 0' if name=='上半球面' else 'z <= 0')
    if text.count('=')!=1:
        return None
    p,q=text.split('=',1)
    a,b=_math(p),_math(q)
    residual=a-b
    if name=="单位球面" and sp.expand(residual)!=x*x+y*y+z*z-1:
        return None
    if not residual.free_symbols&set(XYZ):
        return None
    if re.search(r"[,，]\s*[ahrR]\s*为大于零的常数",s[match.end():]):
        if (param:=re.search(r"[,，]\s*([ahrR])\s*为大于零的常数",s[match.end():])) and param[1] in {str(s) for s in residual.free_symbols}:
            qualifier.append(param[1]+" > 0")
    if extracted:
        g=normalize_math(extracted)
        terms=re.split(r"<=|>=|<|>",g)
        if not 2<=len(terms)<=3:
            return None
        as_expr=[_math(t) for t in terms]
        if len(terms)==3 and as_expr[1] not in XYZ:
            return None
        qualifier.append(g.replace("**","^"))
    if axial_side and not radial:
        rate=sp.diff(residual,z)
        if rate.free_symbols-set(XYZ):  # symbolic graph scale needs a premise
            if rate.is_Symbol and extracted and re.fullmatch(r"0\s*<=\s*z\s*<=\s*"+re.escape(str(rate)),normalize_math(extracted).strip()):
                qualifier.append(str(rate)+" > 0")
            elif (-rate).is_Symbol and extracted and re.fullmatch(r"0\s*<=\s*z\s*<=\s*"+re.escape(str(-rate)),normalize_math(extracted).strip()):
                qualifier.append(str(-rate)+" > 0")
            else:
                return None
        elif rate.is_nonzero is not True or rate.free_symbols:
            return None
        graph=sp.simplify(z-residual/rate)
        if z in graph.free_symbols:return None
        a,b=z,graph
        qualifier.append("法向:z"+("+" if axial_side[1]=="上" else "-"))
    if radial:
        qualifier.append("法向:"+radial[1])
    return "; ".join([f"{_out(a)} = {_out(b)}",*qualifier]),"按题干保留曲面的等式，以及明示的坐标范围；法向上的文字不改变曲面本身。"

def _rotated_root_surface(s):
    # A nonnegative meridian r=sqrt(affine axis), explicit full revolution,
    # and two numeric limits. The other coordinate plane stays zero.
    if re.search(_MORE+r"|整个边界|全表面|所围|旋转半周|两周",s):
        return None
    m=re.search(r"([xyz])O([xyz])\s*平面上的曲线段\s*([xyz])\s*=\s*(?:√|sqrt)\(([^()]+)\)\s*\(([^()]+)\)\s*绕\s*([xyz])\s*轴旋转一周所生成的曲面",s)
    if not m or m[3]==m[6] or {m[1],m[2]}!={m[3],m[6]}:
        return None
    lo,op,axis,oq,hi=_comparison(m[5])
    if str(axis)!=m[6] or op not in ("<","<=") or oq not in ("<","<=") or lo.free_symbols or hi.free_symbols or (hi-lo).is_positive is not True:
        return None
    q=_math(m[4])
    if q.free_symbols!={axis} or _degree(q,axis)>1:
        return None
    depths=[q.subs(axis,h) for h in (lo,hi)]
    if not all(v.is_nonnegative is True for v in depths) or not any(v.is_positive is True for v in depths):
        return None
    radii=[v for v in XYZ if v!=axis]
    return f"{_out(sum(v**2 for v in radii))} = {_out(q)}; {_out(lo)} {op} {axis} {oq} {_out(hi)}","保留母线绕指定坐标轴整周旋转的侧面，两个参数端点只限定高度。"
