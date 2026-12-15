"""Native, GUI-independent numerical geometry generation.

The display box clips a mathematical object; it never adds a physical cap.
For an inequality intersection the complete boundary is extracted as one mesh
before partitioning by the defining constraint. Thus genuine end caps are
included without introducing artificial box faces. Meshes are approximations
at the requested resolution, not symbolic or CAD boundary representations.
"""
from __future__ import annotations

import ast
import math
from collections import defaultdict

import numpy as np
import sympy as sp

from .spec import GeometryError, GeometryResult, GeometrySpec, Polyline, SurfaceMesh

_XYZ = sp.symbols("x y z", real=True)
_PALETTE = ((.36, .69, .81), (.75, .55, .34), (.31, .70, .51),
            (.67, .49, .77), (.85, .66, .29), (.45, .61, .85))
_FUNCS = {name: getattr(sp, name) for name in
          ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh",
           "cosh", "tanh", "sqrt", "exp", "log", "Abs", "Min", "Max")}
_FUNCS.update({"ln": sp.log, "abs": sp.Abs})


def _expr(source: str, parameters: dict[str, float]) -> sp.Expr:
    """Parse a deliberately small mathematical AST without eval/sympify input."""
    if not isinstance(source, str) or len(source) > 8192:
        raise GeometryError("公式为空或过长。")
    try:
        tree = ast.parse(source.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise GeometryError(f"无法解析公式：{source}") from exc
    if sum(1 for _ in ast.walk(tree)) > 600:
        raise GeometryError("公式过于复杂。")
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(float(node.value)) or abs(node.value) > 1e100:
                raise GeometryError("公式含无效数值。")
            return sp.Integer(node.value) if type(node.value) is int else sp.Float(node.value)
        if isinstance(node, ast.Name):
            if node.id in parameters:
                value = float(parameters[node.id])
                if not math.isfinite(value):
                    raise GeometryError("参数必须为有限实数。")
                return sp.Float(value)
            if node.id in ("pi", "e", "E"):
                return sp.pi if node.id == "pi" else sp.E
            if node.id not in ("x", "y", "z", "t", "u", "v"):
                raise GeometryError(f"存在未指定的参数：{node.id}")
            return sp.Symbol(node.id, real=True)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return a + b
            if isinstance(node.op, ast.Sub): return a - b
            if isinstance(node.op, ast.Mult): return a * b
            if isinstance(node.op, ast.Div): return a / b
            if isinstance(node.op, ast.Pow):
                if b.is_number and (abs(float(b)) > 64 or (a.is_number and abs(float(a)) > 1e10 and float(b) > 10)):
                    raise GeometryError("指数过大。")
                return a ** b
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords
                and len(node.args) <= (24 if node.func.id in ("Min","Max") else 3)):
            return _FUNCS[node.func.id](*(visit(arg) for arg in node.args))
        raise GeometryError("公式只允许数字、数学变量和受支持的数学函数。")
    try:
        result = visit(tree.body)
    except GeometryError:
        raise
    except Exception as exc:
        raise GeometryError("公式包含无效运算。") from exc
    if result.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I):
        raise GeometryError("公式不具有有效的实数定义。")
    return result


def _inequalities(spec):
    result = []
    for source in spec.inequalities:
        try:
            node = ast.parse(source.replace("^", "**"), mode="eval").body
        except (SyntaxError, ValueError) as exc:
            raise GeometryError(f"无效不等式：{source}") from exc
        if not isinstance(node, ast.Compare):
            raise GeometryError("区域约束必须是不等式。")
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            a = _expr(ast.unparse(left), spec.parameters)
            b = _expr(ast.unparse(right), spec.parameters)
            if isinstance(op,(ast.Lt,ast.Gt)) and a==b:
                raise GeometryError("严格不等式不能在两侧相等时成立。")
            if isinstance(op, (ast.Lt, ast.LtE)):
                result.append((a-b, source))
            elif isinstance(op, (ast.Gt, ast.GtE)):
                result.append((b-a, source))
            else:
                raise GeometryError("仅支持 <、<=、>、>= 区域约束。")
            left = right
    nonconstant=[]
    for expr,label in result:
        if not expr.free_symbols:
            if float(expr)>0:
                raise GeometryError("不等式约束无解。")
        else:
            nonconstant.append((expr,label))
    return nonconstant


def _point_satisfies(spec,point):
    """Honor strict inequalities for zero-dimensional results as well."""
    for source in spec.inequalities:
        node=ast.parse(source.replace("^","**"),mode="eval").body
        left=node.left
        for op,right in zip(node.ops,node.comparators):
            a=float(_eval_points(_expr(ast.unparse(left),spec.parameters),point)[0])
            b=float(_eval_points(_expr(ast.unparse(right),spec.parameters),point)[0])
            if isinstance(op,ast.Lt) and not a<b:return False
            if isinstance(op,ast.LtE) and not a<=b+1e-10:return False
            if isinstance(op,ast.Gt) and not a>b:return False
            if isinstance(op,ast.GtE) and not a>=b-1e-10:return False
            left=right
    return True


def _bounds(spec):
    try:
        a = np.asarray(spec.display_bounds, dtype=float)
    except (ValueError, TypeError) as exc:
        raise GeometryError("显示范围必须是六个有限数。") from exc
    if a.shape != (6,) or not np.isfinite(a).all() or np.any(a[1::2] <= a[::2]):
        raise GeometryError("显示范围必须是递增的有限区间。")
    if np.max(np.abs(a)) > 1e12 or np.min(a[1::2]-a[::2]) < 1e-10:
        raise GeometryError("显示范围过大或过小，请调整单位。")
    return a


def _function(expr, symbols):
    extra = expr.free_symbols - set(symbols)
    if extra:
        raise GeometryError("公式存在未确定变量：" + ", ".join(str(s) for s in extra))
    if expr.has(sp.Min,sp.Max):
        from sympy.printing.numpy import NumPyPrinter
        class RegionPrinter(NumPyPrinter):
            def _extreme(self, node, name):
                terms=iter(map(self._print,node.args))
                value=next(terms)
                for term in terms:
                    value=f"numpy.{name}({value}, {term})"
                return value
            def _print_Min(self,node):
                return self._extreme(node,"minimum")
            def _print_Max(self,node):
                return self._extreme(node,"maximum")
        function = sp.lambdify(symbols,expr,modules="numpy",cse=True,printer=RegionPrinter())
    else:
        function = sp.lambdify(symbols, expr, modules="numpy", cse=True)
    def evaluate(*args):
        with np.errstate(all="ignore"):
            try:
                raw = np.asarray(function(*args))
                if np.iscomplexobj(raw):
                    raw = np.where(np.abs(raw.imag) < 1e-12, raw.real, np.nan)
                return np.broadcast_to(np.asarray(raw, dtype=float), np.broadcast_shapes(*(np.shape(a) for a in args)))
            except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
                raise GeometryError("公式在给定范围内无法进行实数计算。") from exc
    return evaluate


def _eval_points(expr, points):
    return _function(expr, _XYZ)(points[:, 0], points[:, 1], points[:, 2])


def _interval(expr,ranges):
    """Conservative real interval for continuity checks, never sampling a pole."""
    if expr.is_number:
        try:value=float(expr);return (value,value)
        except (TypeError,ValueError):return (-np.inf,np.inf)
    if expr.is_Symbol:return ranges.get(expr,(-np.inf,np.inf))
    children=[_interval(arg,ranges) for arg in expr.args]
    if expr.is_Add:return (sum(a for a,b in children),sum(b for a,b in children))
    if expr.is_Mul:
        lo,hi=1.,1.
        for a,b in children:
            products=(lo*a,lo*b,hi*a,hi*b)
            if any(math.isnan(p) for p in products):return (-np.inf,np.inf)
            lo,hi=min(products),max(products)
        return lo,hi
    if expr.is_Pow:
        (a,b),(lo,hi)=children
        if lo!=hi or not math.isfinite(lo):return (-np.inf,np.inf)
        power=lo
        if power<0:
            if a<=0<=b:return (-np.inf,np.inf)
            positive=_interval(expr.base**(-expr.exp),ranges)
            if positive[0]<=0<=positive[1]:return (-np.inf,np.inf)
            return tuple(sorted((1/positive[0],1/positive[1])))
        if not power.is_integer() and a<0:return (-np.inf,np.inf)
        try:
            values=[a**power,b**power]
            if power.is_integer() and int(power)%2==0 and a<=0<=b:values.append(0.)
            return min(values),max(values)
        except (ValueError,OverflowError,ZeroDivisionError):return (-np.inf,np.inf)
    if expr.func in (sp.Min,sp.Max):
        operation=min if expr.func==sp.Min else max
        return (operation(a for a,b in children),operation(b for a,b in children))
    if len(children)!=1:return (-np.inf,np.inf)
    a,b=children[0]
    if not np.isfinite([a,b]).all():return (-np.inf,np.inf)
    function=expr.func
    if function==sp.Abs:return (0. if a<=0<=b else min(abs(a),abs(b)),max(abs(a),abs(b)))
    if function in (sp.sin,sp.cos):
        if b-a>=2*math.pi:return (-1.,1.)
        f=math.sin if function==sp.sin else math.cos
        phase=math.pi/2 if function==sp.sin else 0.
        values=[f(a),f(b)]
        for k in range(math.ceil((a-phase)/math.pi),math.floor((b-phase)/math.pi)+1):values.append((-1.)**k)
        return min(values),max(values)
    if function==sp.tan:
        if math.ceil((a-math.pi/2)/math.pi)<=math.floor((b-math.pi/2)/math.pi):return (-np.inf,np.inf)
        return math.tan(a),math.tan(b)
    monotonic={sp.exp:math.exp,sp.log:math.log,sp.atan:math.atan,sp.sinh:math.sinh,sp.tanh:math.tanh}
    if function in monotonic:
        if function==sp.log and a<=0:return (-np.inf,np.inf)
        try:return monotonic[function](a),monotonic[function](b)
        except (ValueError,OverflowError):return (-np.inf,np.inf)
    if function in (sp.asin,sp.acos):
        if a<-1 or b>1:return (-np.inf,np.inf)
        f=math.asin if function==sp.asin else math.acos
        return tuple(sorted((f(a),f(b))))
    if function==sp.cosh:
        try:return (1. if a<=0<=b else min(math.cosh(a),math.cosh(b)),max(math.cosh(a),math.cosh(b)))
        except OverflowError:return (-np.inf,np.inf)
    return (-np.inf,np.inf)


def _continuous(exprs,ranges):
    return all(np.isfinite(_interval(expr,ranges)).all() for expr in exprs)


def _periodic_resolution(exprs,symbols,ranges,cells):
    """Refuse evident aliasing rather than presenting missing periodic sheets."""
    for expr in exprs:
        for function in expr.atoms(sp.sin,sp.cos,sp.tan):
            phase=function.args[0]
            for symbol in symbols:
                derivative=sp.diff(phase,symbol)
                if derivative==0:continue
                # For a continuous phase that uses Abs, its derivative
                # can have bounded sign factors at kinks. Bound them only
                # here; do not relax the separate continuity check.
                signs=derivative.atoms(sp.sign)
                if signs:
                    subs={a:sp.Dummy(real=True) for a in signs}
                    lo,hi=_interval(derivative.xreplace(subs),{**ranges,**{v:(-1.,1.) for v in subs.values()}})
                else:
                    lo,hi=_interval(derivative,ranges)
                maximum=max(abs(lo),abs(hi))
                width=ranges[symbol][1]-ranges[symbol][0]
                if not math.isfinite(maximum) or maximum*width/cells>math.pi/4:
                    raise GeometryError("周期函数变化超过当前网格采样能力，请缩小显示范围或参数范围后重试。")


def _polydata(vertices, faces):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pd = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices), deep=True))
    pd.SetPoints(points)
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(faces)+1,3,dtype=np.int64),deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces,dtype=np.int64).ravel(),deep=True))
    pd.SetPolys(cells)
    return pd


def _arrays(pd):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(pd)
    tri.Update()
    pd = tri.GetOutput()
    if pd.GetNumberOfPoints() == 0 or pd.GetNumberOfPolys() == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    vertices = vtk_to_numpy(pd.GetPoints().GetData()).astype(float, copy=True)
    faces = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1,3).astype(np.int64,copy=True)
    return vertices, faces


def _clean(vertices, faces, tolerance):
    if len(faces) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    finite = np.isfinite(vertices).all(axis=1)
    good = finite[faces].all(axis=1)
    with np.errstate(all="ignore"):
        area = np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]]), axis=1)
    good &= np.isfinite(area) & (area > tolerance*tolerance*1e-4)
    faces = faces[good]
    if not len(faces):
        return np.empty((0,3)), np.empty((0,3), dtype=np.int64)
    # Welding is important for parametric seams and pole vertices.
    import vtk
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(_polydata(vertices, faces))
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(tolerance)
    clean.Update()
    return _arrays(clean.GetOutput())


def _clip_mesh(vertices, faces, exprs,with_fields=False):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    pd = _polydata(vertices, faces)
    # Preserve all fields through every interpolation. Re-evaluating a
    # nonlinear field at vertices created by an earlier clip can erase a
    # thin intersection, even when the two original fields differ by a
    # positive constant (for example the two rims of a planar annulus).
    for i,expr in enumerate(exprs):
        values = _eval_points(expr, vertices)
        if not np.isfinite(values).all():
            raise GeometryError("裁剪条件在曲面上存在无定义值，无法可靠裁剪。")
        array=numpy_to_vtk(np.ascontiguousarray(values),deep=True)
        array.SetName(f'geometry_clip_{i}')
        pd.GetPointData().AddArray(array)
    for i in range(len(exprs)):
        if pd.GetNumberOfPolys()==0:break
        pd.GetPointData().SetActiveScalars(f'geometry_clip_{i}')
        clip = vtk.vtkClipPolyData()
        clip.SetInputData(pd)
        clip.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        clip.SetValue(0)
        clip.InsideOutOn()
        clip.Update()
        pd = clip.GetOutput()
    vertices,faces=_arrays(pd)
    if with_fields:
        fields=np.stack([vtk_to_numpy(pd.GetPointData().GetArray(f'geometry_clip_{i}'))
                         for i in range(len(exprs))]) if len(vertices) else np.empty((len(exprs),0))
        return vertices,faces,fields
    return vertices,faces


def _box_exprs(bounds):
    return [a for i,s in enumerate(_XYZ) for a in (bounds[2*i]-s, s-bounds[2*i+1])]


def _linear_data(expr):
    try:
        poly = sp.Poly(expr, *_XYZ)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 1:
        return None
    coeff = np.array([float(sp.diff(expr, s)) for s in _XYZ])
    constant = float(expr.subs(dict.fromkeys(_XYZ, 0)))
    return coeff, constant


def _line_interval(point, direction, bounds, interval):
    lo, hi = interval
    for i in range(3):
        if abs(direction[i]) < 1e-14:
            if not bounds[2*i]-1e-10 <= point[i] <= bounds[2*i+1]+1e-10:
                return None
        else:
            ends = sorted(((bounds[2*i]-point[i])/direction[i], (bounds[2*i+1]-point[i])/direction[i]))
            lo, hi = max(lo, ends[0]), min(hi, ends[1])
    return (lo,hi) if hi >= lo and np.isfinite([lo,hi]).all() else None


def _line(spec, bounds, inequalities):
    t = sp.Symbol("t", real=True)
    if spec.parametric:
        if set(spec.parametric)!={"x","y","z"}:
            raise GeometryError("参数式必须同时给出 x、y、z。")
        exprs = [_expr(spec.parametric[str(s)], spec.parameters) for s in _XYZ]
        if any(e.free_symbols - {t} or sp.diff(e,t,2) != 0 for e in exprs):
            raise GeometryError("直线参数表达必须对 t 为一次或常数。")
        point = np.array([float(e.subs(t,0)) for e in exprs])
        direction = np.array([float(sp.diff(e,t)) for e in exprs])
    else:
        eqs = [_expr(e,spec.parameters) for e in spec.equations]
        data = [_linear_data(e) for e in eqs]
        if len(data) < 2 or any(d is None for d in data):
            raise GeometryError("直线需要有效参数式或两个独立的平面方程。")
        matrix = np.array([d[0] for d in data]); rhs = -np.array([d[1] for d in data])
        if np.linalg.matrix_rank(matrix) != 2:
            raise GeometryError("给出的方程未确定唯一空间直线。")
        point, *_ = np.linalg.lstsq(matrix,rhs,rcond=None)
        if not np.allclose(matrix@point,rhs,rtol=1e-8,atol=1e-9):
            raise GeometryError("直线方程组不相容。")
        direction = np.linalg.svd(matrix)[2][-1]
    if not np.isfinite(point).all() or not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-14:
        raise GeometryError("直线方向向量不能为零。")
    interval = tuple(spec.parameter_ranges.get("t", (-np.inf,np.inf)))
    if len(interval)!=2 or math.isnan(interval[0]) or math.isnan(interval[1]) or interval[1]<=interval[0]:
        raise GeometryError("参数范围无效。")
    for expr,_ in inequalities:
        along = sp.expand(expr.subs(dict(zip(_XYZ, [point[i]+direction[i]*t for i in range(3)]))))
        if sp.diff(along,t,2) != 0:
            raise GeometryError("直线的非线性裁剪条件暂不能可靠求解，请改写参数范围。")
        a,b = float(sp.diff(along,t)),float(along.subs(t,0))
        if abs(a)<1e-14:
            if b>1e-9: raise GeometryError("约束与直线无交集。")
        elif a>0: interval=(interval[0],min(interval[1],-b/a))
        else: interval=(max(interval[0],-b/a),interval[1])
    interval = _line_interval(point,direction,bounds,interval)
    if interval is None:
        raise GeometryError("直线在显示范围与约束内没有可见部分。")
    points = point+np.asarray(interval)[:,None]*direction
    if np.linalg.norm(points[1]-points[0]) < 1e-10:
        if not _point_satisfies(spec,points[:1]):raise GeometryError("严格约束下直线没有交集。")
        return GeometryResult(points=points[:1], warnings=["当前约束只留下一个点。"])
    return GeometryResult(lines=[Polyline(points,label=spec.title)])


def _refine_planar_rims(vertices,fields,nonlinear,linear,plane,bounds,step):
    """Refine clipping rims while retaining the plane and true linear seams."""
    if not len(vertices):return vertices
    # VTK's clipping interpolation can leave a small nonzero scalar on a
    # generated rim. Scale the ownership tolerance with each retained field.
    curves=np.abs(fields)<=1e-6*np.maximum(np.finfo(float).tiny,np.max(np.abs(fields),axis=1))[:,None]
    selected=np.flatnonzero(np.any(curves,axis=0))
    if not len(selected):return vertices
    p=vertices[selected].copy()
    expressions=[plane,*nonlinear,*linear,*_box_exprs(bounds)]
    scales=_scales(expressions,bounds)
    values=np.stack([_eval_points(e,p)/s for e,s in zip(expressions,scales)],axis=1)
    active=np.abs(values)<step*1e-6
    active[:,0]=True
    active[:,1:1+len(nonlinear)]=curves[:,selected].T
    patterns,inverse=np.unique(active,axis=0,return_inverse=True)
    funcs=[_function(e,_XYZ) for e in expressions]
    gradient=[[_function(sp.diff(e,s),_XYZ) for s in _XYZ] for e in expressions]
    for group,mask in enumerate(patterns):
        ids=np.flatnonzero(inverse==group);chosen=np.flatnonzero(mask)
        points=p[ids].copy()
        for _ in range(10):
            value=np.stack([funcs[i](*points.T)/scales[i] for i in chosen],axis=1)
            jac=np.stack([np.stack([f(*points.T)/scales[i] for f in gradient[i]],axis=1) for i in chosen],axis=1)
            delta=np.einsum('nji,njk,nk->ni',jac,np.linalg.pinv(jac@jac.transpose(0,2,1)),value)
            if not np.isfinite(delta).all():raise GeometryError("平面边界附近存在无法可靠求解的奇异点。")
            length=np.linalg.norm(delta,axis=1)
            delta*=np.minimum(1.,step/np.maximum(length,1e-30))[:,None]
            points-=delta
            if np.max(np.abs(value))<step*1e-11:break
        p[ids]=points
    result=vertices.copy();result[selected]=p
    return result


def _nonlinear_plane(spec,bounds,inequalities,data,quality):
    """Sample a constrained plane directly in two dimensions."""
    coefficient,constant=data
    height=int(np.argmax(np.abs(coefficient)))
    axes=tuple(i for i in range(3) if i!=height)
    cells=quality*2
    u,v=np.meshgrid(*(np.linspace(bounds[2*i],bounds[2*i+1],cells+1) for i in axes),indexing='ij')
    vertices=np.empty((u.size,3),dtype=float)
    vertices[:,axes[0]]=u.ravel();vertices[:,axes[1]]=v.ravel()
    vertices[:,height]=-(constant+coefficient[axes[0]]*u.ravel()+coefficient[axes[1]]*v.ravel())/coefficient[height]
    if not np.isfinite(vertices).all():raise GeometryError("平面坐标超出可表示的数值范围，请调整单位。")
    grid=np.arange(u.size).reshape(cells+1,cells+1)
    a,b,c,d=(p.ravel() for p in (grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]))
    faces=np.concatenate((np.stack((a,b,c),axis=1),np.stack((a,c,d),axis=1)))
    triangle=vertices[faces[0]]
    if np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])@coefficient<0:faces=faces[:,[0,2,1]]
    linear=[e for e,_ in inequalities if _linear_data(e) is not None]
    nonlinear=[e for e,_ in inequalities if _linear_data(e) is None]
    vertices,faces=_clip_mesh(vertices,faces,_box_exprs(bounds)+linear)
    if not len(faces):raise GeometryError("平面约束未留下可见面积。")
    used=vertices[np.unique(faces)]
    ranges={s:(used[:,i].min(),used[:,i].max()) for i,s in enumerate(_XYZ)}
    if not _continuous(nonlinear,ranges):
        raise GeometryError("平面裁剪公式在当前范围内可能存在极点或无定义值，请限制范围或改写条件。")
    vertices,faces,fields=_clip_mesh(vertices,faces,nonlinear,with_fields=True)
    step=float(max((bounds[2*i+1]-bounds[2*i])/cells for i in axes))
    vertices=_refine_planar_rims(vertices,fields,nonlinear,linear,_expr(spec.equations[0],spec.parameters),bounds,step)
    vertices,faces=_clean(vertices,faces,np.linalg.norm(bounds[1::2]-bounds[::2])*1e-11)
    if not len(faces):raise GeometryError("平面约束未留下可见面积，或细节小于当前网格精度。")
    used=vertices[np.unique(faces)]
    checks=[e for e,_ in inequalities]+_box_exprs(bounds)
    scales=_scales(checks,bounds)
    if any(np.max(_eval_points(e,used)/scale)>step*1e-6 for e,scale in zip(checks,scales)):
        raise GeometryError("平面薄层或裁剪交点小于当前精度能可靠表示的尺度，请提高精度或调整范围。")
    triangle=vertices[faces]
    normals=np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
    if np.any(normals@coefficient<0):
        raise GeometryError("平面裁剪边界发生折叠，当前精度不能可靠生成。")
    return GeometryResult(surfaces=[SurfaceMesh(vertices,faces,label=spec.title)],
                          lines=_mesh_edges(vertices,faces),
                          warnings=["平面区域按二维网格裁剪；非直线边界为有限精度近似。"],
                          statistics={'method':'planar_constraint_mesh',
                                      'sampling_spacing':tuple(float((bounds[2*i+1]-bounds[2*i])/cells) for i in axes)})


def _plane(spec,bounds,inequalities,quality=64):
    if len(spec.equations)!=1:
        raise GeometryError("平面必须有一个一般式方程。")
    expr = _expr(spec.equations[0],spec.parameters)
    data = _linear_data(expr)
    if data is None or np.linalg.norm(data[0])<1e-14:
        raise GeometryError("平面一般式需要非零法向量。")
    if any(_linear_data(e) is None for e,_ in inequalities):
        return _nonlinear_plane(spec,bounds,inequalities,data,quality)
    # Intersect the plane with box edges, then clip its convex polygon.
    corners = np.array([[bounds[2*i+(mask>>i&1)] for i in range(3)] for mask in range(8)])
    values = corners@data[0]+data[1]
    points=[]
    for i in range(8):
        for j in range(i+1,8):
            if (i^j).bit_count()!=1: continue
            if abs(values[i])<1e-10: points.append(corners[i])
            if abs(values[j])<1e-10: points.append(corners[j])
            if values[i]*values[j]<0:
                points.append(corners[i]+values[i]/(values[i]-values[j])*(corners[j]-corners[i]))
    if len(points)<3: raise GeometryError("平面与当前显示范围没有可见面积。")
    polygon=np.unique(np.round(np.asarray(points),12),axis=0)
    center=polygon.mean(axis=0); normal=data[0]/np.linalg.norm(data[0])
    axis=np.eye(3)[np.argmin(np.abs(normal))]; e1=np.cross(normal,axis);e1/=np.linalg.norm(e1);e2=np.cross(normal,e1)
    polygon=polygon[np.argsort(np.arctan2((polygon-center)@e2,(polygon-center)@e1))]
    for expr,_ in inequalities:
        coeff,c = _linear_data(expr); out=[]
        for p,q in zip(polygon,np.roll(polygon,-1,axis=0)):
            a,b=p@coeff+c,q@coeff+c
            if a<=1e-10: out.append(p)
            if (a<0<b) or (b<0<a): out.append(p+a/(a-b)*(q-p))
        if len(out)<3: raise GeometryError("平面约束未留下可见面积。")
        polygon=np.asarray(out)
    vertices=np.vstack([polygon.mean(axis=0),polygon]); count=len(polygon)
    faces=np.array([[0,1+i,1+(i+1)%count] for i in range(count)],dtype=np.int64)
    return GeometryResult(surfaces=[SurfaceMesh(vertices,faces,label=spec.title)],
                          lines=[Polyline(np.vstack([polygon,polygon[0]]),label="显示边缘 / 约束边界",surface_guide=True)])


def _scales(exprs,bounds):
    # Scale-invariant sign fields reduce the effect of differently written units.
    axes=[np.linspace(bounds[2*i],bounds[2*i+1],5) for i in range(3)]
    points=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
    scale=[]
    for expr in exprs:
        gradients=np.array([_eval_points(sp.diff(expr,s),points) for s in _XYZ]).T
        lengths=np.linalg.norm(gradients,axis=1)
        good=lengths[np.isfinite(lengths)&(lengths>1e-12)]
        scale.append(float(np.median(good)) if len(good) else 1.)
    return np.array(scale)


def _project(vertices,exprs,scales,step,bounds):
    """Improve isosurface interpolation without pretending to be exact CAD."""
    funcs=[_function(e,_XYZ) for e in exprs]
    gradients=[[_function(sp.diff(e,s),_XYZ) for s in _XYZ] for e in exprs]
    points=vertices.copy()
    fixed=np.isclose(points,bounds[::2],rtol=0,atol=step*1e-5)|np.isclose(points,bounds[1::2],rtol=0,atol=step*1e-5)
    for _ in range(8):
        values=np.array([f(*points.T)/sc for f,sc in zip(funcs,scales)])
        active=np.argmax(values,axis=0) if len(exprs)>1 else np.zeros(len(points),dtype=int)
        for j in range(len(exprs)):
            selected=np.flatnonzero(active==j)
            if not len(selected):continue
            p=points[selected]; val=values[j,selected]*scales[j]
            grad=np.array([f(*p.T) for f in gradients[j]]).T
            grad[fixed[selected]]=0
            denom=np.sum(grad*grad,axis=1)
            with np.errstate(all="ignore"):
                delta=grad*(val/np.where(denom>1e-20,denom,np.inf))[:,None]
            lengths=np.linalg.norm(delta,axis=1)
            delta*=np.minimum(1.,step/np.maximum(lengths,1e-30))[:,None]
            delta[~np.isfinite(delta).all(axis=1)]=0
            points[selected]-=delta
    return points


def _polyhedral_solid(spec,bounds,inequalities):
    """Exact convex halfspace facets, retaining sharp edges without voxel bevels."""
    from scipy.optimize import linprog
    unique=[];keys=set()
    for expr,label in inequalities:
        coeff,constant=_linear_data(expr);length=np.linalg.norm(coeff)
        if length<1e-14:continue
        key=tuple(np.round(np.r_[coeff/length,constant/length],12))
        if key not in keys:
            keys.add(key);unique.append((expr,label))
    data=[_linear_data(e) for e,_ in unique]+[_linear_data(e) for e in _box_exprs(bounds)]
    a=np.array([np.r_[v,np.linalg.norm(v)] for v,c in data]);b=-np.array([c for v,c in data])
    feasible=linprog([0,0,0,-1],A_ub=a,b_ub=b,bounds=[(None,None)]*3+[(0,None)],method="highs")
    if not feasible.success or feasible.x[3]<np.min(bounds[1::2]-bounds[::2])*1e-10:
        raise GeometryError("不等式未确定有体积的可见区域。")
    meshes=[];all_vertices=[];all_faces=[];all_labels=[];offset=0
    for j,(expr,label) in enumerate(unique):
        temporary=GeometrySpec("plane",title=label,equations=[str(expr)],display_bounds=tuple(bounds))
        try:
            result=_plane(temporary,bounds,[(e,l) for i,(e,l) in enumerate(unique) if i!=j])
        except GeometryError:
            continue
        mesh=result.surfaces[0]
        v,f=_clean(mesh.vertices,mesh.faces,np.linalg.norm(bounds[1::2]-bounds[::2])*1e-10)
        if not len(f):continue
        mesh=SurfaceMesh(v,f,label=label,color=_PALETTE[j%len(_PALETTE)])
        meshes.append(mesh);all_vertices.append(v);all_faces.append(f+offset);all_labels.extend([len(meshes)-1]*len(f));offset+=len(v)
    if not meshes:raise GeometryError("实体真实边界在显示范围之外；不会以显示盒替代实体。")
    vertices=np.vstack(all_vertices);faces=np.vstack(all_faces)
    # Weld across material boundaries to obtain continuous seam polylines.
    welded,reverse=np.unique(np.round(vertices,10),axis=0,return_inverse=True)
    lines=_mesh_edges(welded,reverse[faces],np.array(all_labels))
    clipped=bool(np.any(np.isclose(vertices,bounds[::2],rtol=0,atol=1e-9)) or np.any(np.isclose(vertices,bounds[1::2],rtol=0,atol=1e-9)))
    warnings=["对象被显示范围裁剪；裁剪处没有添加实体端盖。"] if clipped else []
    return GeometryResult(surfaces=meshes,lines=lines,warnings=warnings,statistics={"clipped":clipped,"max_boundary_residual":0.,"method":"convex_halfspace_facets"})


def _exact_quadric_center(expression):
    """Compute the stationary point and value before any float cancellation."""
    zero=dict.fromkeys(_XYZ,0)
    hessian=sp.hessian(expression,_XYZ)
    gradient=sp.Matrix([sp.diff(expression,s).subs(zero) for s in _XYZ])
    center=tuple(-hessian.inv()*gradient)
    value=sp.expand(expression).subs(dict(zip(_XYZ,center)))
    return center,value


def _stable_translated_implicit(spec, bounds, inequalities, quality):
    """Keep a tiny object at a large world coordinate well-conditioned."""
    from copy import copy
    fields=([(_expr(x,spec.parameters),True) for x in spec.equations]
            +[(x,False) for x,_ in inequalities])
    for expression,is_eq in fields:
        domain=_ellipsoid_domain(expression)
        if domain is None and is_eq:domain=_ellipsoid_domain(-expression)
        if domain is None:
            continue
        size=float(np.max(domain[1::2]-domain[::2]))
        origin_size=float(np.max(np.abs(domain)))
        if size<=0 or origin_size <= 10000*size:
            continue
        exact,_=_exact_quadric_center(expression)
        origin=np.array(exact,dtype=float)
        mapping={s:s+v for s,v in zip(_XYZ,exact)}
        def translated(expr):return sp.expand(expr.subs(mapping,simultaneous=True))
        clip=np.asarray(bounds)-np.repeat(origin,2)
        local=copy(spec)
        local.equations=[str(translated(_expr(x,spec.parameters))) for x in spec.equations]
        local.display_bounds=tuple(clip)
        part=_implicit(local,clip,[(translated(e),label) for e,label in inequalities],quality)
        for surface in part.surfaces:
            shift=surface.vertices+origin
            if not np.allclose(shift-origin, surface.vertices, rtol=0, atol=size*1e-5):
                raise GeometryError("\u5750\u6807\u5e73\u79fb\u91cf\u8fc7\u5927\uff0c\u539f\u5355\u4f4d\u65e0\u6cd5\u5206\u8fa8\u7f51\u683c\uff1b\u8bf7\u4f7f\u7269\u4f53\u79fb\u8fd1\u539f\u70b9\u6216\u66f4\u6362\u5355\u4f4d\u3002")
            surface.vertices=shift
        for line in part.lines:line.points=line.points+origin
        if part.points is not None:part.points=part.points+origin
        if "sampling_bounds" in part.statistics:
            part.statistics["sampling_bounds"]=tuple(np.asarray(part.statistics["sampling_bounds"])+np.repeat(origin,2))
        part.statistics["stable_local_origin"]=origin.tolist()
        return part
    return None


def _ellipsoid_domain(expr):
    """Analytic conservative enclosure, used for sampling, never as a solid cap."""
    try:
        poly=sp.Poly(expr,*_XYZ)
        if poly.total_degree()!=2:return None
        q=np.array([[float(sp.diff(expr,a,b)/2) for b in _XYZ] for a in _XYZ])
        eigen=np.linalg.eigvalsh(q)
        if eigen[0]<=max(abs(eigen[-1]),1)*1e-12:return None
        b=np.array([float(sp.diff(expr,s).subs(dict.fromkeys(_XYZ,0))) for s in _XYZ])
        center=np.linalg.solve(q,-b/2)
        value=float(expr.subs(dict(zip(_XYZ,center))))
        scale=max(1.,abs(float(expr.subs(dict.fromkeys(_XYZ,0)))))
        if value>=0 or abs(value)<scale*1e-9:
            exact,value_symbol=_exact_quadric_center(expr)
            center=np.array(exact,dtype=float)
            value=float(value_symbol)
        if value>=0:return None
        extent=np.sqrt(-value*np.diag(np.linalg.inv(q)))
        domain=np.array([v for pair in zip(center-extent*1.05,center+extent*1.05) for v in pair])
        if not np.isfinite(domain).all() or np.max(np.abs(domain))>1e12:return None
        return domain
    except (ValueError,TypeError,sp.PolynomialError,np.linalg.LinAlgError):
        return None


def _refine_ellipsoid_edge(vertices,faces,expr,planes,tolerance):
    """Keep genuine planar caps exactly planar while refining curved seams."""
    if not len(faces):return vertices
    centers=vertices[faces].mean(axis=1)
    planar=np.zeros(len(faces),dtype=bool)
    for coeff,c in planes:
        planar|=np.abs(centers@coeff+c)/np.linalg.norm(coeff)<tolerance
    selected=np.unique(faces[~planar])
    if not len(selected):return vertices
    p=vertices[selected].copy()
    masks=np.array([np.abs(p@a+c)/np.linalg.norm(a)<tolerance for a,c in planes],dtype=bool).T if planes else np.empty((len(p),0),bool)
    groups=defaultdict(list)
    for i,mask in enumerate(masks):groups[tuple(mask)].append(i)
    value=_function(expr,_XYZ);gradient=[_function(sp.diff(expr,s),_XYZ) for s in _XYZ]
    for mask,ids in groups.items():
        ids=np.array(ids,dtype=int);projection=np.eye(3)
        normals=np.array([planes[i][0] for i,on in enumerate(mask) if on])
        if len(normals):projection-=normals.T@np.linalg.pinv(normals@normals.T)@normals
        for _ in range(6):
            points=p[ids];v=value(*points.T);g=np.array([f(*points.T) for f in gradient]).T@projection
            denominator=np.sum(g*g,axis=1)
            delta=g*(v/np.where(denominator>1e-20,denominator,np.inf))[:,None]
            p[ids]-=delta
    result=vertices.copy();result[selected]=p
    return result


def _ellipsoid_solid(spec,bounds,inequalities,quality,nonlinear_index,domain):
    """Finite quadric plus planes: exact cap planes and continuous color seams."""
    expr=inequalities[nonlinear_index][0]
    base_spec=GeometrySpec("surface",title=spec.title,equations=[str(expr)],display_bounds=tuple(domain))
    base=_implicit(base_spec,domain,[],quality)
    vertices=base.surfaces[0].vertices;faces=base.surfaces[0].faces
    return _quadratic_solid_from_mesh(spec,bounds,inequalities,nonlinear_index,domain,vertices,faces,
                                      base.statistics['sampling_spacing'],'ellipsoid_exact_planar_caps')


def _elliptic_cylinder_mesh(expr,bounds,quality,phase=0.):
    """Closed proxy whose artificial end discs lie strictly outside display.

    The proxy caps are removed by the final uncapped display clip. They serve
    only to let the closed-surface clipper construct genuine mathematical caps.
    """
    try:
        poly=sp.Poly(expr,*_XYZ)
        if poly.total_degree()!=2:return None
        q=np.array([[float(sp.diff(expr,a,b)/2) for b in _XYZ] for a in _XYZ])
        eigen,vectors=np.linalg.eigh(q);eps=max(np.max(np.abs(eigen)),1)*1e-10
        if abs(eigen[0])>eps or eigen[1]<=eps:return None
        axis=vectors[:,0];e1=vectors[:,1];e2=vectors[:,2]
        if np.dot(np.cross(e1,e2),axis)<0:e2=-e2
        b=np.array([float(sp.diff(expr,s).subs(dict.fromkeys(_XYZ,0))) for s in _XYZ])
        if abs(b@axis)>eps:return None
        center=-sum((b@vectors[:,i])/(2*eigen[i])*vectors[:,i] for i in (1,2))
        value=float(expr.subs(dict(zip(_XYZ,center))))
        if value>=0:return None
        radii=np.sqrt(-value/eigen[1:])
        corners=np.array([[bounds[2*i+(m>>i&1)] for i in range(3)] for m in range(8)])
        heights=(corners-center)@axis;margin=np.linalg.norm(bounds[1::2]-bounds[::2])*.2
        lo,hi=heights.min()-margin,heights.max()+margin
        n=quality*4;theta=(np.arange(n)+phase)*(2*np.pi/n)
        ring=np.outer(np.cos(theta)*radii[0],e1)+np.outer(np.sin(theta)*radii[1],e2)
        vertices=np.vstack([center+lo*axis+ring,center+hi*axis+ring,center+lo*axis,center+hi*axis])
        faces=[]
        for i in range(n):
            j=(i+1)%n
            faces.extend([[i,j,n+j],[i,n+j,n+i],[2*n,j,i],[2*n+1,n+i,n+j]])
        domain=np.array([v for pair in zip(vertices.min(0),vertices.max(0)) for v in pair])
        spacing=(2*np.pi*max(radii)/n,(hi-lo),2*np.pi*max(radii)/n)
        return vertices,np.array(faces,dtype=np.int64),domain,spacing
    except (TypeError,ValueError,sp.PolynomialError,np.linalg.LinAlgError):
        return None


def _axial_quadric_data(expr):
    """An elliptic paraboloid or elliptic cone interior, in orthonormal axes.

    This recognizes quadratic coefficients, not variable names or a particular
    exercise. Translations, rotations and positive scalar multiples are allowed.
    The returned axis points toward the interior of a paraboloid.
    """
    try:
        if sp.Poly(expr,*_XYZ).total_degree()!=2:return None
        q=np.array([[float(sp.diff(expr,a,b)/2) for b in _XYZ] for a in _XYZ])
        eigen,vectors=np.linalg.eigh(q);eps=max(np.max(np.abs(eigen)),1)*1e-10
        if eigen[1]<=eps:return None
        b=np.array([float(sp.diff(expr,s).subs(dict.fromkeys(_XYZ,0))) for s in _XYZ])
        axis=vectors[:,0];e1=vectors[:,1];e2=vectors[:,2]
        if abs(eigen[0])<=eps:
            slope=-float(b@axis)
            if abs(slope)<=eps:return None  # cylinder has a separate path
            if slope<0:axis=-axis;slope=-slope
            center=-sum((b@vectors[:,i])/(2*eigen[i])*vectors[:,i] for i in (1,2))
            value=float(expr.subs(dict(zip(_XYZ,center))))
            center=center+(value/slope)*axis
            kind='paraboloid';rate=slope
        elif eigen[0]<-eps:
            center=np.linalg.solve(q,-b/2)
            value=float(expr.subs(dict(zip(_XYZ,center))))
            # Only true cones here: general hyperboloids retain the numerical
            # fallback rather than silently changing their mathematical domain.
            scale=max(1.,abs(float(expr.subs(dict.fromkeys(_XYZ,0)))),float(np.linalg.norm(q)))
            if abs(value)>scale*1e-9:return None
            kind='cone';rate=-eigen[0]
        else:return None
        if np.dot(np.cross(e1,e2),axis)<0:e2=-e2
        return dict(kind=kind,center=center,axis=axis,e1=e1,e2=e2,
                    eigen=eigen[1:],rate=rate)
    except (TypeError,ValueError,sp.PolynomialError,np.linalg.LinAlgError):
        return None


def _axial_quadric_mesh(expr,bounds,quality):
    """Closed proxy with temporary discs strictly beyond the display box.

    True constraint planes are capped by vtkClipClosedSurface. Afterwards the
    uncapped display clip removes every temporary disc. Radial rings sample
    the analytic quadratic, avoiding voxel-rounded or missing planar caps.
    """
    data=_axial_quadric_data(expr)
    if data is None:return None
    center,axis=data['center'],data['axis']
    corners=np.array([[bounds[2*i+(m>>i&1)] for i in range(3)] for m in range(8)])
    heights=(corners-center)@axis
    margin=max(np.linalg.norm(bounds[1::2]-bounds[::2])*.2,1e-6)
    n=quality*4;nr=quality*2
    theta=np.linspace(0,2*np.pi,n,endpoint=False)
    ellipse=(np.outer(np.cos(theta)/np.sqrt(data['eigen'][0]),data['e1'])+
             np.outer(np.sin(theta)/np.sqrt(data['eigen'][1]),data['e2']))
    vertices=[];faces=[]
    signs=(1.,) if data['kind']=='paraboloid' else (1.,-1.)
    for sign in signs:
        length=max(float((sign*heights).max())+margin,margin)
        # Uniform radius gives better curvature sampling near the vertex of a
        # paraboloid than uniform height. Cone meridians are already straight.
        radii=np.linspace(0,math.sqrt(data['rate']*length) if data['kind']=='paraboloid'
                          else math.sqrt(data['rate'])*length,nr+1)
        h=radii*radii/data['rate'] if data['kind']=='paraboloid' else radii/math.sqrt(data['rate'])
        offset=len(vertices);vertices.append(center)
        for radius,height in zip(radii[1:],h[1:]):
            vertices.extend(center+sign*height*axis+radius*ellipse)
        cap=len(vertices);vertices.append(center+sign*length*axis)
        part=[]
        for i in range(n):
            j=(i+1)%n
            part.append([offset,offset+1+j,offset+1+i])
            for k in range(nr-1):
                a=offset+1+k*n+i;b=offset+1+k*n+j
                part.extend([[a,b,b+n],[a,b+n,a+n]])
            last=offset+1+(nr-1)*n
            part.append([cap,last+i,last+j])
        if sign<0:part=[p[::-1] for p in part]
        faces.extend(part)
    vertices=np.asarray(vertices);faces=np.asarray(faces,dtype=np.int64)
    domain=np.array([v for pair in zip(vertices.min(0),vertices.max(0)) for v in pair])
    spacing=(float(radii[-1]*2*np.pi/n),float(length/nr),float(radii[-1]*2*np.pi/n))
    return vertices,faces,domain,spacing,data['kind']


def _capped_span_cone_surface(spec,bounds,inequalities,quality):
    """Exact rim and apex for one open cone nappe between axial planes."""
    expr=_expr(spec.equations[0],spec.parameters)
    for e in (expr,-expr):
        data=_axial_quadric_data(e)
        if data is not None and data['kind']=='cone':break
    else:return None
    center,axis=data['center'],data['axis']
    lo,hi=-math.inf,math.inf
    if not 2<=len(inequalities)<=4:return None
    for fence,_ in inequalities:
        pl=_linear_data(fence)
        if pl is None:return None
        nn,c=pl
        val=float(nn@axis)
        if abs(val)<1e-12 or np.linalg.norm(nn-val*axis)>1e-10*np.linalg.norm(nn):return None
        bound=-float(c+nn@center)/val
        if val<0:lo=max(lo,bound)
        else:hi=min(hi,bound)
    if not np.isfinite([lo,hi]).all() or hi<=lo or lo<0<hi:return None
    n=max(32,quality*4)
    t=np.arange(n)*2*math.pi/n
    u=data['e1']*math.sqrt(data['rate']/data['eigen'][0])
    v=data['e2']*math.sqrt(data['rate']/data['eigen'][1])
    ellipse=np.outer(np.cos(t),u)+np.outer(np.sin(t),v)
    v0=center+lo*axis+abs(lo)*ellipse
    v1=center+hi*axis+abs(hi)*ellipse
    i=np.arange(n);j=np.roll(i,-1)
    if lo==0:
        vertices=np.vstack([v1,center])
        faces=np.column_stack([np.full(n,n),j,i])
    elif hi==0:
        vertices=np.vstack([v0,center])
        faces=np.column_stack([i,j,np.full(n,n)])
    else:
        vertices=np.vstack([v0,v1])
        faces=np.vstack([np.column_stack([i,j,n+j]),np.column_stack([i,n+j,n+i])])
    # The rim is not a physical cap. If the mathematical surface leaves the
    # viewport, keep the existing general display clip behavior.
    if np.any(vertices<bounds[::2]-1e-10) or np.any(vertices>bounds[1::2]+1e-10):return None
    stats={'method':'analytic_axially_cut_open_cone','clipped':False}
    curves=[Polyline(np.vstack([w,w[0]]),"截平面边界",surface_guide=True) for z,w in ((lo,v0),(hi,v1)) if z!=0]
    return GeometryResult(surfaces=[SurfaceMesh(vertices,faces,spec.title,_PALETTE[0])],
                          lines=curves,statistics=stats)


def _quadratic_solid_from_mesh(spec,bounds,inequalities,nonlinear_index,domain,vertices,faces,spacing,method):
    import vtk
    expr=inequalities[nonlinear_index][0]
    # FlyingEdges' orientation is toward the low scalar side; caps require
    # outward faces for a positive-definite quadratic's bounded interior.
    # Translation must not change orientation. Center before the signed
    # volume sum to avoid cancellation for small objects far from the origin.
    tri=vertices[faces]-vertices.mean(axis=0)
    signed=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()
    if signed<0:faces=faces[:,[0,2,1]]
    plane_indices=[i for i in range(len(inequalities)) if i!=nonlinear_index]
    planes=[_linear_data(inequalities[i][0]) for i in plane_indices]
    if planes:
        collection=vtk.vtkPlaneCollection()
        for coeff,c in planes:
            plane=vtk.vtkPlane();plane.SetNormal(*(-coeff));plane.SetOrigin(*(-c*coeff/(coeff@coeff)));collection.AddItem(plane)
        clip=vtk.vtkClipClosedSurface();clip.SetInputData(_polydata(vertices,faces));clip.SetClippingPlanes(collection)
        clip.GenerateFacesOn();clip.GenerateOutlineOff();clip.SetTolerance(np.linalg.norm(domain[1::2]-domain[::2])*1e-10)
        clip.Update();vertices,faces=_arrays(clip.GetOutput())
        if not len(faces):raise GeometryError("平面约束与二次实体没有有体积的交集。")
    tolerance=np.linalg.norm(domain[1::2]-domain[::2])*1e-7
    vertices=_refine_ellipsoid_edge(vertices,faces,expr,planes,tolerance)
    # Display clipping creates no cap. It is deliberately applied last.
    vertices,faces=_clip_mesh(vertices,faces,_box_exprs(bounds))
    vertices=np.clip(vertices,bounds[::2],bounds[1::2])
    vertices,faces=_clean(vertices,faces,tolerance*1e-3)
    if not len(faces):raise GeometryError("实体边界在当前显示范围内不可见。")
    centers=vertices[faces].mean(axis=1)
    face_labels=np.full(len(faces),nonlinear_index,dtype=int)
    for i,(a,c) in zip(plane_indices,planes):
        face_labels[np.abs(centers@a+c)/np.linalg.norm(a)<tolerance]=i
    meshes=[SurfaceMesh(vertices,faces[face_labels==i],label=label,color=_PALETTE[i%len(_PALETTE)])
            for i,(_,label) in enumerate(inequalities) if np.any(face_labels==i)]
    clipped=bool(np.any(np.isclose(vertices,bounds[::2],rtol=0,atol=tolerance)) or np.any(np.isclose(vertices,bounds[1::2],rtol=0,atol=tolerance)))
    warnings=["曲面采用自适应采样；网格三角片为曲面的数值近似，真实平面端盖保持共面。"]
    if clipped:warnings.append("对象被显示范围裁剪；裁剪处没有添加实体端盖。")
    scales=_scales([e for e,_ in inequalities],domain)
    residual=np.abs(np.max(np.array([_eval_points(e,vertices)/s for (e,_),s in zip(inequalities,scales)]),axis=0))
    return GeometryResult(surfaces=meshes,lines=_mesh_edges(vertices,faces,face_labels),warnings=warnings,
                          statistics={"clipped":clipped,"sampling_bounds":tuple(float(v) for v in domain),
                                      "sampling_spacing":spacing,"max_boundary_residual":float(residual.max()),
                                      "method":method})


def _clip_labeled_box(vertices,faces,labels,bounds):
    """Clip a shared boundary mesh once, preserving its material seams.

    Mathematical boundary pieces share vertices before this operation. Cell
    labels survive VTK's interpolation, so display cuts never become an extra
    physical boundary and adjacent pieces do not acquire mismatched seams.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    pd=_polydata(vertices,faces)
    cell_labels=numpy_to_vtk(np.ascontiguousarray(labels,dtype=np.int64),deep=True)
    cell_labels.SetName('mathematical_boundary_index')
    pd.GetCellData().AddArray(cell_labels)
    for expression in _box_exprs(bounds):
        points,_=_arrays(pd)
        if not len(points):break
        values=_eval_points(expression,points)
        if np.all(values<=0):continue
        pd.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(values),deep=True))
        clip=vtk.vtkClipPolyData();clip.SetInputData(pd)
        clip.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        clip.SetValue(0);clip.InsideOutOn();clip.Update();pd=clip.GetOutput()
    triangle=vtk.vtkTriangleFilter();triangle.SetInputData(pd);triangle.Update();pd=triangle.GetOutput()
    vertices,faces=_arrays(pd)
    if not len(faces):return vertices,faces,np.empty(0,dtype=np.int64)
    labels=vtk_to_numpy(pd.GetCellData().GetArray('mathematical_boundary_index')).astype(np.int64,copy=True)
    return vertices,faces,labels


def _graph_solid(spec,bounds,inequalities,quality, *, wedge=False):
    """Boundary-aware meshing of a proved rectangular height-graph solid.

    Unlike extracting a maximum of signed fields, this samples each genuine
    boundary in its own two-dimensional domain. A single shared grid provides
    exact coordinate-plane walls and matching curved rims at any view scale.
    The height-order certificate forbids interior pinches/switching envelopes.
    """
    from .graph_domain import describe_graph_domain, describe_wedge_graph
    domain=(describe_wedge_graph if wedge else describe_graph_domain)(inequalities)
    if domain is None:return None
    axes=domain.base_axes;height=domain.height_axis
    symbols=tuple(_XYZ[i] for i in axes)
    ranges=dict(zip(symbols,domain.base_ranges))
    _periodic_resolution([domain.lower,domain.upper],symbols,ranges,quality*2)
    n=quality*2
    samples=[np.linspace(lo,hi,n+1) for lo,hi in domain.base_ranges]
    contact_idx=None
    if domain.isolated_pinch is not None:
        indices=[]
        for k,((lo,hi),ex) in enumerate(zip(domain.base_ranges,domain.isolated_pinch)):
            at=float(ex)
            if not lo<at<hi:raise GeometryError("相切坐标小于当前精度可分辨范围。")
            cut=max(1,min(n-1,round(n*(at-lo)/(hi-lo))))
            samples[k]=np.r_[np.linspace(lo,at,cut+1)[:-1],np.linspace(at,hi,n-cut+1)]
            indices.append(cut)
        contact_idx=tuple(indices)
    u,v=np.meshgrid(*samples,indexing='ij')
    low=_function(domain.lower,symbols)(u,v).copy()
    high=_function(domain.upper,symbols)(u,v).copy()
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise GeometryError("曲面在数学定义域中存在无定义值，不能可靠构造实体。")
    # Algebraically collapsed boundary rims must share exactly the same
    # vertices, including sin(pi)-style floating evaluation roundoff.
    gap=sp.factor(domain.upper-domain.lower)
    for coordinate,((lo,hi),symbol) in enumerate(zip(domain.base_exact_ranges,symbols)):
        for end,value in enumerate((lo,hi)):
            if sp.simplify(gap.subs(symbol,value))==0:
                if coordinate==0:high[0 if end==0 else -1,:]=low[0 if end==0 else -1,:]
                else:high[:,0 if end==0 else -1]=low[:,0 if end==0 else -1]
    if contact_idx is not None:
        high[contact_idx]=low[contact_idx]
    bad_interior=(high[1:-1,1:-1]<=low[1:-1,1:-1])
    if contact_idx is not None:bad_interior[contact_idx[0]-1,contact_idx[1]-1]=False
    if np.any(high<low) or np.any(bad_interior):
        raise GeometryError("上下曲面的数值顺序与数学证明不一致，请调整单位或公式。")
    if domain.base_mapping is not None:
        new_u=_function(domain.base_mapping[0],symbols)(u,v).copy()
        new_v=_function(domain.base_mapping[1],symbols)(u,v).copy()
        for end in domain.collapsed_outer_rims:
            row=0 if end==0 else -1
            new_u[row,:]=new_u[row,0];new_v[row,:]=new_v[row,0]
            low[row,:]=low[row,0];high[row,:]=high[row,0]
        u,v=new_u,new_v
    count=u.size
    vertices=np.empty((2*count,3),dtype=float)
    vertices[:,axes[0]]=np.tile(u.ravel(),2)
    vertices[:,axes[1]]=np.tile(v.ravel(),2)
    vertices[:count,height]=low.ravel();vertices[count:,height]=high.ravel()
    grid=np.arange(count,dtype=np.int64).reshape(n+1,n+1)
    a,b,c,d=grid[:-1,:-1].ravel(),grid[1:,:-1].ravel(),grid[1:,1:].ravel(),grid[:-1,1:].ravel()
    even=(np.indices((n,n)).sum(axis=0).ravel()%2)==0
    # Alternating diagonals avoid a directional integration bias for bilinear
    # saddles and leave every grid edge shared by both neighboring patches.
    base=np.concatenate((np.stack([a[even],b[even],c[even]],axis=1),
                         np.stack([a[even],c[even],d[even]],axis=1),
                         np.stack([a[~even],b[~even],d[~even]],axis=1),
                         np.stack([b[~even],c[~even],d[~even]],axis=1)))
    faces=[base[:,[0,2,1]],base+count]
    labels=[np.full(len(base),domain.lower_index,dtype=np.int64),
            np.full(len(base),domain.upper_index,dtype=np.int64)]
    # Counterclockwise rim in (u,v), viewed from positive height direction.
    rims=((grid[:,0],domain.base_constraint_indices[1][0]),
          (grid[-1,:],domain.base_constraint_indices[0][1]),
          (grid[::-1,-1],domain.base_constraint_indices[1][1]),
          (grid[0,::-1],domain.base_constraint_indices[0][0]))
    for rim,label in rims:
        first,second=rim[:-1],rim[1:]
        wall=np.concatenate((np.stack([first,second,second+count],axis=1),
                             np.stack([first,second+count,first+count],axis=1)))
        faces.append(wall);labels.append(np.full(len(wall),label,dtype=np.int64))
    faces=np.concatenate(faces);labels=np.concatenate(labels)
    if np.linalg.det(np.eye(3)[:,[*axes,height]])<0:faces=faces[:,[0,2,1]]
    # Exact welding only: a thin but positive layer must not disappear due to
    # a tolerance proportional to an unrelated display box or coordinate.
    vertices,reverse=np.unique(vertices,axis=0,return_inverse=True)
    faces=reverse[faces]
    points=vertices[faces]
    area=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)
    good=area>0;faces=faces[good];labels=labels[good]
    if np.any(labels<0):return None
    if not len(faces):raise GeometryError("给定上下边界没有形成具有体积的实体。")
    clipped=bool(np.any(vertices<bounds[::2]) or np.any(vertices>bounds[1::2]))
    if clipped:
        vertices,faces,labels=_clip_labeled_box(vertices,faces,labels,bounds)
        if not len(faces):raise GeometryError("实体的真实边界在当前显示范围内不可见。")
    meshes=[SurfaceMesh(vertices,faces[labels==i],label=label,color=_PALETTE[i%len(_PALETTE)])
            for i,(_,label) in enumerate(inequalities) if np.any(labels==i)]
    warnings=["上下曲面按实际数学定义域采样；平面边界保持共面，曲面三角片为数值近似。"]
    if contact_idx is not None:
        warnings.append("上下边界在单个已证明的相切点处厚度为零。模型保留该点，不作为可制造的普通实体网格。")
    if clipped:warnings.append("对象被显示范围裁剪；裁剪处没有添加实体端盖。")
    used=vertices[np.unique(faces)]
    exprs=[expression for expression,_ in inequalities]
    scales=_scales(exprs,np.asarray(domain.mathematical_bounds))
    residual=np.abs(np.max(np.array([_eval_points(expression,used)/scale
                                    for expression,scale in zip(exprs,scales)]),axis=0))
    return GeometryResult(surfaces=meshes,lines=_mesh_edges(vertices,faces,labels),warnings=warnings,
                          statistics={"clipped":clipped,"method":("shared_wedge_graph_boundaries" if wedge else "shared_graph_boundaries"),
                                      "sampling_bounds":domain.mathematical_bounds,
                                      "sampling_spacing":tuple(float(np.max(np.diff(w))) for w in samples),
                                      "isolated_pinch": [float(v) for v in domain.isolated_pinch] if domain.isolated_pinch else None,
                                      "max_boundary_residual":float(residual.max()),
                                      "graph_height_axis":str(_XYZ[height]),"graph_base_cells":n})


def _factor_provably_invisible(expression,bounds,inequalities):
    """Prove a polynomial factor has no visible real component.

    An empty independent factor must not hide the remaining factors. Skip
    only an interval proof of emptiness; numerical sampling/resolution and
    domain errors continue to fail the entire generation operation.
    """
    from .view_bounds import enclosed_interval
    domain=bounds.copy()
    enclosure=_ellipsoid_domain(expression)
    if enclosure is None:enclosure=_ellipsoid_domain(-expression)
    if enclosure is not None:
        domain[::2]=np.maximum(domain[::2],enclosure[::2])
        domain[1::2]=np.minimum(domain[1::2],enclosure[1::2])
        if np.any(domain[1::2]<domain[::2]):return True
    ranges={s:(domain[2*i],domain[2*i+1]) for i,s in enumerate(_XYZ)}
    lo,hi=enclosed_interval(expression,ranges)
    if lo>0 or hi<0:return True
    return any(enclosed_interval(constraint,ranges)[0]>0 for constraint,_ in inequalities)


def _concentric_ellipsoid_shell(spec,bounds,inequalities,quality):
    """Pair analytic homothetic walls on the same angular triangulation."""
    if len(inequalities)!=2:
        return None
    origin=dict.fromkeys(_XYZ,0)
    for outer_index,inner_index in ((0,1),(1,0)):
        outer=inequalities[outer_index][0]
        inner=-inequalities[inner_index][0]
        try:
            if any(sp.Poly(e,*_XYZ).total_degree()!=2 for e in (outer,inner)):
                continue
            q=sp.hessian(outer,_XYZ)/2
            q2=sp.hessian(inner,_XYZ)/2
            if q.is_positive_definite is not True or q2.is_positive_definite is not True:
                continue
            # A coefficient ratio, followed by an exact residual comparison,
            # proves the quadratic and linear parts proportional.
            reference=next(i for i in range(3) if q[i,i]!=0)
            ratio=sp.simplify(q2[reference,reference]/q[reference,reference])
            if ratio.is_positive is not True:
                continue
            offset=sp.expand(inner/ratio-outer)
            if offset.free_symbols or offset.is_positive is not True:
                continue
            center=-q.inv()*sp.Matrix([sp.diff(outer,s).subs(origin) for s in _XYZ])/2
            radius2=-sp.simplify(outer.subs(dict(zip(_XYZ,center)),simultaneous=True))
            inside2=sp.simplify(radius2-offset)
            if radius2.is_positive is not True or inside2.is_positive is not True:
                continue
            q_num=np.asarray(q,dtype=float)
            eig,basis=np.linalg.eigh(q_num)
            if eig[0]<=0 or not np.isfinite(eig).all():
                continue
            center_num=np.asarray(center,dtype=float).reshape(3)
            a,b=math.sqrt(float(radius2)),math.sqrt(float(inside2))
            inverse=(basis*(1/np.sqrt(eig)))@basis.T
            extent=a*np.linalg.norm(inverse,axis=1)
            if not np.isfinite([center_num,extent]).all():
                continue
            if np.any(center_num-extent<bounds[::2]) or np.any(center_num+extent>bounds[1::2]):
                return None  # The general path handles user-requested cropping.
            smallest_gap=(a-b)/math.sqrt(float(eig[-1]))
            scale=max(float(np.max(abs(center_num)+extent)),float(extent.max()))
            if smallest_gap<=128*np.finfo(float).eps*scale:
                raise GeometryError("椭球壳厚度小于双精度可分辨范围，请缩放或平移坐标。")
            import vtk
            sphere=vtk.vtkSphereSource()
            sphere.SetRadius(1.)
            sphere.SetThetaResolution(max(32,2*quality))
            sphere.SetPhiResolution(max(20,quality+1))
            sphere.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
            sphere.Update()
            vectors,faces=_arrays(sphere.GetOutput())
            directions=vectors/np.linalg.norm(vectors,axis=1)[:,None]
            aligned=directions@inverse.T
            tri=aligned[faces]
            if np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()<0:
                faces=faces[:,[0,2,1]]
            outer_vertices=center_num+a*aligned
            inner_vertices=center_num+b*aligned
            return GeometryResult(surfaces=[
                SurfaceMesh(outer_vertices,faces,inequalities[outer_index][1],_PALETTE[0]),
                SurfaceMesh(inner_vertices,faces[:,[0,2,1]],inequalities[inner_index][1],_PALETTE[1]),
            ],warnings=["同心相似椭球壳按同一角网格生成两壁；厚度不受体素采样间距限制，显示与体积仍为数值近似。"],
              statistics={"method":"analytic_homothetic_ellipsoid_shell","clipped":False,
                          "minimum_wall_scale":smallest_gap})
        except GeometryError:
            raise
        except (sp.PolynomialError,ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            continue
    return None


def _certified_two_radial_graphs(spec,bounds,inequalities,quality):
    """Closed side-to-side mesh for two radial graphs meeting at one rim."""
    if len(inequalities)!=3:return None
    rr=sp.Symbol('_r',real=True,nonnegative=True)
    for i,axis in enumerate(_XYZ):
        f,g=_XYZ[(i+1)%3],_XYZ[(i+2)%3]
        rho2=f*f+g*g
        qset=[(e,k) for e,k in inequalities if axis not in e.free_symbols]
        if len(qset)!=1:continue
        radial,key=qset[0]
        coef=radial.coeff(f,2)
        if coef.is_positive is not True or coef.free_symbols:continue
        rad2=sp.expand(rho2-radial/coef)
        if rad2.free_symbols or rad2.is_positive is not True:continue
        rad=sp.sqrt(rad2)
        heights={}
        for e,key0 in inequalities:
            if key0==key:continue
            a=sp.diff(e,axis)
            if a.free_symbols or a.is_nonzero is not True:break
            h=sp.simplify(axis-e/a)
            h0=sp.simplify(h.subs({f:rr,g:0}))
            if not h0.is_polynomial(rr) or sp.degree(h0,rr)>2 or sp.simplify(h-h0.subs(rr,sp.sqrt(rho2)))!=0:
                break
            side=1 if a.is_positive is True else -1
            heights[side]=(h0,key0)
        if set(heights)!={-1,1}:continue
        (lo,kl),(hi,kh)=heights[-1],heights[1]
        gap=sp.expand(hi-lo)
        if sp.simplify(gap.subs(rr,rad)).is_zero is not True or (gap.subs(rr,rad/2)).is_positive is not True:
            continue
        try:crit=sp.solve(sp.diff(gap,rr),rr)
        except (ValueError,NotImplementedError):continue
        samples=[sp.S.Zero,rad]+[q for q in crit if q.is_positive is True and (rad-q).is_positive is True]
        if not all((gap.subs(rr,q)).is_nonnegative is True for q in samples):continue
        n=quality*4;nr=max(20,quality)
        radii=np.linspace(0,float(rad),nr+1)
        theta=np.arange(n)*2*math.pi/n
        cir=np.array([np.cos(theta),np.sin(theta)])
        vertices=[];triangles={}
        common_rim=None;common_center=None
        for is_above,(poly,key1) in ( (False,(lo,kl)), (True,(hi,kh)) ):
            values=_function(poly,(rr,))(radii)
            ring=[]
            for j,(r,h) in enumerate(zip(radii,values)):
                if j==0 and common_center is not None:
                    ring.append(common_center);continue
                if j==nr and common_rim is not None:
                    ring.append(common_rim);continue
                coords=np.zeros((1 if j==0 else n,3))
                coords[:,i]=h
                if j:
                    coords[:,(i+1)%3]=r*cir[0];coords[:,(i+2)%3]=r*cir[1]
                idx=np.arange(len(vertices),len(vertices)+len(coords))
                vertices.extend(coords)
                ring.append(idx)
                if j==0 and gap.subs(rr,0).is_zero is True:common_center=idx
                if j==nr:common_rim=idx
            fs=[np.column_stack([np.full(n,ring[0][0]),ring[1],np.roll(ring[1],-1)])]
            for a,b in zip(ring[1:],ring[2:]):
                fs.append(np.column_stack([a,b,np.roll(b,-1)]))
                fs.append(np.column_stack([a,np.roll(b,-1),np.roll(a,-1)]))
            faces=np.vstack(fs)
            triangles[key1]=faces if is_above else faces[:,[0,2,1]]
        xyz=np.asarray(vertices)
        if np.any(xyz<bounds[::2]-1e-10) or np.any(xyz>bounds[1::2]+1e-10):return None
        out=[SurfaceMesh(xyz,t,k,_PALETTE[j]) for j,(k,t) in enumerate(triangles.items())]
        return GeometryResult(surfaces=out,statistics={"method":"certified_radial_graph_enclosure","clipped":False},
            warnings=["两张径向曲面采用同一个数学交圈，既不引入额外端盖，也不把外侧区域画入。"])
    return None

def _ordered_power_section_solid(spec,bounds,inequalities,quality):
    """Mesh a fully certified two-axis power-law sweep without voxel projection.

    At each positive height the two intervals form a rectangle. Connect
    matching rectangle sides, weld the zero-height apex, and cap the
    supplied upper height. No added caps are generated by display clipping.
    """
    if len(inequalities) not in (6,7,8):
        return None
    fields=[sp.expand(e) for e,_ in inequalities]
    for h in _XYZ:
        uv=[k for k in _XYZ if k!=h]
        levels=[]
        sides=[]
        caps=[]
        for f in fields:
            if f.free_symbols=={h} and sp.Poly(f,h).degree()==1:
                c=f.coeff(h)
                val=sp.expand(f-c*h)
                caps.append((-val/c,c))
            elif any(f.free_symbols=={k} and sp.Poly(f,k).degree()==1
                     and sp.Poly(f,k).nth(0)==0 and f.coeff(k).is_negative is True for k in uv):
                sides.append(next(k for k in uv if f.free_symbols=={k}))
            else:
                levels.append(f)
        hs=[loc for loc,c in caps if c.is_positive is True and loc.is_positive is True]
        bottoms=[loc for loc,c in caps if c.is_negative is True and loc==0]
        if len(caps)!=2 or len(hs)!=1 or len(bottoms)!=1 or len(levels)!=4 or len(set(sides))!=len(sides):
            continue
        axis_limits={}
        for k in uv:
            terms=[f for f in levels if f.free_symbols=={k,h}]
            ceilings=[]
            floors=[]
            powers=[]
            for f in terms:
                try:poly=sp.Poly(f,k,h)
                except sp.PolynomialError:break
                if len(poly.terms())!=2:break
                kh=f.coeff(h,1)
                if not kh.is_real or kh==0 or kh.free_symbols:break
                hrest=sp.expand(f-kh*h)
                power=sp.Poly(hrest,k).degree()
                if power not in (1,2) or hrest!=hrest.coeff(k,power)*k**power:break
                a=hrest.coeff(k,power)
                scale=sp.simplify(-kh/a)
                if scale.is_positive is not True:break
                powers.append(power)
                (ceilings if a.is_positive is True else floors).append(scale)
            if (len(terms)!=2 or len(powers)!=2 or powers[0]!=powers[1] or len(ceilings)!=1 or
                    len(floors)!=1 or (ceilings[0]-floors[0]).is_positive is not True or
                    (powers[0]==2 and k not in sides)):
                break
            axis_limits[k]=(float(floors[0]),float(ceilings[0]),powers[0])
        if len(axis_limits)!=2:
            continue
        height=float(hs[0])
        vertices=[(0.,0.,0.)]
        faces=[]
        levels=np.linspace(0.,1.,quality+1)[1:]**2*height
        for kk,zz in enumerate(levels):
            (lo1,hi1),(lo2,hi2)=[((zz*a)**(1/power),(zz*b)**(1/power))
                                  for a,b,power in [axis_limits[k] for k in uv]]
            vertices.extend([(lo1,lo2,zz),(hi1,lo2,zz),(hi1,hi2,zz),(lo1,hi2,zz)])
            for j in range(4):
                off=1+4*kk
                a,b=off+j,off+(j+1)%4
                if kk==0:faces.append((0,b,a))
                else:
                    faces.extend(((a-4,b-4,b),(a-4,b,a)))
        off=1+4*(quality-1)
        faces.extend(((off,off+1,off+2),(off,off+2,off+3)))
        order=[_XYZ.index(a) for a in [*uv,h]]
        vertices=np.asarray(vertices,dtype=float)[:,np.argsort(order)]
        if not np.isfinite(vertices).all():raise GeometryError("截面超出有限数值范围。")
        faces=np.asarray(faces,dtype=np.int64)
        if sum(order[i]>order[j] for i in range(3) for j in range(i+1,3))%2:
            faces=faces[:,::-1]
        automatic=spec.metadata.get('auto_bounds') and tuple(spec.display_bounds)==(-5.,5.,-5.,5.,-5.,5.)
        clipped=not automatic and (np.any(vertices<bounds[::2]) or np.any(vertices>bounds[1::2]))
        if clipped:
            vertices,faces=_clip_mesh(vertices,faces,_box_exprs(bounds))
        if not len(faces):raise GeometryError("实体不在显示范围内。")
        return GeometryResult(surfaces=[SurfaceMesh(vertices,faces,label="截面扫掠边界")],
              warnings=["按每一高度的两组真实边界扫掠。显示范围不添加人为端盖。"],
              statistics={"method":"certified_power_rectangle_sweep","clipped":bool(clipped)})
    return None


def _implicit(spec,bounds,inequalities,quality):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    is_solid=spec.kind=="solid"
    if spec.kind=="surface" and len(spec.equations)==1 and len(inequalities)==4:
        # When the sole equality factors into exactly the four bounding plane
        # constraints, its clipped zero set is the full outward boundary.
        fields=[e for e,_ in inequalities]
        if all(_linear_data(e) is not None for e in fields):
            try:
                zero=sp.Poly(_expr(spec.equations[0],spec.parameters),*_XYZ)
                product=sp.Poly(sp.prod(fields),*_XYZ)
                # Reject a match to a constant, only some faces, or any extra
                # factor. Strict constraints would exclude the corresponding face.
                inclusive=all("<=" in label or ">=" in label for _,label in inequalities)
                if (inclusive and zero.total_degree()==product.total_degree()==4 and
                        zero.monic()==product.monic()):
                    return _polyhedral_solid(spec,bounds,inequalities)
            except sp.PolynomialError:
                pass
    if is_solid:
        if spec.equations:
            raise GeometryError("实体需要不等式定义；等式约束应作为曲面或曲线处理。")
        exprs=[e for e,_ in inequalities]; labels=[s for _,s in inequalities]
        if not exprs:raise GeometryError("实体缺少不等式边界。")
        if all(_linear_data(e) is not None for e in exprs):
            return _polyhedral_solid(spec,bounds,inequalities)
        nonlinear=[i for i,e in enumerate(exprs) if _linear_data(e) is None]
        if len(nonlinear) in (2,4):
            sweep=_ordered_power_section_solid(spec,bounds,inequalities,quality)
            if sweep is not None:return sweep
        if len(nonlinear)==2 and len(inequalities)==2:
            shell=_concentric_ellipsoid_shell(spec,bounds,inequalities,quality)
            if shell is not None:return shell
        if len(nonlinear)==1:
            domain=_ellipsoid_domain(exprs[nonlinear[0]])
            if domain is not None:return _ellipsoid_solid(spec,bounds,inequalities,quality,nonlinear[0],domain)
            cylinder=_elliptic_cylinder_mesh(exprs[nonlinear[0]],bounds,quality)
            if cylinder is not None:
                def render_cylinder(raw):
                    vertices,faces,domain,spacing=raw
                    return _quadratic_solid_from_mesh(spec,bounds,inequalities,nonlinear[0],domain,vertices,faces,spacing,'elliptic_cylinder_exact_planar_caps')
                def closed(result):
                    t=np.vstack([s.faces for s in result.surfaces])
                    hedges=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]])
                    _,counts=np.unique(np.sort(hedges,axis=1),axis=0,return_counts=True)
                    return bool(len(counts) and np.all(counts==2))
                primary=render_cylinder(cylinder)
                if not closed(primary):
                    # The clipper may intersect an angular seam exactly.
                    # Try a half-cell angular shift only when it restores
                    # closed incidence; preserve genuine open display clips
                    # and the established geometry of other cylinder cases.
                    try:
                        alt=render_cylinder(_elliptic_cylinder_mesh(exprs[nonlinear[0]],bounds,quality,.5))
                        if closed(alt):return alt
                    except (GeometryError,ValueError,TypeError):
                        pass
                return primary
            axial=_axial_quadric_mesh(exprs[nonlinear[0]],bounds,quality)
            if axial is not None:
                vertices,faces,domain,spacing,kind=axial
                return _quadratic_solid_from_mesh(spec,bounds,inequalities,nonlinear[0],domain,vertices,faces,spacing,kind+'_exact_planar_caps')
        from .polar_domain import polar_solid
        polar=polar_solid(bounds,inequalities,quality) if len(nonlinear)>=2 else None
        if polar is not None:return polar
        graph=_graph_solid(spec,bounds,inequalities,quality)
        if graph is not None:return graph
        from .csg_mesh import build_csg_solid
        try:
            return build_csg_solid(spec,bounds,inequalities,quality)
        except GeometryError:
            certified=_certified_two_radial_graphs(spec,bounds,inequalities,quality)
            if certified is not None:return certified
            from .polar_domain import spherical_sector_solid
            spherical=spherical_sector_solid(bounds,inequalities,quality)
            if spherical is not None:return spherical
            # Prove the domain again in its own coordinates rather than
            # returning an unverified CSG surface or reducing mesh quality.
            wedge=_graph_solid(spec,bounds,inequalities,quality,wedge=True)
            if wedge is not None:return wedge
            raise
    else:
        if len(spec.equations)!=1:
            raise GeometryError("隐式曲面需要一个等式；多曲面交线请使用参数曲线。")
        exprs=[_expr(spec.equations[0],spec.parameters)];labels=[spec.title]
        # Repeated polynomial factors have the same zero set but no sign
        # crossing. Remove only multiplicities, retaining every real factor.
        try:
            exprs=[sp.Poly(exprs[0],*_XYZ).sqf_part().as_expr()]
        except sp.PolynomialError:
            pass
        try:
            factors=sp.factor_list(sp.Poly(exprs[0],*_XYZ))[1]
        except sp.PolynomialError:
            factors=[]
        if len(factors)>1:
            if len(factors)>12:raise GeometryError("曲面独立因子过多，请分开输入。")
            combined=GeometryResult();skipped=0
            for i,(factor,_) in enumerate(factors):
                expression=factor.as_expr()
                if _factor_provably_invisible(expression,bounds,inequalities):
                    skipped+=1
                    continue
                part=GeometrySpec('plane' if _linear_data(expression) is not None else 'surface',
                                  title=f'{spec.title} · 因子 {i+1}',equations=[str(expression)],display_bounds=tuple(bounds),parameters=spec.parameters)
                component=_plane(part,bounds,inequalities,quality) if part.kind=='plane' else _implicit(part,bounds,inequalities,quality)
                for mesh in component.surfaces:mesh.color=_PALETTE[i%len(_PALETTE)]
                combined.surfaces.extend(component.surfaces);combined.lines.extend(component.lines);combined.warnings.extend(component.warnings)
            if not combined.surfaces and not combined.lines:
                raise GeometryError("所有独立因子均已证明在当前范围及约束下没有可见实曲面。")
            combined.warnings.append("可约曲面按独立多项式因子分别显示，避免在交叉处生成伪连接面。")
            combined.statistics['method']='independent_polynomial_factors'
            combined.statistics['skipped_empty_factors']=skipped
            return combined
    for expr in exprs:
        if not expr.free_symbols:
            raise GeometryError("定义中包含常数约束，未确定可绘制边界。")
    sampling_bounds=bounds.copy()
    for expr in exprs:
        domain=_ellipsoid_domain(expr)
        if domain is None and not is_solid:domain=_ellipsoid_domain(-expr)
        if domain is not None:
            sampling_bounds[::2]=np.maximum(sampling_bounds[::2],domain[::2])
            sampling_bounds[1::2]=np.minimum(sampling_bounds[1::2],domain[1::2])
    if np.any(sampling_bounds[1::2]<=sampling_bounds[::2]):
        raise GeometryError("几何对象的范围与当前显示范围没有交集。")
    ranges={s:(sampling_bounds[2*i],sampling_bounds[2*i+1]) for i,s in enumerate(_XYZ)}
    if not _continuous(exprs,ranges):
        raise GeometryError("隐式公式在采样范围内可能存在断点、极点或无定义值，请缩小范围或使用参数式。")
    _periodic_resolution(exprs,_XYZ,ranges,quality)
    n=quality+1
    axes=[np.linspace(sampling_bounds[2*i],sampling_bounds[2*i+1],n) for i in range(3)]
    # vtkImageData uses x-fastest memory order.
    x,y,z=np.meshgrid(*axes,indexing="ij",sparse=True)
    scales=_scales(exprs,sampling_bounds)
    field=np.full((n,n,n),-np.inf)
    for expr,scale in zip(exprs,scales):
        values=_function(expr,_XYZ)(x,y,z)/scale
        if not np.isfinite(values).all():
            raise GeometryError("隐式公式在显示范围内含无定义值，请缩小范围或使用参数式。")
        field=np.maximum(field,values)
    if field.min()>0 or field.max()<0:
        raise GeometryError("显示范围内未发现边界；请核对公式或调整显示范围。")
    image=vtk.vtkImageData();image.SetDimensions(n,n,n)
    # FlyingEdges emits single-precision points. Extract in local coordinates
    # so a large absolute origin cannot quantize away a small object's detail.
    origin=(sampling_bounds[::2]+sampling_bounds[1::2])*.5
    image.SetOrigin(*(sampling_bounds[::2]-origin)); spacing=(sampling_bounds[1::2]-sampling_bounds[::2])/quality;image.SetSpacing(*spacing)
    image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(field.ravel(order="F")),deep=True))
    contour=vtk.vtkFlyingEdges3D();contour.SetInputData(image);contour.SetValue(0,0.);contour.ComputeNormalsOff();contour.Update()
    vertices,faces=_arrays(contour.GetOutput())
    vertices+=origin
    if not len(faces):raise GeometryError("该定义没有可解析的二维边界，或细节小于当前采样精度。")
    projected=_project(vertices,exprs,scales,float(np.max(spacing)),sampling_bounds)
    # Projection is confined to the display box; box boundaries are never filled.
    projected=np.clip(projected,bounds[::2],bounds[1::2])
    residual=np.max(np.array([np.abs(_eval_points(e,projected))/s for e,s in zip(exprs,scales)]),axis=0) if not is_solid else np.abs(np.max(np.array([_eval_points(e,projected)/s for e,s in zip(exprs,scales)]),axis=0))
    if not np.isfinite(residual).all() or np.quantile(residual,.99)>np.max(spacing)*.15:
        raise GeometryError("等值面残差过大，无法可靠显示；请调整公式或显示范围。")
    vertices,faces=_clean(projected,faces,float(np.max(spacing))*1e-7)
    if not is_solid and inequalities:
        vertices,faces=_clip_mesh(vertices,faces,[e for e,_ in inequalities])
    if not len(faces):raise GeometryError("约束未留下可见曲面。")
    meshes=[];face_labels=np.zeros(len(faces),dtype=int)
    if is_solid and len(exprs)>1:
        centers=vertices[faces].mean(axis=1)
        values=np.array([np.abs(_eval_points(e,centers))/s for e,s in zip(exprs,scales)])
        face_labels=np.argmin(values,axis=0)
    for i,label in enumerate(labels):
        selected=faces[face_labels==i]
        if len(selected):meshes.append(SurfaceMesh(vertices,selected,label=label,color=_PALETTE[i%len(_PALETTE)]))
    lines=_mesh_edges(vertices,faces,face_labels)
    clipped=bool(np.any(np.isclose(vertices,bounds[::2],atol=np.max(spacing)*1e-5)) or np.any(np.isclose(vertices,bounds[1::2],atol=np.max(spacing)*1e-5)))
    warnings=["曲面为数值网格近似；小于采样间距的结构可能无法显示。"]
    if clipped:warnings.append("对象被显示范围裁剪；裁剪处没有添加实体端盖。")
    return GeometryResult(surfaces=meshes,lines=lines,warnings=warnings,
                          statistics={"clipped":clipped,"sampling_bounds":tuple(float(s) for s in sampling_bounds),"sampling_spacing":tuple(float(s) for s in spacing),"max_boundary_residual":float(residual.max())})


def _mesh_edges(vertices,faces,labels=None):
    """Boundary/material seams as joined polylines, never individual triangle edges."""
    edge_faces=defaultdict(list)
    for j,face in enumerate(faces):
        for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            edge_faces[(min(a,b),max(a,b))].append(j)
    edges=[edge for edge,adj in edge_faces.items() if len(adj)==1 or (labels is not None and len(set(labels[adj]))>1)]
    if not edges:return []
    graph=defaultdict(set)
    for a,b in edges:graph[a].add(b);graph[b].add(a)
    output=[]
    while graph and len(output)<512:
        start=next((v for v,n in graph.items() if len(n)==1),next(iter(graph)))
        ids=[start];current=start
        while current in graph and graph[current]:
            following=next(iter(graph[current]));graph[current].remove(following);graph[following].remove(current)
            if not graph[current]:del graph[current]
            ids.append(following);current=following
            if current==start:break
        if current in graph and not graph[current]:del graph[current]
        if len(ids)>1:output.append(Polyline(vertices[ids],label="真实边界 / 显示裁剪边缘",surface_guide=True))
    return output


def _triangular_volume_certificate(expressions, symbols, intervals):
    """Prove injectivity by recursive strict monotonicity, not sampled points.

    In permuted coordinates one output depends on just the first parameter,
    the next on the first two; each strictly monotone diagonal then gives
    uniqueness of the next parameter for fixed preceding parameters.
    """
    from itertools import permutations
    from .view_bounds import enclosed_interval
    interval_map=dict(zip(symbols,intervals))
    free=[e.free_symbols for e in expressions]
    permutations3=tuple(permutations(range(3)))
    def permutation_sign(order):
        return -1 if sum(order[i]>order[j] for i in range(3) for j in range(i+1,3))%2 else 1
    for coordinates in permutations3:
        for parameters in permutations3:
            signs=[]
            prefix=set()
            for out,index in zip(coordinates,parameters):
                parameter=symbols[index]
                prefix.add(parameter)
                if parameter not in free[out] or not free[out].issubset(prefix):
                    break
                derivative=sp.diff(expressions[out],parameter)
                lo,hi=enclosed_interval(derivative,interval_map)
                if not np.isfinite([lo,hi]).all() or not (lo>0 or hi<0):
                    break
                signs.append(1 if lo>0 else -1)
            if len(signs)==3:
                return permutation_sign(coordinates)*permutation_sign(parameters)*math.prod(signs)
    return None


def _parametric_volume(spec,bounds,inequalities,quality,expressions,symbols,ranges):
    if inequalities:
        raise GeometryError("三参数实体的裁剪条件需直接写进参数区间。")
    interval_map=dict(zip(symbols,ranges))
    if not _continuous(expressions,interval_map):
        raise GeometryError("三参数映射在参数盒内不连续或实数定义域无法证明。")
    orientation=_triangular_volume_certificate(expressions,symbols,ranges)
    if orientation is None:
        raise GeometryError("三参数映射的全局一一对应无法证明；可能折叠或退化，请改用区域不等式。")
    _periodic_resolution(expressions,symbols,interval_map,quality)
    axes=[np.linspace(lo,hi,quality+1) for lo,hi in ranges]
    index={}
    parameter_points=[]
    face_lists=[]
    def vertex(point):
        if point not in index:
            index[point]=len(parameter_points)
            parameter_points.append(tuple(axis[k] for axis,k in zip(axes,point)))
        return index[point]
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        for high in (False,True):
            faces=[]
            for u in range(quality):
                for v in range(quality):
                    ids=[]
                    for m,n in ((0,0),(1,0),(1,1),(0,1)):
                        point=[0,0,0]
                        point[i]=quality if high else 0
                        point[j],point[k]=u+m,v+n
                        ids.append(vertex(tuple(point)))
                    a,b,c,d=ids
                    faces.extend(((a,b,c),(a,c,d)) if ((high and orientation>0) or (not high and orientation<0))
                                 else ((a,c,b),(a,d,c)))
            face_lists.append(np.asarray(faces,dtype=np.int64))
    pp=np.asarray(parameter_points)
    vertices=np.stack([_function(e,symbols)(*pp.T) for e in expressions],axis=1)
    if not np.isfinite(vertices).all():
        raise GeometryError("三参数映射输出了非有限坐标。")
    if np.any(np.ptp(vertices,axis=0)<=0):
        raise GeometryError("映射后的网格退化，无法用当前双精度坐标分辨。")
    all_faces=np.concatenate(face_lists)
    area=np.cross(vertices[all_faces[:,1]]-vertices[all_faces[:,0]],vertices[all_faces[:,2]]-vertices[all_faces[:,0]])
    if not np.isfinite(area).all() or np.any(np.linalg.norm(area,axis=1)==0):
        raise GeometryError("三参数映射的网格存在退化面，需重新缩放。")
    clipped=bool(np.any(vertices<bounds[::2]) or np.any(vertices>bounds[1::2]))
    meshes=[]
    for i,faces in enumerate(face_lists):
        points=vertices
        if clipped:
            points,faces=_clip_mesh(points,faces,_box_exprs(bounds))
            points,faces=_clean(points,faces,max(float(np.max(np.ptp(points,axis=0))) if len(points) else 0,1e-8)*1e-9)
        if len(faces):
            meshes.append(SurfaceMesh(points,faces,label=f"{symbols[i//2]}={ranges[i//2][i%2]:g}",color=_PALETTE[i]))
    if not meshes:
        raise GeometryError("三参数实体的真实边界在当前显示范围内不可见。")
    warnings=["三参数映射已通过单调三角结构证明一一对应；边界和体积仍是有限网格近似。"]
    if clipped:
        warnings.append("显示范围裁剪了参数实体，不添加人为端盖。")
    return GeometryResult(surfaces=meshes,warnings=warnings,statistics={"method":"injective_triangular_parameter_volume","clipped":clipped})


def _parametric(spec,bounds,inequalities,quality):
    if set(spec.parametric)!={"x","y","z"}:
        raise GeometryError("参数式必须同时给出 x、y、z。")
    exprs=[_expr(spec.parametric[s],spec.parameters) for s in ("x","y","z")]
    symbols=sorted(set().union(*(e.free_symbols for e in exprs)),key=str)
    parametric_solid=spec.kind=="solid" and len(symbols)==3
    if (not parametric_solid and not 1<=len(symbols)<=2) or any(str(s) not in ("t","u","v") for s in symbols):
        raise GeometryError("参数曲线需要一个参数，参数曲面需要两个参数。")
    ranges=[]
    for symbol in symbols:
        interval=spec.parameter_ranges.get(str(symbol))
        if interval is None or len(interval)!=2 or not np.isfinite(interval).all() or interval[1]<=interval[0]:
            raise GeometryError(f"参数 {symbol} 需要有限、递增的明确范围。")
        ranges.append(interval)
    if parametric_solid:
        return _parametric_volume(spec,bounds,inequalities,quality,exprs,symbols,ranges)
    interval_map=dict(zip(symbols,ranges))
    spiral=None
    if len(symbols)==1:
        from .compact_spiral import certify_log_spiral
        opened=spec.metadata.get("parameter_interval_open",{}).get(str(symbols[0]))
        spiral=certify_log_spiral(exprs,symbols[0],ranges[0],opened)
    if spiral is None:
        _periodic_resolution(exprs,symbols,interval_map,quality*8 if len(symbols)==1 else quality)
    if len(symbols)==2 and not _continuous(exprs,interval_map):
        raise GeometryError("参数曲面在给定范围内可能跨越极点或实数定义域边界；请拆分为连续、无奇点的参数范围。")
    if len(symbols)==1:
        if spiral is None:
            samples=np.linspace(*ranges[0],quality*8+1)
        else:
            # Uniform on log(t), so an angular step is uniformly bounded.
            # The omitted open tail is <10^-5 of the radius scale.
            relative_tail=1e-5
            _,_,rate,high=spiral
            width=-math.log(relative_tail)
            steps=max(quality*8,math.ceil(width*rate/(math.pi/12))) if rate<100_000 else 100_001
            if steps>12_288:
                raise GeometryError("对数螺线绕转过密，当前有限网格不能可靠显示。请缩小参数范围。")
            samples=high*np.exp(np.linspace(-width,0,steps+1))
            if spec.metadata.get("parameter_interval_open",{}).get(str(symbols[0]),[True,False])[1]:
                samples[-1]=np.nextafter(high,0.)
        points=np.stack([_function(e,symbols)(samples) for e in exprs],axis=1)
        segments=[];current=[];diag=np.linalg.norm(bounds[1::2]-bounds[::2])
        for segment,(p,q) in enumerate(zip(points,points[1:])):
            if spiral is None and not _continuous(exprs,{symbols[0]:(samples[segment],samples[segment+1])}):
                if len(current)>1:segments.append(np.array(current))
                current=[];continue
            if not np.isfinite([p,q]).all() or np.linalg.norm(q-p)>diag*.5:
                if len(current)>1:segments.append(np.array(current))
                current=[];continue
            delta=q-p;interval=_line_interval(p,delta,bounds,(0.,1.))
            if interval is None:
                if len(current)>1:segments.append(np.array(current))
                current=[];continue
            ends=p+np.array(interval)[:,None]*delta
            if inequalities and any(np.any(_eval_points(e,ends)>1e-8) for e,_ in inequalities):
                if len(current)>1:segments.append(np.array(current))
                current=[];continue
            if current and not np.allclose(current[-1],ends[0],atol=1e-8):
                if len(current)>1:segments.append(np.array(current))
                current=[]
            if not current:current.append(ends[0])
            current.append(ends[1])
        if len(current)>1:segments.append(np.array(current))
        if not segments:raise GeometryError("参数曲线在当前范围内没有可见部分。")
        warnings=["参数曲线及非线性裁剪按有限采样近似显示。"]
        if spiral:
            tail=max(spiral[:2])*1e-5
            warnings.append(f"原公式保留靠近原点的无穷绕转。绘图仅省去半径小于 {tail:.4g} 的尾端，不把原点画成端点。")
        return GeometryResult(lines=[Polyline(p,label=spec.title) for p in segments],warnings=warnings,
                              statistics={"verified_spiral_tail_cutoff": tail} if spiral else {})
    n=quality+1;u,v=np.meshgrid(np.linspace(*ranges[0],n),np.linspace(*ranges[1],n),indexing="ij")
    vertices=np.stack([_function(e,symbols)(u,v) for e in exprs],axis=-1).reshape(-1,3)
    ids=np.arange(n*n).reshape(n,n);a=ids[:-1,:-1].ravel();b=ids[1:,:-1].ravel();c=ids[1:,1:].ravel();d=ids[:-1,1:].ravel()
    faces=np.vstack([np.stack([a,b,c],axis=1),np.stack([a,c,d],axis=1)])
    vertices,faces=_clean(vertices,faces,np.linalg.norm(bounds[1::2]-bounds[::2])*1e-9)
    vertices,faces=_clip_mesh(vertices,faces,_box_exprs(bounds)+[e for e,_ in inequalities])
    vertices,faces=_clean(vertices,faces,np.linalg.norm(bounds[1::2]-bounds[::2])*1e-9)
    if not len(faces):raise GeometryError("参数曲面在当前范围内没有可见面积。")
    return GeometryResult(surfaces=[SurfaceMesh(vertices,faces,label=spec.title)],lines=_mesh_edges(vertices,faces),warnings=["参数曲面按有限网格采样显示。"])


def _intersection_curve(spec,bounds,inequalities,quality):
    """Trace a regular intersection on a mesh, refine against both equations."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    if len(spec.equations)!=2:
        raise GeometryError("隐式交线需要两个方程，或请提供参数曲线。")
    exprs=[_expr(e,spec.parameters) for e in spec.equations]
    # A nonlinear mesh gives better distributed circle samples than an
    # analytically triangulated single plane.
    if _linear_data(exprs[0]) is not None and _linear_data(exprs[1]) is None:
        exprs=exprs[::-1]
    source=GeometrySpec("surface",equations=[str(exprs[0])],display_bounds=tuple(bounds))
    surface=_implicit(source,bounds,[],quality)
    mesh=surface.surfaces[0];pd=_polydata(mesh.vertices,mesh.faces)
    values=_eval_points(exprs[1],mesh.vertices)
    if not np.isfinite(values).all():raise GeometryError("交线公式在曲面上含无定义值。")
    pd.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(values),deep=True))
    contour=vtk.vtkContourFilter();contour.SetInputData(pd);contour.SetValue(0,0.);contour.Update()
    clean=vtk.vtkCleanPolyData();clean.SetInputConnection(contour.GetOutputPort());clean.Update()
    stripper=vtk.vtkStripper();stripper.SetInputConnection(clean.GetOutputPort());stripper.JoinContiguousSegmentsOn();stripper.Update()
    output=stripper.GetOutput()
    if output.GetNumberOfLines()==0:raise GeometryError("没有检测到可解析的一维交线；交集可能为空、退化或小于采样精度。")
    points=vtk_to_numpy(output.GetPoints().GetData()).astype(float,copy=True)
    fixed=np.isclose(points,bounds[::2],rtol=0,atol=1e-7)|np.isclose(points,bounds[1::2],rtol=0,atol=1e-7)
    funcs=[_function(e,_XYZ) for e in exprs]
    gradients=[[_function(sp.diff(e,s),_XYZ) for s in _XYZ] for e in exprs]
    for _ in range(8):
        value=np.array([f(*points.T) for f in funcs]).T
        jacobian=np.stack([np.array([f(*points.T) for f in row]).T for row in gradients],axis=1)
        jacobian=np.where(fixed[:,None,:],0.,jacobian)
        gram=jacobian@jacobian.transpose(0,2,1)
        delta=np.einsum('nji,njk,nk->ni',jacobian,np.linalg.pinv(gram),value)
        if not np.isfinite(delta).all():raise GeometryError("交线附近存在奇异点，无法可靠求解。")
        points-=delta
    points=np.clip(points,bounds[::2],bounds[1::2])
    scales=_scales(exprs,bounds)
    residual=np.array([np.abs(f(*points.T))/s for f,s in zip(funcs,scales)])
    if not np.isfinite(residual).all() or residual.max()>np.linalg.norm(bounds[1::2]-bounds[::2])*1e-5:
        raise GeometryError("两曲面交线残差过大，无法可靠显示。")
    cells=output.GetLines();offsets=vtk_to_numpy(cells.GetOffsetsArray());connect=vtk_to_numpy(cells.GetConnectivityArray())
    lines=[]
    for start,stop in zip(offsets,offsets[1:]):
        ids=connect[start:stop];p=points[ids]
        if len(p)<2 or np.linalg.norm(np.diff(p,axis=0),axis=1).sum()<1e-9:continue
        valid=np.ones(len(p),dtype=bool)
        for e,_ in inequalities:valid&=_eval_points(e,p)<=1e-9
        # Separate excluded spans; do not bridge holes/invalid parts.
        splits=np.flatnonzero(np.diff(np.r_[False,valid,False].astype(int)))
        for a,b in zip(splits[::2],splits[1::2]):
            if b-a>=2:lines.append(Polyline(p[a:b],label=spec.title))
    if not lines:raise GeometryError("约束没有留下可见的一维交线。")
    return GeometryResult(lines=lines,warnings=["交线通过有限网格追踪并按两个方程校正；奇异或极小交集可能无法解析。"],
                          statistics={"max_boundary_residual":float(residual.max()),"method":"implicit_intersection_trace"})


def build_geometry(spec: GeometrySpec, quality: int=64) -> GeometryResult:
    """Build finite native meshes/lines; reject unsupported ambiguity explicitly.

    quality is the number of cells along an implicit-grid dimension, clamped to
    16..96 to bound a single extraction below one million voxels.
    """
    if not isinstance(spec,GeometrySpec):raise GeometryError("需要 GeometrySpec 数学定义。")
    try:quality=int(quality)
    except (TypeError,ValueError,OverflowError) as exc:raise GeometryError("网格质量必须是整数。") from exc
    quality=max(16,min(96,quality));bounds=_bounds(spec);inequalities=_inequalities(spec)
    if spec.metadata.get("auto_bounds") and not spec.metadata.get("auto_view_fit") and tuple(bounds)==(-5.,5.,-5.,5.,-5.,5.):
        from .view_bounds import fit_geometry_bounds
        fitted=fit_geometry_bounds(spec)
        if fitted is not None:
            fitted=np.asarray(fitted,dtype=float)
            widths=fitted[1::2]-fitted[::2]
            margin=.06*np.maximum(widths,max(float(np.max(widths)),1e-6)*.02)
            bounds=fitted.copy()
            bounds[::2]-=margin
            bounds[1::2]+=margin
            if not np.isfinite(bounds).all() or np.max(np.abs(bounds))>1e12:
                raise GeometryError("对象范围超出可表示区间，请调整单位。")
    if spec.metadata.get("boundary_of_solid"):
        # Reuse the certified solid boundary extractor, with the display
        # convention intact. The public object type remains a surface.
        from dataclasses import replace
        inner_metadata=dict(spec.metadata)
        inner_metadata.pop("boundary_of_solid")
        missing=inner_metadata.pop("missing_box_face",None)
        inner_metadata["geometry_dimension"]=3
        inner=replace(spec,kind="solid",metadata=inner_metadata)
        result=build_geometry(inner,quality)
        result.statistics["boundary_of_solid"]=True
        if missing is not None:
            dim,level=missing
            span=max(1.,abs(level),float(np.max(bounds[1::2]-bounds[::2])))
            def removed(sh):
                return bool(np.all(np.abs(sh.vertices[np.unique(sh.faces),dim]-level)<=span*1e-10))
            result.surfaces=[sh for sh in result.surfaces if not removed(sh)]
            if not result.surfaces:
                raise GeometryError("剩余五个面在当前范围内不可见。")
            result.lines=[line for line in result.lines if not line.surface_guide]
            result.statistics["surface_count"]=len(result.surfaces)
            result.statistics["triangle_count"]=sum(map(lambda sh:len(sh.faces),result.surfaces))
            result.statistics["line_count"]=len(result.lines)
            result.statistics["intentional_open_box_face"]=True
        return result
    if spec.kind=="point":
        try:point=np.array(spec.metadata["point"],dtype=float).reshape(1,3)
        except (KeyError,ValueError,TypeError) as exc:raise GeometryError("点缺少有效坐标。") from exc
        if not np.isfinite(point).all():raise GeometryError("点坐标必须为有限实数。")
        if np.any(point<bounds[::2]) or np.any(point>bounds[1::2]):raise GeometryError("点在显示范围之外。")
        if not _point_satisfies(spec,point):raise GeometryError("点不满足给定约束。")
        result=GeometryResult(points=point)
    elif spec.kind=="line":result=_line(spec,bounds,inequalities)
    elif spec.parametric:result=_parametric(spec,bounds,inequalities,quality)
    elif spec.kind=="plane":result=_plane(spec,bounds,inequalities,quality)
    elif spec.kind=="curve":result=_intersection_curve(spec,bounds,inequalities,quality)
    elif spec.kind in ("surface","solid","implicit","quadric","cylinder","revolution"):
        special=None
        if (spec.kind=="surface" and len(spec.equations)==1 and
                spec.metadata.get("quadric_type")=="圆锥面"):
            special=_capped_span_cone_surface(spec,bounds,inequalities,quality)
        if special is None:
            special=_stable_translated_implicit(spec,bounds,inequalities,quality)
        result=special if special is not None else _implicit(spec,bounds,inequalities,quality)
    else:raise GeometryError(f"不支持的几何对象类型：{spec.kind}")
    if spec.metadata.get("directed_normal"):
        axis,sign=spec.metadata["directed_normal"]
        direction=(1 if sign=="+" else -1)
        column="xyz".index(axis)
        if not result.surfaces:
            raise GeometryError("没有可定向的曲面。")
        for surface in result.surfaces:
            triangles=surface.vertices[surface.faces]
            normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            lengths=np.linalg.norm(normals,axis=1)
            component=direction*normals[:,column]
            if np.any(~np.isfinite(lengths)) or np.any(lengths<=0) or np.any(abs(component)<=1e-12*lengths):
                raise GeometryError("网格法向没有可可靠判定的指定分量。")
            if np.all(component<0):
                surface.faces=surface.faces[:,[0,2,1]]
            elif np.any(component<0):
                raise GeometryError("网格法向不一致，不能确认要求的曲面定向。")
    if radial:=spec.metadata.get("radial_normal"):
        if not result.surfaces:
            raise GeometryError("没有可定向的椭球曲面。")
        center=np.array(radial["center"],dtype=float)
        for surface in result.surfaces:
            tri=surface.vertices[surface.faces]
            normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            length=np.linalg.norm(normals,axis=1)
            vectors=tri.mean(axis=1)-center
            dot=radial["sign"]*np.einsum("ij,ij->i",normals,vectors)
            if np.any(~np.isfinite(dot)) or np.any(length<=0) or np.any(np.abs(dot)<=1e-12*length*np.linalg.norm(vectors,axis=1)):
                raise GeometryError("网格法向没有可可靠判定的内外侧。")
            if np.all(dot<0):
                surface.faces=surface.faces[:,[0,2,1]]
            elif np.any(dot<0):
                raise GeometryError("网格法向不一致，不能确认内外侧。")
    spec_warnings=spec.warnings
    if result.statistics.get("verified_spiral_tail_cutoff") is not None:
        spec_warnings=[w for w in spec_warnings if not w.startswith("参数区间含开端点")]
    result.warnings=list(dict.fromkeys(spec_warnings+result.warnings))
    if result.points is None:result.points=np.empty((0,3),dtype=float)
    all_points=[mesh.vertices[np.unique(mesh.faces)] for mesh in result.surfaces]+[line.points for line in result.lines]
    if len(result.points):all_points.append(result.points)
    if not all_points:raise GeometryError("没有生成可见几何对象。")
    used=np.vstack(all_points)
    if not np.isfinite(used).all():raise GeometryError("生成结果包含无效坐标。")
    result.statistics.update({"quality":quality,"surface_count":len(result.surfaces),"triangle_count":sum(len(m.faces) for m in result.surfaces),
                              "line_count":len(result.lines),"bounds":tuple(float(v) for pair in zip(used.min(axis=0),used.max(axis=0)) for v in pair),
                              "display_bounds":tuple(float(v) for v in bounds),"artificial_caps":False})
    return result
