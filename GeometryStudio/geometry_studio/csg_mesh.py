"""Conforming boundaries of independently clipped implicit inequalities.

Each scalar field clips a volume whose other fields remain available. This
keeps a narrow intersection even when no original grid vertex is inside every
constraint. Boundary labels come from the clipped fields, rather than choosing
a label after a maximum-field contour has rounded a mathematical crease.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from .spec import GeometryError, GeometryResult, SurfaceMesh


class _MeshResolutionError(GeometryError):
    """A bounded refinement may repair a sampling topology ambiguity."""


def _weld(points, faces, labels, bounds):
    # Merge interpolation roundoff in shared clipping seams. Normalize each
    # axis separately: a thin coordinate extent must retain its full precision.
    span = bounds[1::2]-bounds[::2]
    normalized = (points-bounds[::2])/span
    _, first, reverse = np.unique(np.round(normalized, 13), axis=0,
                                  return_index=True, return_inverse=True)
    points = points[first]
    faces = reverse[faces]
    p = ((points-bounds[::2])/span)[faces]
    good = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1) > 1e-26
    faces, labels = faces[good], labels[good]
    if len(faces):
        _, first = np.unique(np.column_stack((np.sort(faces, axis=1), labels)), axis=0, return_index=True)
        faces, labels = faces[first], labels[first]
    return points, faces, labels


def _repair_feasibility(points, functions, gradients, scales, spacing, fixed):
    """Move vertices that ended outside a constraint back onto its level set.

    Seam vertices are projected with the constraints of their incident faces.
    Near a tangency or a three-surface corner that set can omit a neighbouring
    wall, leaving the vertex a fraction of a cell outside it.  The boundary of
    the solid must satisfy every constraint, so those vertices get an extra
    Newton pass using exactly the violated fields.  A display cut is never
    moved off the box.
    """
    for _ in range(32):
        values = np.stack([f(*points.T)/s for f, s in zip(functions, scales)], axis=1)
        if not np.isfinite(values).all():
            raise GeometryError('实体边界附近存在无法可靠处理的奇异点。')
        outside = values > spacing*1e-12
        rows = np.flatnonzero(outside.any(axis=1) & ~fixed.any(axis=1))
        if not len(rows):
            return
        p = points[rows]
        value = np.where(outside[rows], values[rows], 0.0)
        jacobian = np.stack([np.stack([g(*p.T)/scales[i] for g in gradients[i]], axis=1)
                             for i in range(len(scales))], axis=1)
        jacobian *= ~fixed[rows][:, None, :]
        jacobian[~np.isfinite(jacobian)] = 0.0
        try:
            delta = np.einsum('nji,njk,nk->ni', jacobian,
                              np.linalg.pinv(jacobian@jacobian.transpose(0, 2, 1)), value)
        except np.linalg.LinAlgError as exc:
            raise GeometryError('实体边界投影矩阵无法求解，当前精度不能可靠生成。') from exc
        if not np.isfinite(delta).all():
            raise GeometryError('实体边界附近存在无法可靠处理的奇异点。')
        length = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1., spacing/np.maximum(length, 1e-30))[:, None]
        points[rows] = p-delta
        if np.max(values) <= spacing*1e-9:
            return


def _project_shared(points, faces, labels, expressions, scales, bounds, spacing):
    from .geometry_engine import _XYZ, _function
    # Incident boundary pieces define the simultaneous equations at a seam.
    # Box planes are held fixed, so projection never moves a display cut.
    active = np.zeros((len(points), len(expressions)), dtype=bool)
    for i in np.unique(labels):
        active[np.unique(faces[labels == i]), i] = True
    fixed = (np.isclose(points, bounds[::2], rtol=0, atol=spacing*1e-9) |
             np.isclose(points, bounds[1::2], rtol=0, atol=spacing*1e-9))
    patterns, inverse = np.unique(np.column_stack((active, fixed)), axis=0, return_inverse=True)
    functions = [_function(e, _XYZ) for e in expressions]
    gradients = [[_function(sp.diff(e, s), _XYZ) for s in _XYZ] for e in expressions]
    projected = points.copy()
    for group, pattern in enumerate(patterns):
        indices = np.flatnonzero(inverse == group)
        chosen = np.flatnonzero(pattern[:len(expressions)])
        if not len(chosen):
            continue
        p = projected[indices].copy()
        mask = pattern[len(expressions):]
        for _ in range(10):
            value = np.stack([functions[i](*p.T)/scales[i] for i in chosen], axis=1)
            jacobian = np.stack([np.stack([f(*p.T)/scales[i] for f in gradients[i]], axis=1)
                                 for i in chosen], axis=1)
            jacobian[:, :, mask] = 0
            # A curved field can have no finite gradient at an isolated axis
            # singularity (the tip of a cone, a sqrt branch point). Such a
            # coordinate already sits on that field's zero level, so it keeps
            # its sampled position instead of failing the whole boundary.
            singular = ~np.isfinite(jacobian).all(axis=(1, 2))
            if np.any(singular):
                if not np.isfinite(value[singular]).all():
                    raise GeometryError('实体边界附近存在无法可靠处理的奇异点。')
                jacobian[singular] = 0.0
            if not np.isfinite(value).all():
                raise GeometryError('实体边界附近存在无法可靠处理的奇异点。')
            try:
                delta = np.einsum('nji,njk,nk->ni', jacobian,
                                  np.linalg.pinv(jacobian@jacobian.transpose(0, 2, 1)), value)
            except np.linalg.LinAlgError as exc:
                raise GeometryError('实体边界投影矩阵无法求解，当前精度不能可靠生成。') from exc
            # J^T (J J^T)^+ f has result axes (point, coordinate).
            if not np.isfinite(delta).all():
                raise GeometryError('实体边界附近存在无法可靠处理的奇异点。')
            length = np.linalg.norm(delta, axis=1)
            delta *= np.minimum(1., spacing/np.maximum(length, 1e-30))[:, None]
            p -= delta
            if np.max(np.abs(value)) < spacing*1e-11:
                break
        projected[indices] = p
    _repair_feasibility(projected, functions, gradients, scales, spacing, fixed)
    return projected


def _check_topology(points, faces, labels, display_bounds, spacing):
    # Every genuine internal seam must have exactly two oppositely directed
    # incident triangles. Open edges are permitted only at a display cut.
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(directed, axis=1)
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise _MeshResolutionError('实体边界发生非流形连接，当前精度不能可靠生成；请调整范围或提高精度。')
    sign = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    orientation = np.bincount(inverse, weights=sign)
    if np.any(orientation[counts == 2] != 0):
        raise _MeshResolutionError('实体边界出现折叠或方向冲突，当前精度不能可靠生成。')
    open_edges = unique[counts == 1]
    if len(open_edges):
        p = points[open_edges]
        on_cut = np.zeros(len(p), dtype=bool)
        for axis in range(3):
            for value in display_bounds[2*axis:2*axis+2]:
                on_cut |= np.all(np.abs(p[:, :, axis]-value) <= spacing*1e-8, axis=1)
        if not np.all(on_cut):
            raise _MeshResolutionError('实体真实边界没有闭合，当前精度不能可靠生成；请提高精度或调整公式。')
    return len(open_edges)


def _orient_faces(points, faces, labels, expressions):
    """Repair winding so every shared edge is traversed in opposite ways.

    Projection can leave a numerically collapsed sliver at a crease whose
    winding is arbitrary; flipping every face independently by its own
    gradient then leaves two neighbours disagreeing.  Propagating one parity
    per connected piece is the consistent repair, and each piece keeps the
    sign that the area-weighted gradient majority gives, so the outward side
    is preserved.  Returns None when no consistent orientation exists (a
    non-orientable or duplicated patch), leaving that case to the checker.
    """
    from .geometry_engine import _XYZ, _eval_points
    count = len(faces)
    if count == 0:
        return faces
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    owner = np.tile(np.arange(count), 3)
    edges = np.sort(directed, axis=1)
    direction = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    key = edges[:, 0].astype(np.int64)*(int(points.shape[0])+1)+edges[:, 1]
    order = np.argsort(key, kind='stable')
    key = key[order]
    boundaries = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[boundaries[1:], len(order)]
    first, second, parity = [], [], []
    for start, stop in zip(boundaries, ends):
        if stop-start != 2:
            continue  # display cut or non-manifold seam: the checker owns it
        a, b = order[start], order[start+1]
        first.append(owner[a]); second.append(owner[b])
        parity.append(0 if direction[a] != direction[b] else 1)
    if not first:
        return faces
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    parity = np.asarray(parity, dtype=np.int8)
    source = np.concatenate((first, second))
    target = np.concatenate((second, first))
    relation = np.concatenate((parity, parity))
    order = np.argsort(source, kind='stable')
    source, target, relation = source[order], target[order], relation[order]
    starts = np.searchsorted(source, np.arange(count))
    stops = np.r_[starts[1:], len(source)]
    flip = np.full(count, -1, dtype=np.int8)
    component = np.full(count, -1, dtype=np.int64)
    components = 0
    for root in range(count):
        if flip[root] >= 0:
            continue
        flip[root] = 0
        component[root] = components
        stack = [root]
        while stack:
            face = stack.pop()
            for slot in range(starts[face], stops[face]):
                other = int(target[slot])
                wanted = flip[face] ^ int(relation[slot])
                if flip[other] < 0:
                    flip[other] = wanted
                    component[other] = components
                    stack.append(other)
                elif flip[other] != wanted:
                    return None
        components += 1
    # The winding repair must not decide which side is outside: keep the sign
    # of the current (gradient-derived) orientation per connected piece.
    p = points[faces]
    normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    centres = p.mean(axis=1)
    gradient = np.zeros((count, 3))
    for i in np.unique(labels):
        selected = labels == i
        gradient[selected] = np.stack(
            [_eval_points(sp.diff(expressions[i], s), centres[selected]) for s in _XYZ], axis=1)
    effective = np.einsum('ij,ij->i', normals, gradient)
    effective *= np.where(flip == 1, -1.0, 1.0)
    weight = 0.5*np.linalg.norm(normals, axis=1)
    vote = np.bincount(component, weights=np.sign(effective)*weight, minlength=components)
    if np.any(vote == 0):
        return None
    flip = np.where(vote[component] < 0, 1-flip, flip).astype(np.int8)
    repaired = faces.copy()
    repaired[flip == 1] = repaired[flip == 1][:, [0, 2, 1]]
    return repaired


def build_csg_solid(spec, bounds, inequalities, quality):
    try:
        return _build_csg_solid(spec, bounds, inequalities, quality)
    except _MeshResolutionError:
        refined = min(96, max(64, quality+16))
        if refined == quality:
            raise
        result = _build_csg_solid(spec, bounds, inequalities, refined)
        result.warnings.append('为保持边界连接正确，本次在所选精度基础上细化了采样。')
        return result


def _build_csg_solid(spec, bounds, inequalities, quality):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from .geometry_engine import (_XYZ, _PALETTE, _arrays, _continuous, _ellipsoid_domain,
                                  _eval_points, _function, _mesh_edges, _periodic_resolution, _scales)
    from .view_bounds import fit_geometry_bounds

    expressions = [e for e, _ in inequalities]
    if len(expressions) > 24:
        raise GeometryError('同时裁剪的实体边界过多，请减少重复约束或拆分几何对象。')
    sampling_bounds = bounds.copy()
    fitted = fit_geometry_bounds(spec)
    if fitted is not None:
        fitted = np.asarray(fitted, dtype=float)
        span = fitted[1::2]-fitted[::2]
        padding = np.maximum(span*.04, np.max(span)*1e-10)
        sampling_bounds[::2] = np.maximum(sampling_bounds[::2], fitted[::2]-padding)
        sampling_bounds[1::2] = np.minimum(sampling_bounds[1::2], fitted[1::2]+padding)
    for expression in expressions:
        domain = _ellipsoid_domain(expression)
        if domain is not None:
            sampling_bounds[::2] = np.maximum(sampling_bounds[::2], domain[::2])
            sampling_bounds[1::2] = np.minimum(sampling_bounds[1::2], domain[1::2])
    if np.any(sampling_bounds[1::2] <= sampling_bounds[::2]):
        raise GeometryError('实体与当前显示范围没有交集。')
    ranges = {s: (sampling_bounds[2*i], sampling_bounds[2*i+1]) for i, s in enumerate(_XYZ)}
    if not _continuous(expressions, ranges):
        raise GeometryError('实体公式在采样范围内可能存在断点、极点或无定义值，请缩小范围或改写公式。')
    _periodic_resolution(expressions, _XYZ, ranges, quality)
    n = quality+1
    spacing = (sampling_bounds[1::2]-sampling_bounds[::2])/quality
    step = float(np.max(spacing))
    scales = _scales(expressions, sampling_bounds)
    coordinates = np.meshgrid(*(np.linspace(sampling_bounds[2*i], sampling_bounds[2*i+1], n)
                                for i in range(3)), indexing='ij', sparse=True)
    image = vtk.vtkImageData()
    image.SetDimensions(n, n, n)
    image.SetOrigin(*sampling_bounds[::2])
    image.SetSpacing(*spacing)
    for i, (expression, scale) in enumerate(zip(expressions, scales)):
        values = _function(expression, _XYZ)(*coordinates)/scale
        if not np.isfinite(values).all():
            raise GeometryError('实体公式在采样范围内含无定义值，不能可靠裁剪。')
        array = numpy_to_vtk(np.ascontiguousarray(values.ravel(order='F')), deep=True)
        array.SetName(f'geometry_constraint_{i}')
        image.GetPointData().AddArray(array)
    data = image
    for i in range(len(expressions)):
        data.GetPointData().SetActiveScalars(f'geometry_constraint_{i}')
        clip = vtk.vtkTableBasedClipDataSet()
        clip.SetInputData(data)
        clip.SetValue(0)
        clip.InsideOutOn()
        clip.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        clip.Update()
        data = clip.GetOutput()
        if not data.GetNumberOfCells():
            raise GeometryError('采样范围内未留下可解析的实体；区域可能为空或细节小于当前精度。')
        if data.GetNumberOfCells() > 8_000_000:
            raise GeometryError('实体裁剪网格过于复杂，请减少边界数量或降低精度。')
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(data)
    surface.Update()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(surface.GetOutputPort())
    triangles.Update()
    polydata = triangles.GetOutput()
    points, faces = _arrays(polydata)
    if not len(faces):
        raise GeometryError('当前精度没有生成可见实体边界。')
    fields = np.stack([vtk_to_numpy(polydata.GetPointData().GetArray(f'geometry_constraint_{i}'))
                       for i in range(len(expressions))])
    support = np.max(np.abs(fields[:, faces]), axis=2)
    labels = np.argmin(support, axis=0)
    residual = support[labels, np.arange(len(faces))]
    # Faces inherited solely from the seed box are display/sampling cuts,
    # never physical caps. Keep a face only if a mathematical field owns it.
    owned = residual <= step*1e-8
    faces, labels = faces[owned], labels[owned]
    if not len(faces):
        raise GeometryError('实体的真实边界在当前显示范围内不可见。')
    points, faces, labels = _weld(points, faces, labels, sampling_bounds)
    # Give curved triangles their own interior sample before projection.
    # Shared original edges stay unchanged; the additional point improves
    # the approximation of a thin curved wall without multiplying 3-D cells.
    nonlinear = np.array([any(sp.diff(e, a, b) != 0 for a in _XYZ for b in _XYZ)
                          for e in expressions], dtype=bool)
    curved = nonlinear[labels]
    if np.any(curved):
        selected = faces[curved]
        middle = np.arange(len(points), len(points)+len(selected), dtype=np.int64)
        points = np.concatenate((points, points[selected].mean(axis=1)))
        split = np.concatenate([np.stack((selected[:, i], selected[:, (i+1) % 3], middle), axis=1)
                                for i in range(3)])
        faces = np.concatenate((faces[~curved], split))
        labels = np.concatenate((labels[~curved], np.tile(labels[curved], 3)))
    points = _project_shared(points, faces, labels, expressions, scales, sampling_bounds, step)
    points, faces, labels = _weld(points, faces, labels, sampling_bounds)
    if not len(faces):
        raise GeometryError('约束未形成具有可解析面积的实体边界。')
    p = points[faces]
    centers = p.mean(axis=1)
    normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    for i in np.unique(labels):
        selected = np.flatnonzero(labels == i)
        gradient = np.stack([_eval_points(sp.diff(expressions[i], s), centers[selected])
                             for s in _XYZ], axis=1)
        reverse = selected[np.einsum('ij,ij->i', normals[selected], gradient) < 0]
        faces[reverse] = faces[reverse][:, [0, 2, 1]]
    # Per-face gradient flips cannot settle a collapsed sliver at a crease.
    # Repair the remaining winding inconsistencies as one topological pass.
    repaired = _orient_faces(points, faces, labels, expressions)
    if repaired is not None:
        faces = repaired
    open_edges = _check_topology(points, faces, labels, bounds, step)
    used = np.unique(faces)
    values = np.stack([_eval_points(e, points[used])/scale for e, scale in zip(expressions, scales)])
    if not np.isfinite(values).all() or np.max(values) > step*1e-5:
        raise GeometryError('实体边界投影不能同时满足全部约束，当前精度不能可靠生成。')
    max_support = 0.
    max_interior_error = 0.
    degraded_fraction = 0.
    total_area = 0.5*float(np.linalg.norm(normals, axis=1).sum())
    centers = points[faces].mean(axis=1)
    for i, (expression, scale) in enumerate(zip(expressions, scales)):
        owned = labels == i
        if np.any(owned):
            max_support = max(max_support, float(np.max(np.abs(_eval_points(expression, points[np.unique(faces[owned])]))/scale)))
            max_interior_error = max(max_interior_error, float(np.max(np.abs(_eval_points(expression, centers[owned]))/scale)))
        # A face strictly separated from another constraint at every vertex
        # must not cross it between vertices. This catches unresolved thin
        # layers rather than publishing a mesh that cuts through its other wall.
        # At a tangency the crescent between two walls narrows below one cell:
        # that local part is reported as a numeric approximation, but a real
        # thin layer (many faces, or a crossing of the order of a cell) fails.
        others = labels != i
        if np.any(others):
            vertex_values = _eval_points(expression, points[faces[others]].reshape(-1, 3)).reshape(-1, 3)/scale
            separated = np.max(vertex_values, axis=1) < -step*1e-8
            center_values = _eval_points(expression, centers[others])/scale
            offenders = separated & (center_values > step*1e-8)
            if np.any(offenders):
                crossing = float(np.max(center_values[offenders]))
                selected = faces[others][offenders]
                q = points[selected]
                area = 0.5*np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)
                fraction = float(area.sum())/max(total_area, 1e-30)
                if crossing > step*1e-2 or fraction > 1e-3:
                    raise GeometryError('实体薄层或弯曲细节小于当前网格能可靠表示的尺度，请提高精度或调整单位。')
                degraded_fraction = max(degraded_fraction, fraction)
    # A vertex that the feasibility repair moved also leaves its own field by
    # a fraction of the projection tolerance; the bound stays far tighter than
    # the interior (sagitta) allowance.
    if max_support > step*1e-5 or max_interior_error > step*.5:
        raise GeometryError('实体曲面近似误差过大，当前精度不能可靠生成。')
    meshes = [SurfaceMesh(points, faces[labels == i], label=label, color=_PALETTE[i % len(_PALETTE)])
              for i, (_, label) in enumerate(inequalities) if np.any(labels == i)]
    warnings = ['各数学边界分别裁剪并共享交线；平面保持共面，曲面三角片为有限精度近似。']
    if open_edges:
        warnings.append('对象被显示范围裁剪；裁剪处没有添加实体端盖。')
    if degraded_fraction:
        warnings.append(f'相切或退化接缝处约 {degraded_fraction:.2%} 的边界面积受网格分辨率限制，仅作数值近似。')
    return GeometryResult(surfaces=meshes, lines=_mesh_edges(points, faces, labels), warnings=warnings,
                          statistics={'method': 'conforming_constraint_volume', 'clipped': bool(open_edges),
                                      'effective_sampling_quality': quality,
                                      'sampling_bounds': tuple(float(v) for v in sampling_bounds),
                                      'sampling_spacing': tuple(float(v) for v in spacing),
                                      'max_boundary_residual': max_support,
                                      'max_face_interior_residual': max_interior_error,
                                      'degraded_area_fraction': degraded_fraction,
                                      'open_display_edges': open_edges})







