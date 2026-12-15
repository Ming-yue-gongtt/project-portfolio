"""Boundary-conforming meshes for certified round spheres clipped by a cone."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from .spec import GeometryError, GeometryResult, SurfaceMesh


def _polar_angle(expr, x, y, z):
    root_terms = []
    for term in sp.Add.make_args(expr):
        coefficient, root = term.as_independent(x, y, z, as_Add=False)
        if root.is_Pow and root.exp == sp.S.Half and coefficient.is_positive is True:
            root_terms.append((term, coefficient, root.base))
    if len(root_terms) != 1:
        return None
    term, weight, base = root_terms[0]
    along = sp.simplify((term-expr)/z)
    if (along.is_positive is not True or along.free_symbols):
        return None
    radial = base.coeff(x, 2)
    vertical = base.coeff(z, 2)
    if not (radial.is_positive is True and vertical.is_nonnegative is True):
        return None
    if sp.expand(base-radial*(x*x+y*y)-vertical*z*z) != 0:
        return None
    ratio=sp.simplify(((along/weight)**2-vertical)/radial)
    if ratio.is_positive is not True:
        return None
    phi=math.atan(math.sqrt(float(ratio)))
    return phi if 1e-7 < phi < math.pi/2-1e-7 else None


def _azimuth(planes):
    if not planes:
        return 0., 2*math.pi, None, None
    turn=math.tau
    normals=np.asarray([(a,b) for _,a,b in planes],dtype=float)
    if not np.isfinite(normals).all():
        return None
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    events=sorted((math.atan2(b,a)+end*math.pi/2)%turn
                  for a,b in normals for end in (-1,1))
    cuts=[events[0]]
    for value in events[1:]:
        if value-cuts[-1]>1e-11:
            cuts.append(value)
    if turn+cuts[0]-cuts[-1]<=1e-11:
        cuts.pop()
    angles=np.asarray(cuts+[cuts[0]+turn])
    mids=(angles[:-1]+angles[1:])/2
    directions=np.asarray([np.cos(mids),np.sin(mids)])
    good=np.max(normals@directions,axis=0)<-1e-11
    # An intersection of origin planes has at most one nonempty angular arc.
    starts=np.flatnonzero(good & ~np.roll(good,1))
    if len(starts)!=1:
        return None
    start=int(starts[0]); end=start
    while good[end%len(good)]:
        end+=1
    a=cuts[start]; b=cuts[end%len(cuts)]+(end//len(cuts))*turn
    if b-a<1e-7 or b-a>math.pi+1e-10:
        return None
    active=[]
    for value in (a,b):
        distance=np.abs(normals@[math.cos(value),math.sin(value)])
        offset=int(np.argmin(distance))
        if distance[offset]>1e-10:
            return None
        active.append(planes[offset][0])
    if active[0]==active[1]:
        # A single halfspace legitimately gives both meridians; keep one face label.
        pass
    return a,b,*active


def polar_solid(bounds, inequalities, quality):
    from .geometry_engine import _XYZ, _PALETTE, _clip_labeled_box, _mesh_edges, _scales, _eval_points

    x,y,z=_XYZ
    sphere=None
    exprs=[sp.expand(e) for e,_ in inequalities]
    xy=x*x+y*y
    for index,expr in enumerate(exprs):
        weight=expr.coeff(x,2)
        if weight.is_positive is not True or weight.free_symbols:
            continue
        rest=sp.expand(expr-weight*(xy+z*z))
        offset=sp.simplify(-rest.coeff(z)/weight)
        squared=sp.simplify(-rest.subs(z,0)/weight)
        if (rest.free_symbols-{z} or sp.expand(rest+weight*(offset*z+squared))!=0
                or offset.is_nonnegative is not True or squared.is_nonnegative is not True
                or (offset==0 and squared==0)):
            continue
        if sphere is not None:
            return None
        sphere=(index,offset,squared)
    if sphere is None:
        return None
    sphere_id,offset,squared=sphere
    cone=None
    planes=[]
    for index,expr in enumerate(exprs):
        if index==sphere_id:
            continue
        phi=_polar_angle(expr,x,y,z)
        if phi is not None:
            if cone is not None:
                return None
            cone=(index,phi)
            continue
        a,b=expr.coeff(x),expr.coeff(y)
        if not (a.free_symbols or b.free_symbols) and expr==a*x+b*y and (a!=0 or b!=0):
            planes.append((index,float(a),float(b)))
            continue
        # Both possible extra guards are consequences of the cone or sphere.
        z_weight=expr.coeff(z)
        if z_weight.is_negative is True and not z_weight.free_symbols and expr==z_weight*z:
            continue
        radial_weight=expr.coeff(x,2)
        if (offset==0 and radial_weight.is_positive is True and not radial_weight.free_symbols
                and sp.expand(expr-radial_weight*(xy-squared))==0):
            continue
        return None
    if cone is None:
        return None
    arc=_azimuth(planes)
    if arc is None:
        return None
    cone_id,phi=cone
    start,end,first_plane,last_plane=arc
    cyclic=first_plane is None
    offset,squared=float(offset),float(squared)
    axial=(offset+math.sqrt(offset*offset+4*squared))*.5
    if not (1e-12<axial<=1e12):
        return None
    ntheta=max(16,int(math.ceil(quality*(end-start)*2/math.pi)))
    nphi=max(8,quality)
    th=np.linspace(start,end,ntheta if cyclic else ntheta+1,endpoint=not cyclic)
    pol=np.linspace(phi/nphi,phi,nphi)[:,None]
    k=offset*np.cos(pol)
    r=(k+np.sqrt(k*k+4*squared))*.5
    xy_radius=r*np.sin(pol)
    rings=np.stack((xy_radius*np.cos(th),xy_radius*np.sin(th),
                    np.broadcast_to(r*np.cos(pol),(nphi,len(th)))),axis=-1)
    vertices=np.vstack(([0.,0.,axial],rings.reshape(-1,3),[0.,0.,0.]))
    apex=len(vertices)-1
    g=np.arange(1,apex,dtype=np.int64).reshape(nphi,len(th))
    nxt=np.roll(g,-1,axis=1) if cyclic else g[:,1:]
    cur=g if cyclic else g[:,:-1]
    sphere_faces=np.concatenate((
        np.stack((np.zeros(ntheta,dtype=np.int64),cur[0],nxt[0]),axis=1),
        np.stack((cur[:-1].ravel(),cur[1:].ravel(),nxt[1:].ravel()),axis=1),
        np.stack((cur[:-1].ravel(),nxt[1:].ravel(),nxt[:-1].ravel()),axis=1)))
    surfaces=[(sphere_id,sphere_faces),
              (cone_id,np.stack((np.full(ntheta,apex),nxt[-1],cur[-1]),axis=1))]
    if not cyclic:
        for i,meridian,label in ((0,g[:,0],first_plane),(1,g[:,-1],last_plane)):
            chain=np.r_[0,meridian]
            faces=np.stack((np.full(nphi,apex),chain[:-1],chain[1:]),axis=1)
            surfaces.append((label,faces if i else faces[:,[0,2,1]]))
    faces=np.concatenate([f for _,f in surfaces])
    labels=np.concatenate([np.full(len(f),label,dtype=np.int64) for label,f in surfaces])
    expected_bound=(-axial,axial,-axial,axial,0.,axial)
    scales=_scales(exprs,np.asarray(expected_bound))
    worst=max(float(np.max(_eval_points(e,vertices)/scale)) for e,scale in zip(exprs,scales))
    if not np.isfinite(worst) or worst>1e-8:
        return None
    clipped=bool(np.any(vertices<bounds[::2]) or np.any(vertices>bounds[1::2]))
    if clipped:
        vertices,faces,labels=_clip_labeled_box(vertices,faces,labels,bounds)
        if not len(faces):
            raise GeometryError("\u5b9e\u4f53\u7684\u771f\u5b9e\u8fb9\u754c\u5728\u5f53\u524d\u663e\u793a\u8303\u56f4\u5185\u4e0d\u53ef\u89c1\u3002")
    meshes=[SurfaceMesh(vertices,faces[labels==i],label=label,color=_PALETTE[i%len(_PALETTE)])
            for i,(_,label) in enumerate(inequalities) if np.any(labels==i)]
    warnings=["\u7403\u9762\u3001\u9525\u9762\u4e0e\u65b9\u4f4d\u89d2\u622a\u9762\u5171\u4eab\u4ea4\u7ebf\uff0c\u66f2\u9762\u4e09\u89d2\u7247\u4e3a\u6570\u503c\u8fd1\u4f3c\u3002"]
    if clipped:warnings.append("\u5bf9\u8c61\u88ab\u663e\u793a\u8303\u56f4\u88c1\u526a\uff1b\u88c1\u526a\u5904\u6ca1\u6709\u6dfb\u52a0\u5b9e\u4f53\u7aef\u76d6\u3002")
    return GeometryResult(surfaces=meshes,lines=_mesh_edges(vertices,faces,labels),warnings=warnings,
                          statistics={"method":"analytic_sphere_cone_boundaries","clipped":clipped})


def spherical_sector_solid(bounds, inequalities, quality):
    """Recover exact constant radial/polar limits and mesh their shared rims."""
    from .geometry_engine import _XYZ, _PALETTE, _clip_labeled_box, _mesh_edges, _scales, _eval_points

    x,y,z=_XYZ
    radius2=x*x+y*y+z*z
    root=sp.sqrt(radius2)
    low_r=(sp.S.Zero,None);high_r=None
    low_phi=(sp.S.Zero,None);high_phi=(sp.pi,None)
    planes=[];reflex=None
    expressions=[sp.expand(e) for e,_ in inequalities]
    def plane(expr):
        a,b=expr.coeff(x),expr.coeff(y)
        if not (a.free_symbols or b.free_symbols) and (a!=0 or b!=0) and sp.expand(expr-a*x-b*y)==0:
            return float(a),float(b)
        return None
    for i,e in enumerate(expressions):
        q=e.coeff(x,2)
        if q.is_zero is False and not q.free_symbols:
            remaining=sp.expand(e-q*radius2)
            if not remaining.free_symbols:
                r2=sp.cancel(-remaining/q)
                if r2.is_nonnegative is not True:return None
                r=sp.sqrt(r2)
                if q.is_positive is True:
                    if high_r is None or (high_r[0]-r).is_positive is True:high_r=(r,i)
                elif q.is_negative is True:
                    if (r-low_r[0]).is_positive is True:low_r=(r,i)
                else:return None
                continue
        linear=plane(e)
        if linear is not None:
            planes.append((i,*linear));continue
        if e.func==sp.Min and len(e.args)==2:
            neg=[plane(-arg) for arg in e.args]
            if reflex is not None or not all(neg):
                return None
            reflex=_azimuth([(i,*v) for v in neg])
            if reflex is None:return None
            continue
        w=e.coeff(z)
        c=e.coeff(root)
        if not w.free_symbols and w.is_zero is False and sp.expand(e-w*z-c*root)==0 and not c.free_symbols:
            cosine=sp.cancel(-c/w)
            if (1-cosine).is_nonnegative is not True or (1+cosine).is_nonnegative is not True:
                return None
            phi=sp.acos(cosine)
            if w.is_positive is True:
                if (phi-low_phi[0]).is_positive is True:low_phi=(phi,i)
            elif w.is_negative is True:
                if (high_phi[0]-phi).is_positive is True:high_phi=(phi,i)
            else:return None
            continue
        return None
    if high_r is None or (high_r[0]-low_r[0]).is_positive is not True:
        return None
    if reflex is not None and planes:return None
    if reflex is None:
        az=_azimuth(planes)
    else:
        a,b,id0,id1=reflex
        az=(b,a+math.tau,id1,id0)
    if az is None:return None
    az0,az1,az_start,az_end=az
    r0,r1=float(low_r[0]),float(high_r[0])
    p0,p1=float(low_phi[0]),float(high_phi[0])
    if not (0<=r0<r1<=1e12 and 0<=p0<p1<=math.pi and p1-p0>1e-8):
        return None
    if (r1-r0)/r1 < 32*np.finfo(float).eps:
        return None
    cyclic=az_start is None
    radii=np.linspace(r0,r1,19)
    phis=np.linspace(p0,p1,max(8,quality)+1)
    angles=np.linspace(az0,az1,max(16,int(math.ceil(quality*(az1-az0)*2/math.pi)))+1)
    sin_phi=np.sin(phis);cos_phi=np.cos(phis)
    if p0==0:sin_phi[0]=0;cos_phi[0]=1
    if p1==math.pi:sin_phi[-1]=0;cos_phi[-1]=-1
    cos_az,sin_az=np.cos(angles),np.sin(angles)
    if cyclic:cos_az[-1]=cos_az[0];sin_az[-1]=sin_az[0]
    counts=(len(radii),len(phis),len(angles))
    labels_of_bounds=((low_r[1],high_r[1]),(low_phi[1],high_phi[1]),(az_start,az_end))
    vertices=[];faces=[];labels=[];offset=0
    for fixed in range(3):
        u,v=(fixed+1)%3,(fixed+2)%3
        grid_u,grid_v=np.meshgrid(np.arange(counts[u]),np.arange(counts[v]),indexing="ij")
        for side,label in enumerate(labels_of_bounds[fixed]):
            if label is None:continue
            index=[None,None,None]
            index[u],index[v]=grid_u.ravel(),grid_v.ravel()
            index[fixed]=np.full(grid_u.size,0 if side==0 else counts[fixed]-1)
            rr,pp,tt=index
            radial=radii[rr]*sin_phi[pp]
            vertices.append(np.column_stack((radial*cos_az[tt],radial*sin_az[tt],radii[rr]*cos_phi[pp])))
            m=np.arange(offset,offset+grid_u.size,dtype=np.int64).reshape(grid_u.shape)
            a,b,c,d=m[:-1,:-1].ravel(),m[1:,:-1].ravel(),m[1:,1:].ravel(),m[:-1,1:].ravel()
            triangles=np.concatenate((np.stack((a,b,c),axis=1),np.stack((a,c,d),axis=1)))
            if not side:triangles=triangles[:,[0,2,1]]
            faces.append(triangles)
            labels.append(np.full(len(triangles),label,dtype=np.int64))
            offset+=grid_u.size
    if not faces:return None
    points,remap=np.unique(np.concatenate(vertices),axis=0,return_inverse=True)
    sides=remap[np.concatenate(faces)];ownership=np.concatenate(labels)
    area_points=points[sides]
    area2=np.linalg.norm(np.cross(area_points[:,1]-area_points[:,0],area_points[:,2]-area_points[:,0]),axis=1)
    valid=(area2>0)
    sides=sides[valid];ownership=ownership[valid]
    if len(sides)==0:return None
    scales=_scales(expressions,np.array((-r1,r1)*3))
    residual=max(float(np.max(_eval_points(expr,points)/scale)) for expr,scale in zip(expressions,scales))
    if not np.isfinite(residual) or residual>1e-8:return None
    clipped=bool(np.any(points<bounds[::2]) or np.any(points>bounds[1::2]))
    if clipped:
        points,sides,ownership=_clip_labeled_box(points,sides,ownership,bounds)
        if not len(sides):
            raise GeometryError("\u5b9e\u4f53\u7684\u771f\u5b9e\u8fb9\u754c\u5728\u5f53\u524d\u663e\u793a\u8303\u56f4\u5185\u4e0d\u53ef\u89c1\u3002")
    meshes=[SurfaceMesh(points,sides[ownership==i],label=label,color=_PALETTE[i % len(_PALETTE)])
            for i,(_,label) in enumerate(inequalities) if np.any(ownership==i)]
    warnings=["\u7403\u5750\u6807\u5b9a\u503c\u8303\u56f4\u6309\u771f\u5b9e\u8fb9\u754c\u7ec4\u6210\u5171\u8fb9\u7f51\u683c\uff1b\u66f2\u9762\u4e3a\u6570\u503c\u8fd1\u4f3c\u3002"]
    if clipped:warnings.append("\u5bf9\u8c61\u88ab\u663e\u793a\u8303\u56f4\u88c1\u526a\uff1b\u88c1\u526a\u5904\u6ca1\u6709\u6dfb\u52a0\u5b9e\u4f53\u7aef\u76d6\u3002")
    return GeometryResult(surfaces=meshes,lines=_mesh_edges(points,sides,ownership),warnings=warnings,
                          statistics={"method":"analytic_spherical_sector","clipped":clipped,
                                      "max_boundary_residual":residual})
