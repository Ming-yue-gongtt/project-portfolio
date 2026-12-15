"""Internal acceptance checks for frozen dependencies, separate from UI features."""
from pathlib import Path
import tempfile
import time

import numpy as np

from .document_input import read_document
from .math_parser import parse_math
from .geometry_engine import build_geometry
from .problem_parser import parse_problem
from .view_bounds import fit_geometry_bounds
from .spec import GeometryError


def mesh_acceptance_metrics(result):
    """Measure actual triangle output without relying on mesher statistics."""
    vertices=[];faces=[];offset=0
    for surface in result.surfaces:
        vertices.append(np.asarray(surface.vertices,dtype=float))
        faces.append(np.asarray(surface.faces,dtype=np.int64)+offset)
        offset+=len(surface.vertices)
    if not faces:return {'triangles':0,'closed_edges':False}
    vertices=np.concatenate(vertices);faces=np.concatenate(faces)
    used=vertices[np.unique(faces)]
    low=used.min(axis=0);high=used.max(axis=0)
    scale=max(float(np.max(high-low)),np.finfo(float).tiny)
    _,indices=np.unique(np.round((vertices-low)/scale,12),axis=0,return_inverse=True)
    welded=indices[faces]
    directed=np.concatenate([welded[:,[0,1]],welded[:,[1,2]],welded[:,[2,0]]])
    _,reverse,counts=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    orientation=np.bincount(reverse,weights=np.where(directed[:,0]<directed[:,1],1,-1))
    p=vertices[faces]-(low+high)/2
    volume=float(np.einsum('ij,ij->i',p[:,0],np.cross(p[:,1],p[:,2])).sum()/6)
    return {'triangles':int(len(faces)),'closed_edges':bool(np.all(counts==2)),
            'consistently_oriented':bool(np.all(counts==2) and np.all(orientation==0)),
            'open_edges':int(np.count_nonzero(counts==1)),
            'nonmanifold_edges':int(np.count_nonzero(counts>2)),
            'signed_volume':volume,'volume':abs(volume),
            'minimum':low.tolist(),'maximum':high.tolist()}


def native_acceptance_metrics(view):
    """Inspect renderer inputs, independently from the numerical mesh arrays."""
    from vtk.util.numpy_support import vtk_to_numpy
    bounds=[];types=[];depths=[]
    camera=view.renderer.GetActiveCamera()
    direction=np.asarray(camera.GetDirectionOfProjection());position=np.asarray(camera.GetPosition())
    for actor in view.geometry_actors:
        mapper=actor.GetMapper()
        if mapper is None:continue
        mapper.Update();data=mapper.GetInput()
        if data is None or data.GetNumberOfPoints()==0:continue
        types.append(data.GetPoints().GetData().GetDataTypeAsString())
        bounds.append(data.GetBounds())
        depth=(vtk_to_numpy(data.GetPoints().GetData())-position)@direction
        depths.append((float(depth.min()),float(depth.max())))
    if not bounds:return {'points_all_double':False,'point_data_types':types}
    b=np.asarray(bounds)
    near,far=camera.GetClippingRange()
    return {'points_all_double':all(t=='double' for t in types),'point_data_types':types,
            'bounds':np.column_stack((b[:,::2].min(axis=0),b[:,1::2].max(axis=0))).ravel().tolist(),
            'camera_focal_point':list(camera.GetFocalPoint()),'camera_clipping_range':[near,far],
            'object_depth_inside_clipping':all(near<=lo<=hi<=far for lo,hi in depths),
            'style_actor_wide_auto_clipping':bool(view.vtk_widget.GetInteractorStyle().GetAutoAdjustCameraClippingRange())}



def verify_recognition_assets(resource):
    """Check the bundled OCR profile from disk without launching it or using the network."""
    import hashlib
    import json
    import re

    root=Path(resource).resolve()/'assets'/'models'
    compact=root/'geometry_ocr'
    if not compact.exists() and not compact.is_symlink():
        legacy=root/'paddle'/'model.safetensors'
        try: ok=legacy.is_file() and legacy.stat().st_size>0
        except OSError: ok=False
        return {'ok':ok,'profile':'legacy_paddle' if ok else 'missing',
                'hash_verified':False,'checked_files':int(ok)}
    expected={
        'formula':{'encoder_model.onnx','decoder_model.onnx','tokenizer.json','generation_config.json',
                   'preprocessor_config.json','config.json','README.md'},
        'text':{'PP-OCRv6_det_small.onnx','PP-OCRv6_rec_small.onnx','ch_ppocr_mobile_v2.0_cls_mobile.onnx'},
    }
    counts=0
    try:
        if compact.is_symlink() or not compact.is_dir():raise ValueError('紧凑模型路径不是常规目录。')
        mf=compact/'source_manifest.json'
        if mf.is_symlink() or mf.stat().st_size>60000:raise ValueError('紧凑模型清单文件不受支持。')
        meta=json.loads(mf.read_text(encoding='utf-8'))
        for section,wanted in expected.items():
            items=meta[section]['files'];names=[m['file'] for m in items]
            if len(names)!=len(wanted) or set(names)!=wanted:raise ValueError('资源清单不匹配：'+section)
            dst=compact/section
            if not dst.resolve().is_relative_to(compact.resolve()):raise ValueError('资源路径超出紧凑模型目录。')
            for item in items:
                path=dst/item['file'];digest=item['sha256'];size=item['bytes']
                if type(size)!=int or not 0<size<=300000000 or not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):
                    raise ValueError('资源清单的大小或校验值格式错误：'+item['file'])
                if path.is_symlink() or not path.is_file() or path.stat().st_size!=size:
                    raise ValueError('资源缺失或大小不匹配：'+item['file'])
                with path.open('rb') as f: measured=hashlib.file_digest(f,'sha256').hexdigest()
                if measured!=digest:raise ValueError('资源校验不一致：'+item['file'])
                counts+=1
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        return {'ok':False,'profile':'compact_onnx','hash_verified':False,'checked_files':counts,
                'error':exc.args[0] if isinstance(exc,ValueError) and exc.args else '紧凑识图资源清单缺失或无法读取。'}
    return {'ok':True,'profile':'compact_onnx','hash_verified':True,'checked_files':counts}

def run_checks():
    cases=[]
    definitions=[
        ('symmetric_line','(x-1)/2=(y+2)/3=z/4','line'),
        ('parametric_line','x=1+2t;y=3-t;z=4;0<=t<=1','line'),
        ('two_plane_line','x+y+z=1;x-y=0','line'),
        ('point_normal_plane','(x-1,y-2,z-3)·(2,-1,4)=0','plane'),
        ('intercept_plane','x/2+y/3+z/4=1','plane'),
        ('general_plane','x+2y+3z=6','plane'),
        ('sphere','x^2+y^2+z^2=4','surface'),
        ('cross_term_quadric','2x^2+2x*y+2y^2+z^2=1','surface'),
        ('crossing_planes','x*y=0','surface'),
        ('tilted_cylinder','(x-z)^2+y^2=1','surface'),
        ('arbitrary_axis_rotation','绕轴[(1,0,0),(1,1,0)]旋转:r^2=h','surface'),
        ('parametric_surface','x=cos(u)*sin(v);y=sin(u)*sin(v);z=cos(v);0<=u<=2pi;0<=v<=pi','surface'),
        ('closed_cylinder','x^2+y^2<=1;0<=z<=3','solid'),
        ('ellipsoid_cut','x^2/4+y^2+z^2<=1;z>=0','solid'),
        ('linear_halfspaces','0<=x<=1;0<=y<=1;0<=z<=1','solid'),
        ('intersection_curve','x^2+y^2+z^2=4;z=0','curve'),
        ('degenerate_point','x^2+y^2+z^2=0','point'),
    ]
    sphere=None
    for name,formula,expected in definitions:
        spec=parse_math(formula)
        if spec.kind!=expected:raise AssertionError(f'{name}: {spec.kind}, expected {expected}')
        second=parse_math(spec.normalized,parameters=spec.parameters)
        result=build_geometry(second,32)
        if not(len(result.surfaces) or len(result.lines) or len(result.points)):raise AssertionError(f'{name}: empty')
        for surface in result.surfaces:
            if not np.isfinite(surface.vertices).all():raise AssertionError(f'{name}: nonfinite mesh')
        cases.append({'name':name,'ok':True,'kind':spec.kind,'surfaces':len(result.surfaces),'lines':len(result.lines)})
        if name=='sphere':sphere=result
    statement='区域是由曲线 y^2=2z，x=0 绕z轴旋转一周而成的曲面与平面 z=2，z=8 所围成的立体。'
    region=parse_problem(statement)
    fitted=fit_geometry_bounds(region)
    if region.kind!='solid' or fitted is None or fitted[5]<8-1e-8:raise AssertionError('bounded rotation region')
    region.display_bounds=(-4.5,4.5,-4.5,4.5,1.5,8.5)
    closed=build_geometry(region,32)
    if len(closed.surfaces)<3:raise AssertionError('missing physical end caps')
    for zvalue,radius in ((2,2),(8,4)):
        cap=[surface for surface in closed.surfaces
             if np.max(np.abs(np.asarray(surface.vertices)[np.asarray(surface.faces)][:,:,2]-zvalue))<1e-9]
        if not cap:raise AssertionError(f'missing cap z={zvalue}')
        points=np.concatenate([np.asarray(surface.vertices)[np.unique(surface.faces)] for surface in cap])
        if abs(np.linalg.norm(points[:,:2],axis=1).max()-radius)>.02:raise AssertionError('cap radius')
    vertices=[];triangles=[];offset=0
    for surface in closed.surfaces:
        vertices.append(np.asarray(surface.vertices));triangles.append(np.asarray(surface.faces)+offset);offset+=len(surface.vertices)
    vertices=np.concatenate(vertices);triangles=np.concatenate(triangles)
    _,indices=np.unique(np.round(vertices,8),axis=0,return_inverse=True)
    welded=indices[triangles]
    edges=np.sort(np.concatenate([welded[:,[0,1]],welded[:,[1,2]],welded[:,[2,0]]]),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    if not np.all(counts==2):raise AssertionError('rotation region not closed')
    p=vertices[triangles]
    volume=abs(np.einsum('ij,ij->i',p[:,0],np.cross(p[:,1],p[:,2])).sum())/6
    if abs(volume-60*np.pi)>.5:raise AssertionError('rotation region volume')
    cases.append({'name':'rotation_problem_with_top_bottom','ok':True,'surfaces':len(closed.surfaces),
                  'closed_edges':True,'volume':float(volume),'expected_volume':float(60*np.pi)})
    side=parse_problem('x^2+y^2=2*z;2<=z<=8',display_bounds=region.display_bounds)
    if side.kind!='surface':raise AssertionError('equality changed to a solid')
    side_geometry=build_geometry(side,32)
    cases.append({'name':'equality_surface_stays_open','ok':True,'kind':side.kind,'surfaces':len(side_geometry.surfaces)})
    for name,formula,expected_volume in (
        ('closed_saddle_graph','0<=x<=1;0<=y<=1;0<=z<=x*y',.25),
        ('permuted_saddle_graph','0<=y<=1;0<=z<=1;0<=x<=y*z',.25),
    ):
        spec=parse_math(formula)
        fitted=fit_geometry_bounds(spec)
        if fitted is None or not np.allclose(fitted,(0,1,0,1,0,1),atol=1e-10):
            raise AssertionError(name+': mathematical bounds')
        result=build_geometry(spec,32)
        metrics=mesh_acceptance_metrics(result)
        if (len(result.surfaces)!=4 or not metrics['closed_edges']
            or not metrics['consistently_oriented'] or metrics['signed_volume']<=0
            or abs(metrics['volume']-expected_volume)>2e-4):
            raise AssertionError(name+': topology / volume '+repr(metrics))
        cases.append({'name':name,'ok':True,'surfaces':len(result.surfaces),**metrics})
    spec=parse_math('0<=x<=1;0<=y<=1;0<=z<=x*y',display_bounds=(.2,.8,.2,.8,-.1,1.1))
    metrics=mesh_acceptance_metrics(build_geometry(spec,32))
    if metrics['closed_edges'] or metrics['open_edges']<=0:
        raise AssertionError('graph display cropping created artificial caps')
    cases.append({'name':'graph_display_crop_stays_open','ok':True,**metrics})
    for name,formula,expected in (
        ('thin_spherical_shell','0.9801<=x^2+y^2+z^2<=1',4*np.pi/3*(1-.99**3)),
        ('triangular_saddle_base','0<=x<=1;0<=y<=1;x+y<=1;0<=z<=x*y',1/24),
        ('nested_saddle_base','0<=x<=1;0<=y<=x;0<=z<=x*y',1/8),
    ):
        result=build_geometry(parse_math(formula),64 if name=='thin_spherical_shell' else 32)
        metrics=mesh_acceptance_metrics(result)
        if (not metrics['closed_edges'] or not metrics['consistently_oriented']
            or metrics['signed_volume']<=0 or abs(metrics['volume']/expected-1)>.01):
            raise AssertionError(name+': topology / volume '+repr(metrics))
        cases.append({'name':name,'ok':True,'expected_volume':float(expected),**metrics})
    translated=parse_math('(x-10000)^2+(y-20000)^2+(z-30000)^2<=0.0001',
                          display_bounds=(9999.988,10000.012,19999.988,20000.012,29999.988,30000.012))
    metrics=mesh_acceptance_metrics(build_geometry(translated,64))
    expected=4*np.pi/3*1e-6
    if (not metrics['closed_edges'] or not metrics['consistently_oriented']
        or metrics['signed_volume']<=0 or metrics['triangles']<20000
        or abs(metrics['volume']/expected-1)>.005):
        raise AssertionError('translated sphere lost sampling precision: '+repr(metrics))
    cases.append({'name':'translated_sphere_input_pipeline','ok':True,'expected_volume':float(expected),**metrics})
    for formula in ('z=0;x^2+y^2+z^2>=1',
                    'z=1;x^2+y^2>=z^2;0<=z<=2',
                    'y=0;x^2+y^2>=z;0<=z<=2'):
        if fit_geometry_bounds(parse_math(formula)) is not None:
            raise AssertionError('exterior inequality was treated as an interior extent')
    cases.append({'name':'exterior_inequality_extent','ok':True})
    try:parse_math('a=1;a=2;x=a')
    except GeometryError:pass
    else:raise AssertionError('conflicting parameter assignment was overwritten')
    cases.append({'name':'conflicting_parameter_assignments','ok':True})
    if parse_math('x=y;x=z').kind!='line':
        raise AssertionError('independent repeated-coordinate equations lost')
    cases.append({'name':'repeated_coordinate_relations','ok':True})
    if parse_math('x*y=0;x=0').kind!='plane':
        raise AssertionError('redundant algebraic equation changed dimension')
    cases.append({'name':'redundant_algebraic_intersection','ok':True})
    for angle in ('2*pi/3','2*pi+pi','360/2度'):
        try:parse_problem(f'曲线y^2=2z,x=0绕z轴旋转{angle}形成曲面与平面z=2,z=8所围成的立体')
        except GeometryError:pass
        else:raise AssertionError('partial rotation interpreted as a full turn')
    cases.append({'name':'partial_rotation_expression','ok':True})
    if parse_math('x^2+y^2+z^2<=1;2*x^2+2*y^2+2*z^2>=2').kind!='surface':
        raise AssertionError('opposite proportional inequalities must form a surface')
    cases.append({'name':'proportional_opposite_constraints','ok':True})
    result=build_geometry(parse_math('(x^2+y^2+z^2-1)*(x^2+y^2+z^2+1)=0'),32)
    if not result.surfaces:raise AssertionError('invisible factor removed visible sphere')
    used=np.concatenate([s.vertices[np.unique(s.faces)] for s in result.surfaces])
    if np.max(np.abs(np.linalg.norm(used,axis=1)-1))>.01:
        raise AssertionError('reducible surface changed its visible sphere')
    cases.append({'name':'reducible_surface_empty_factor','ok':True,'surfaces':len(result.surfaces)})
    result=build_geometry(parse_math('z=0;x^2+y^2<=1;x^2+y^2>=0.9801'),64)
    area=0.
    for surface in result.surfaces:
        p=surface.vertices[surface.faces]
        area+=float(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1).sum()/2)
    expected=np.pi*(1-.9801)
    if abs(area/expected-1)>.02:raise AssertionError('thin planar annulus lost area')
    cases.append({'name':'thin_planar_annulus','ok':True,'area':area,'expected_area':float(expected)})
    from .app import EXAMPLES, EXAMPLE_GROUPS
    key='函数边界实体 · 根号柱面与斜平面（例4）'
    groups=dict(dict(EXAMPLE_GROUPS)['实体'])
    if key not in [entry for _,entry in groups.get('函数边界实体',())]:
        raise AssertionError('example4 is missing from its function-boundary solid category')
    result=build_geometry(parse_math(EXAMPLES[key]),64)
    metrics=mesh_acceptance_metrics(result)
    a=np.pi/4;c=np.pi/2
    expected=(2*c/3)*(c**1.5-a**1.5)-(2/5)*(c**2.5-a**2.5)
    if (len(result.surfaces)!=5 or not metrics['closed_edges'] or not metrics['consistently_oriented']
        or metrics['signed_volume']<=0 or abs(metrics['volume']/expected-1)>.005):
        raise AssertionError('example4 has incorrect boundaries / volume: '+repr(metrics))
    cases.append({'name':'example4_function_boundary_solid','ok':True,'surfaces':5,
                  'expected_volume':float(expected),**metrics})
    invalid_formulas=(
        ('vector_denominator_domain','(x-1,y,z)*(a/a,0,0)=0',{'a':0}),
        ('canceled_tangent_domain','z=0*tan(x)',{}),
        ('nonreal_fractional_power','z=(-8)^(1/3)',{}),
    )
    for name,formula,parameters in invalid_formulas:
        try:parse_math(formula,parameters=parameters)
        except GeometryError:cases.append({'name':name,'ok':True,'invalid_domain_rejected':True})
        else:raise AssertionError(name+': invalid formula was silently accepted')
    statement='由曲线 y=sqrt(z)^2，x=0 绕z轴旋转一周而成的曲面与平面 z=-2，z=-1 所围成的立体。'
    try:parse_problem(statement)
    except GeometryError:cases.append({'name':'natural_rotation_source_domain','ok':True,'invalid_domain_rejected':True})
    else:raise AssertionError('natural rotation lost the original real domain')
    exact=parse_math('x^2+1.0000000000000000000000000001*y^2+z^2=1')
    if exact.metadata.get('quadric_type')!='椭球面':
        raise AssertionError('decimal literal rounded into a false exact sphere')
    cases.append({'name':'exact_decimal_literal','ok':True,'quadric_type':exact.metadata['quadric_type']})
    parabolic=parse_math('x^2+y+z=0')
    if parabolic.metadata.get('quadric_type')!='抛物柱面' or '柱面' not in parabolic.metadata.get('tags',[]):
        raise AssertionError('combined nullspace translation direction omitted')
    cases.append({'name':'classification_parabolic_cylinder_combined_nullspace','ok':True})
    circular=parse_math('(x-z)^2/2+y^2=1')
    elliptic=parse_math('(x-z)^2+y^2=1')
    if circular.metadata.get('quadric_type')!='圆柱面' or elliptic.metadata.get('quadric_type')!='椭圆柱面':
        raise AssertionError('circular / elliptic tilted cylinder classification')
    cases.append({'name':'classification_circular_vs_elliptic_cylinder','ok':True})
    cone=parse_math('x^2+y^2=z^2;z>=0')
    if cone.title!='圆锥面' or not cone.metadata.get('rotation_symmetry_proven'):
        raise AssertionError('circular cone rotation was not proved')
    cases.append({'name':'classification_cone_rotation_invariant','ok':True})
    near=parse_math('x^2+1.000000000000001*y^2+2*z^2=1')
    if near.title!='椭球面' or near.metadata.get('rotation_symmetry_proven'):
        raise AssertionError('distinct close coefficients incorrectly treated as symmetric')
    cases.append({'name':'classification_close_coefficients_not_rotation','ok':True})
    with tempfile.TemporaryDirectory(prefix='geometry-input-check-') as directory:
        from PIL import Image
        import fitz
        base=Path(directory)
        text=base/'文本.txt';text.write_text('x^2+y^2+z^2=4',encoding='utf-8')
        if read_document(text).text!='x^2+y^2+z^2=4':raise AssertionError('text decoding')
        image=base/'截图.png';Image.new('RGB',(320,160),'white').save(image)
        if read_document(image).image.size!=(320,160):raise AssertionError('image decoding')
        pdf=fitz.open();page=pdf.new_page();page.insert_text((40,80),'z=1')
        page=pdf.new_page();page.insert_image(page.rect,filename=str(image))
        path=base/'文本与扫描.pdf';pdf.save(path);pdf.close()
        first=read_document(path);second=read_document(path,page_index=1)
        if first.page_count!=2 or 'z=1' not in first.text or second.image is None:raise AssertionError('PDF decoding')
        cases.extend({'name':name,'ok':True} for name in ('text_input','image_input','text_and_scanned_pdf'))
    return {'kind':'surface','surface_count':len(sphere.surfaces),
            'triangles':sum(len(s.faces) for s in sphere.surfaces),'cases':cases}


def verify_face_controls(window, capture=None):
    """Exercise actual widgets against the real hollow-region render actors."""
    from unittest.mock import patch
    from PySide6 import QtGui, QtWidgets
    view=window.view
    faces=view.face_appearances
    assert len(faces)>=2 and len(faces)==len(window.face_rows)
    largest=lambda face: max(face.actor.GetBounds()[i+1]-face.actor.GetBounds()[i] for i in (0,2,4))
    indices=sorted(range(len(faces)),key=lambda i:largest(faces[i]))
    inner,outer=indices[0],indices[-1]
    assert largest(faces[outer])>largest(faces[inner])
    came_before=tuple(view.renderer.GetActiveCamera().GetPosition())
    formula_before=window.normalized_edit.toPlainText()
    results_before=mesh_acceptance_metrics(window.last_result)
    assert results_before['closed_edges'] and abs(results_before['volume']/(16*np.pi)-1)<.015
    if not window.face_toggle.isChecked():window.face_toggle.click()
    assert window.face_toggle.isChecked() and not window.face_panel.isHidden()
    outer_check,outer_opacity,outer_color=window.face_rows[outer]
    inner_check,inner_opacity,inner_color=window.face_rows[inner]
    assert outer_check.isChecked() and inner_check.isChecked()
    outer_check.click()
    assert not faces[outer].actor.GetVisibility() and not faces[outer].edge.GetVisibility()
    assert faces[inner].actor.GetVisibility() and faces[inner].edge.GetVisibility()
    assert all(not a.GetVisibility() for a in view.surface_guides)
    assert view.axes_actor.GetVisibility()
    inner_opacity.setValue(28)
    assert abs(faces[inner].actor.GetProperty().GetOpacity()-.28)<1e-9
    assert abs(faces[outer].actor.GetProperty().GetOpacity()-.62)<1e-9
    color_before=faces[outer].actor.GetProperty().GetColor()
    with patch.object(QtWidgets.QColorDialog,'getColor',return_value=QtGui.QColor('#ba287f')):
        inner_color.click()
    assert np.allclose(faces[inner].actor.GetProperty().GetColor(),
                       QtGui.QColor('#ba287f').getRgbF()[:3],atol=1e-6)
    assert color_before==faces[outer].actor.GetProperty().GetColor()
    if capture:
        capture()
    outer_check.click()
    assert faces[outer].actor.GetVisibility()
    outer_opacity.setValue(0)
    assert not faces[outer].actor.GetVisibility() and not faces[outer].edge.GetVisibility()
    assert faces[inner].actor.GetVisibility()
    outer_check.click()
    window.global_opacity.setValue(81)
    assert [x[1].value() for x in window.face_rows]==[81]*len(faces)
    assert not faces[outer].actor.GetVisibility()
    restore=next(button for button in window.face_panel.findChildren(QtWidgets.QPushButton)
                 if button.text()=='\u6062\u590d\u5168\u90e8\u9762')
    restore.click()
    assert all(f.actor.GetVisibility() and f.edge.GetVisibility() for f in faces)
    assert all(np.allclose(f.actor.GetProperty().GetColor(),f.default_color) for f in faces)
    assert all(a.GetVisibility() for a in view.surface_guides)
    assert tuple(view.renderer.GetActiveCamera().GetPosition())==came_before
    assert mesh_acceptance_metrics(window.last_result)==results_before
    assert window.normalized_edit.toPlainText()==formula_before
    return {'ok':True,'faces':[f.label for f in faces],'hidden_outer':outer,'independent_inner':inner,
            'closed_edges':True,'volume':results_before['volume'],'geometry_unchanged':True}


def verify_export_buttons(window, output):
    """Drive both real buttons, with VTK drawing to a hidden test framebuffer."""
    import json,struct
    from unittest.mock import patch
    from PIL import Image, ImageChops
    from PySide6 import QtCore, QtWidgets
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
    from .native_view import render_window_png

    output=Path(output)
    view=window.view
    assert window.export_png_button.isEnabled() and window.export_glb_button.isEnabled()
    initial=mesh_acceptance_metrics(window.last_result)
    assert initial['closed_edges'] and len(view.face_appearances)>=2
    outer=max(range(len(view.face_appearances)),key=lambda i:view.face_appearances[i].actor.GetBounds()[1])
    window.face_rows[outer][0].click()
    shown=[i for i,f in enumerate(view.face_appearances) if f.visible]
    inner=shown[0]
    window.face_rows[inner][1].setValue(28)
    view.set_face_appearance(inner,color=(.77,.21,.52))
    span=max(hi-lo for lo,hi in zip(initial['minimum'],initial['maximum']))
    default_axes=(span*.78,)*3
    assert np.allclose(view.axis_lengths,default_axes)

    from PySide6.QtWidgets import QDialogButtonBox, QDoubleSpinBox, QPushButton
    def axis_dialog(values=None, *, cancel=False, reset=False):
        observed=[]
        def edit():
            dlg=QtWidgets.QApplication.activeModalWidget()
            fields=[dlg.findChild(QDoubleSpinBox,'axisLength'+name) for name in 'XYZ']
            observed.extend(field.value() for field in fields)
            if reset:
                dlg.findChild(QPushButton,'resetAxisLengths').click()
            if values is not None:
                for field, value in zip(fields, values):
                    field.setValue(value)
            box=dlg.findChild(QDialogButtonBox)
            box.button(QDialogButtonBox.StandardButton.Cancel if cancel
                       else QDialogButtonBox.StandardButton.Ok).click()
        QtCore.QTimer.singleShot(0,edit)
        window.axis_settings_button.click()
        assert len(observed)==3
        return observed

    assert axis_dialog([2.25,2.75,3.25],cancel=True)==[0,0,0]
    assert view.axis_lengths==default_axes
    axis_dialog([2.25,0,3.25])
    assert view.axis_lengths==(2.25,default_axes[1],3.25)
    assert axis_dialog(reset=True)==[2.25,0,3.25]
    assert view.axis_lengths==default_axes
    default_glb=view.export_glb_bytes()
    axis_dialog([2.25,2.75,3.25])
    assert view.axis_lengths==(2.25,2.75,3.25)
    glb=output/'visible-model.glb' 
    png=output/'current-view.png'
    rotated=output/'rotated-view.png'
    original_glb=output/'original-colors.glb'
    files=iter(map(str,[glb,original_glb,png,rotated]))
    hidden=vtkRenderWindow()
    hidden.SetOffScreenRendering(1)
    hidden.SetSize(520,360)
    hidden.SetMultiSamples(0)
    hidden.SetAlphaBitPlanes(1)
    camera=view.renderer.GetActiveCamera()
    camera_position=camera.GetPosition()
    view.window.RemoveRenderer(view.renderer)
    hidden.AddRenderer(view.renderer)
    errors=[]
    try:
        with patch.object(QtWidgets.QFileDialog,'getSaveFileName',side_effect=lambda *a,**k:(next(files),'')), \
             patch.object(QtWidgets.QMessageBox,'warning',side_effect=lambda _,title,msg:errors.append(msg)), \
             patch.object(view,'export_png_bytes',side_effect=lambda:render_window_png(hidden)):
            assert window.glb_vivid.isChecked()
            selected_color=view.face_appearances[inner].actor.GetProperty().GetColor()
            window.export_glb_button.click()
            window.glb_vivid.click()
            assert not window.glb_vivid.isChecked()
            window.export_glb_button.click()
            window.glb_vivid.click()
            assert view.face_appearances[inner].actor.GetProperty().GetColor()==selected_color
            window.export_png_button.click()
            camera.Azimuth(45)
            camera.Elevation(22)
            window.export_png_button.click()
        assert not errors,errors
    finally:
        hidden.RemoveRenderer(view.renderer)
        view.window.AddRenderer(view.renderer)
        hidden.Finalize()
        camera.SetPosition(*camera_position)
    content=glb.read_bytes()
    assert struct.unpack_from('<4sII',content)==(b'glTF',2,len(content))
    json_length,json_type=struct.unpack_from('<I4s',content,12)
    assert json_type==b'JSON'
    g=json.loads(content[20:20+json_length])
    axis_names=['X axis','Y axis','Z axis','Coordinate origin']
    assert [m['name'] for m in g['meshes'][len(shown):]]==axis_names
    assert g['nodes'][-1]['name']=='Coordinate axes'
    assert len(g['meshes'])==len(shown)+4
    axes_length=view.axis_lengths
    def values(doc, raw, idx):
        size=struct.unpack_from('<I',raw,12)[0]
        accessor=doc['accessors'][idx]
        buffer_view=doc['bufferViews'][accessor['bufferView']]
        offset=28+size+buffer_view.get('byteOffset',0)+accessor.get('byteOffset',0)
        dim=3 if accessor['type']=='VEC3' else 1
        dtype={5125:'<u4',5126:'<f4',5123:'<u2'}[accessor['componentType']]
        return np.frombuffer(raw,dtype=dtype,count=dim*accessor['count'],offset=offset).reshape(-1,dim)
    size=struct.unpack_from('<I',default_glb,12)[0]
    g0=json.loads(default_glb[20:20+size])
    for before, after in zip(g0['meshes'][:len(shown)],g['meshes'][:len(shown)]):
        a,b=before['primitives'][0],after['primitives'][0]
        assert np.array_equal(values(g0,default_glb,a['attributes']['POSITION']),values(g,content,b['attributes']['POSITION']))
        assert np.array_equal(values(g0,default_glb,a['indices']),values(g,content,b['indices']))
    for index, (component, sign) in enumerate(((0,1),(2,-1),(1,1))):
        primitive=g['meshes'][len(shown)+index]['primitives'][0]
        points=values(g,content,primitive['attributes']['POSITION'])
        along=points[:,component]*sign
        radial=np.linalg.norm(np.delete(points,component,axis=1),axis=1)
        end=axes_length[index]
        assert np.isclose(along.max(),end,rtol=1e-6)
        assert radial[np.isclose(along,end)].max()<1e-7
        assert radial[np.isclose(along,.8*end)].max()>.04*default_axes[index]
        assert radial[along<.5*end].max()<.012*default_axes[index]
    assert all(m['primitives'][0]['mode']==4 for m in g['meshes'])
    assert g['materials'][0]['pbrMetallicRoughness']['baseColorFactor'][3]==.28
    assert g['materials'][0]['alphaMode']=='BLEND'
    from colorsys import rgb_to_hsv
    raw_original=original_glb.read_bytes()
    length_original=struct.unpack_from('<I',raw_original,12)[0]
    original=json.loads(raw_original[20:20+length_original])
    assert raw_original[20+length_original:]==content[20+json_length:]
    assert {k:x for k,x in original.items() if k!='materials'}=={k:x for k,x in g.items() if k!='materials'}
    assert original['materials'][len(shown):]==g['materials'][len(shown):]
    def rgb_from_material(m):
        rgb=m['pbrMetallicRoughness']['baseColorFactor'][:3]
        return tuple(x*12.92 if x<=.0031308 else 1.055*x**(1/2.4)-.055 for x in rgb)
    for before, after in zip(original['materials'],g['materials']):
        assert before['pbrMetallicRoughness']['baseColorFactor'][3]==after['pbrMetallicRoughness']['baseColorFactor'][3]
        assert before.get('alphaMode')==after.get('alphaMode')
    previous=rgb_from_material(original['materials'][0])
    updated=rgb_from_material(g['materials'][0])
    assert np.allclose(previous,selected_color)
    hue,sat,val=rgb_to_hsv(*previous)
    h,s,v=rgb_to_hsv(*updated)
    assert np.isclose(h,hue) and np.isclose(v,val) and s>sat+.1
    assert g['meshes'][0]['name']==view.face_appearances[inner].label
    assert all(m['name']!=view.face_appearances[outer].label for m in g['meshes'])
    with Image.open(png) as a,Image.open(rotated) as b:
        assert a.size==b.size==(520,360)
        assert ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox()
        assert any(x<y for x,y in a.getextrema())
    assert mesh_acceptance_metrics(window.last_result)==initial
    return {'ok':True,'glb_faces':len(shown),'hidden_face_excluded':True,
            'vivid_glb':True,'original_saturation':sat,'vivid_saturation':s,'custom_dialog_reset_cancel':True,'cone_tips_verified':True,'axes_length':list(axes_length),'glb_axes':axis_names,'png_size':[520,360],'camera_change_visible':True,'geometry_unchanged':True}


def run_native_input_check(app,window,image_path,output,network_blocked=False,text_input=None,example_key=None,face_controls=False,exports=False,parameter_defaults=False,drag_drop=False):
    """Drive the actual asynchronous UI pipeline; no replacement OCR or solver."""
    import json
    import sys
    from PySide6 import QtCore, QtWidgets
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    state={'ok':False,'network_blocked':network_blocked,'completed_stages':[]}
    phase='load' if text_input is None and example_key is None else 'observe_input'
    observation_started=None
    before_manual_action=None

    def finish(error=None):
        if error:state['error']=str(error)
        state['elapsed_seconds']=time.monotonic()-started
        (output/'native-qa.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        QtCore.QTimer.singleShot(500,lambda:app.exit(0 if state['ok'] else 2))

    def poll():
        nonlocal phase,observation_started,before_manual_action
        try:
            if time.monotonic()-started>300:raise TimeoutError('原生完整流程验证超过300秒。')
            if window._tasks:
                QtCore.QTimer.singleShot(100,poll);return
            if phase=='load':
                if window.current_document is None or window.preview.original_image is None:
                    raise RuntimeError(window.status.text())
                state['completed_stages'].append('document_input')
                phase='recognize';window.recognize_button.click()
            elif phase=='recognize':
                if not window.raw_edit.toPlainText().strip():raise RuntimeError(window.status.text())
                state['completed_stages'].append('actual_local_ai')
                state['original_text']=window.raw_edit.toPlainText()
                phase='observe_input'
            elif phase=='observe_input':
                if observation_started is None:
                    observation_started=time.monotonic()
                    before_manual_action={
                        'raw':window.raw_edit.toPlainText(),
                        'normalized':window.normalized_edit.toPlainText(),
                        'explanation':window.explanation.toPlainText(),
                    }
                elapsed=time.monotonic()-observation_started
                if window.current_spec is not None or window.last_result is not None:
                    raise AssertionError('input triggered mathematical analysis or generation before manual action')
                if (window.raw_edit.toPlainText()!=before_manual_action['raw']
                    or window.normalized_edit.toPlainText()!=before_manual_action['normalized']
                    or window.explanation.toPlainText()!=before_manual_action['explanation']):
                    raise AssertionError('input was rewritten before manual validation')
                if elapsed<1.2:
                    QtCore.QTimer.singleShot(100,poll);return
                control_labels=[control.text() for cls in (QtWidgets.QCheckBox,QtWidgets.QPushButton)
                                for control in window.findChildren(cls)]
                if any('自动判断' in label or '重新判断' in label for label in control_labels):
                    raise AssertionError('automatic classification controls remain')
                state['automatic_classification_removed']=True
                state['no_analysis_before_manual_action']=True
                state['input_observation_seconds']=elapsed
                state['normalized_before_manual_action']=before_manual_action['normalized']
                state['manual_validation_requested']=True
                phase='validate';window.parse_button.click()
            elif phase=='validate':
                if parameter_defaults:
                    assert window._parameters()=={'h':1.}
                    assert not window.parameter_hint.isHidden() and '\u9884\u89c8\u503c' in window.parameter_hint.text()
                    assert window.last_result is None
                if window.current_spec is None:raise RuntimeError(window.status.text())
                state['model_absent_before_confirmation']=window.last_result is None
                if not state['model_absent_before_confirmation']:raise AssertionError('model generated before confirmation')
                state['completed_stages'].append('math_validation')
                state['generation_confirmation_clicked']=True
                phase='generate';window.generate_button.click()
            elif phase=='generate':
                if window.last_result is None or window.current_spec is None:raise RuntimeError(window.status.text())
                state['completed_stages'].extend(['geometry_creation','native_display'])
                state.update(kind=window.current_spec.kind,
                    normalized=window.normalized_edit.toPlainText(),explanation=window.explanation.toPlainText(),
                    surfaces=len(window.last_result.surfaces),lines=len(window.last_result.lines),
                    native_renderer=window.view.window.GetClassName(),
                    browser_modules_loaded=any('QtWebEngine' in name for name in sys.modules),
                    model_name=window._recognizer.model_name if window._recognizer else None,
                    device=window._recognizer.device if window._recognizer else None,
                    display_bounds=window.current_spec.display_bounds,
                    mesh_metrics=mesh_acceptance_metrics(window.last_result),
                    geometry_method=window.last_result.statistics.get('method'),
                    native_metrics=native_acceptance_metrics(window.view),
                    surface_summaries=[{'label':surface.label,'triangles':len(surface.faces),
                        'minimum':np.asarray(surface.vertices)[surface.faces].min(axis=(0,1)).tolist(),
                        'maximum':np.asarray(surface.vertices)[surface.faces].max(axis=(0,1)).tolist(),
                        'min_z':float(np.asarray(surface.vertices)[surface.faces][:,:,2].min()),
                        'max_z':float(np.asarray(surface.vertices)[surface.faces][:,:,2].max())}
                        for surface in window.last_result.surfaces])
                if parameter_defaults:
                    assert window.current_spec.parameters=={'h':1.}
                    assert window._preview_values=={'h':1.}
                    assert state['mesh_metrics']['closed_edges']
                    assert abs(state['mesh_metrics']['volume']/(2*np.pi)-1)<.02
                    state['parameter_default']={'h':1,'labeled_preview':True,
                                                'volume':state['mesh_metrics']['volume']}
                    state['ok']=not state['browser_modules_loaded']
                    finish();return
                if exports:
                    state['export_checks']=verify_export_buttons(window,output)
                    state['ok']=not state['browser_modules_loaded']
                    finish();return
                if face_controls:
                    from .app import MANUAL_EXAMPLE, MANUAL_PARAMETERS
                    assert MANUAL_EXAMPLE in window.raw_edit.placeholderText()
                    assert MANUAL_PARAMETERS in window.raw_edit.placeholderText()
                    state['manual_example_visible']=True
                    state['recognize_button_text']=window.recognize_button.text()
                    assert state['recognize_button_text']=='识别'
                    state['face_controls']=verify_face_controls(window)
                    state['ok']=not state['browser_modules_loaded']
                    finish();return
                for filename in ('native-window.png','native-viewport.png'):
                    previous=output/filename
                    if previous.is_file():previous.unlink()
                window.view.window.Render()
                if not window.screen().grabWindow(window.winId()).save(str(output/'native-window.png')):
                    raise RuntimeError('无法保存本次原生窗口截图。')
                window.view.capture_for_verification(output/'native-viewport.png')
                for name in ('native-window.png','native-viewport.png'):
                    path=output/name
                    if not path.is_file() or path.stat().st_size<=32 or path.read_bytes()[:8]!=b'\x89PNG\r\n\x1a\n':
                        raise RuntimeError('本次原生截图文件不完整：'+name)
                state['native_screenshots_saved']=True
                state['ok']=not state['browser_modules_loaded']
                finish();return
            QtCore.QTimer.singleShot(150,poll)
        except Exception as exc:finish(exc)

    def start():
        try:
            if example_key is not None:
                from .app import EXAMPLES
                if example_key not in EXAMPLES or not EXAMPLES[example_key]:
                    raise AssertionError('requested example is missing from the executable')
                errors=[]
                before=window.raw_edit.toPlainText()
                def choose():
                    dialog=app.activeModalWidget()
                    try:
                        tree=dialog.findChild(QtWidgets.QTreeWidget,'exampleTree')
                        iterator=QtWidgets.QTreeWidgetItemIterator(tree)
                        while iterator.value() is not None:
                            item=iterator.value()
                            if item.data(0,QtCore.Qt.ItemDataRole.UserRole)==example_key:break
                            iterator+=1
                        else:raise AssertionError('example has no visible catalog entry')
                        lineage=[];ancestor=item
                        while ancestor is not None:
                            lineage.insert(0,ancestor.text(0));ancestor=ancestor.parent()
                        tree.expandAll();tree.setCurrentItem(item);tree.scrollToItem(item)
                        if window.raw_edit.toPlainText()!=before or window.current_spec is not None or window.last_result is not None:
                            raise AssertionError('previewing example changed input or generated a model')
                        state['example_preview_preserves_input']=True
                        state['example_path']=lineage;state['example_key']=example_key
                        catalog=output/'example-catalog.png'
                        if catalog.is_file():catalog.unlink()
                        if not dialog.grab().save(str(catalog)):raise RuntimeError('cannot save example catalog screenshot')
                        state['explicit_example_use_clicked']=True
                        dialog.findChild(QtWidgets.QPushButton,'useExample').click()
                    except Exception as exc:
                        errors.append(exc)
                        if dialog is not None:dialog.reject()
                open_examples_via_help(app,window,choose)
                if errors:raise errors[0]
                if window.raw_edit.toPlainText()!=EXAMPLES[example_key]:raise AssertionError('example did not fill the expected formula')
                state['completed_stages'].append('example_input')
                state['original_text']=window.raw_edit.toPlainText()
            elif text_input is None and drag_drop:
                from PySide6 import QtGui
                path=Path(image_path).resolve()
                mime=QtCore.QMimeData()
                mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
                pos=window.preview.rect().center()
                actions=QtCore.Qt.DropAction.CopyAction|QtCore.Qt.DropAction.MoveAction
                enter=QtGui.QDragEnterEvent(pos,actions,mime,QtCore.Qt.MouseButton.LeftButton,QtCore.Qt.KeyboardModifier.NoModifier)
                app.sendEvent(window.preview,enter)
                assert enter.isAccepted() and enter.dropAction()==QtCore.Qt.DropAction.CopyAction
                assert window.preview._drop_active
                drop=QtGui.QDropEvent(QtCore.QPointF(pos),actions,mime,QtCore.Qt.MouseButton.LeftButton,QtCore.Qt.KeyboardModifier.NoModifier)
                app.sendEvent(window.preview,drop)
                assert drop.isAccepted() and drop.dropAction()==QtCore.Qt.DropAction.CopyAction
                assert not window.preview._drop_active and window._tasks
                assert window._pending_document_path.resolve()==path
                state['drag_drop_copy_only']=True
                state['completed_stages'].append('drag_input')
            elif text_input is None:window.load_document(str(image_path))
            else:
                state['completed_stages'].append('text_input')
                state['original_text']=text_input
                window.raw_edit.setPlainText(text_input)
            QtCore.QTimer.singleShot(150,poll)
        except Exception as exc:finish(exc)
    QtCore.QTimer.singleShot(600,start)


def open_examples_via_help(app,window,on_catalog):
    """Drive the two dialogs from the same entry the user can see."""
    from PySide6 import QtCore,QtWidgets
    failures=[]
    def open_catalog():
        modal=app.activeModalWidget()
        try:
            assert modal is not None and modal.objectName()=='manualInputHelp'
            button=modal.findChild(QtWidgets.QPushButton,'browseInputExamples')
            assert button is not None and button.isVisible()
            QtCore.QTimer.singleShot(80,on_catalog)
            button.click()
        except Exception as exc:
            failures.append(exc)
            if modal is not None:
                modal.reject()
    QtCore.QTimer.singleShot(80,open_catalog)
    window.help_button.click()
    if failures:
        raise failures[0]


def run_layout_checks(app, window, native=False):
    """Exercise sizing without opening a live on-screen or OpenGL window."""
    from unittest.mock import patch
    from PySide6 import QtCore, QtGui, QtWidgets
    from .app import centered_window_rect
    from .native_view import NativeView, QVTKRenderWindowInteractor

    cases=[]
    marg=QtCore.QMargins(8,31,8,8)
    for x,y,width,height in [(0,0,1920,1040),(0,0,1366,728),(0,0,1024,550),
                              (-1280,42,1280,682),(1920,0,900,536),(0,0,640,480)]:
        area=QtCore.QRect(x,y,width,height)
        client=centered_window_rect(area,marg)
        frame=client.marginsAdded(marg)
        assert area.contains(frame),(area,frame)
        assert abs(area.center().x()-frame.center().x())<=1
        assert abs(area.center().y()-frame.center().y())<=1
        cases.append({'workarea':[x,y,width,height],'client':[client.width(),client.height()]})
    def viewport_bounds(widget):
        return QtCore.QRect(widget.mapTo(window,QtCore.QPoint()),widget.size())
    with patch.object(NativeView,'_initialize_native',lambda self:None), \
         patch.object(QVTKRenderWindowInteractor,'paintEvent',lambda self,event:None):
        if native:
            assert app.platformName()=='windows',app.platformName()
            window.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
            window.setWindowOpacity(0)
        window.show_fitted()
        for _ in range(8): app.processEvents()
        screen=window.windowHandle().screen()
        workarea=screen.availableGeometry()
        frame=window.frameGeometry()
        client=window.geometry()
        assert window.isMaximized()
        assert workarea.contains(client),(workarea,client,frame)
        assert client.width()>=workarea.width()-24,(workarea,client)
        assert client.height()>=workarea.height()-48,(workarea,client)
        def scroll_metrics(scroll):
            return [scroll.horizontalScrollBar().maximum(),scroll.verticalScrollBar().maximum()]
        startup={'workarea':workarea.getRect(),'client':client.getRect(),
                 'scale':screen.devicePixelRatio(),'platform':app.platformName(),
                 'input_scroll':scroll_metrics(window.input_scroll),
                 'settings_scroll':scroll_metrics(window.right_scroll)}
        if client.height()>=720 and client.width()>=1000:
            assert startup['input_scroll']==[0,0],startup
        if client.height()>=780 and client.width()>=1100:
            assert startup['settings_scroll']==[0,0],startup
        assert window.generate_button.isVisible() and window.rect().contains(viewport_bounds(window.generate_button))
        window.showNormal()
        for _ in range(3): app.processEvents()
        if native:
            assert workarea.contains(window.geometry()),(workarea,window.geometry())
        for width,height,compact in [(1366,684,False),(1024,526,False),(888,500,True),(640,444,True)]:
            window.resize(width,height)
            window.panel_tabs.setCurrentIndex(0)
            for _ in range(2): app.processEvents()
            assert window.size()==QtCore.QSize(width,height)
            assert window.panel_tabs.isVisible()==compact
            assert window.generate_button.isVisible() and window.rect().contains(viewport_bounds(window.generate_button))
            assert window.left_card.isVisible()
            if compact:
                assert not window.right_card.isVisible()
                window.panel_tabs.setCurrentIndex(1)
                app.processEvents()
                assert not window.left_card.isVisible()
            assert window.right_card.isVisible()
            for button in (window.export_png_button,window.export_glb_button):
                assert button.isVisible() and window.rect().contains(viewport_bounds(button))
            window.right_scroll.ensureWidgetVisible(window.bound_edits[-1],0,0)
            app.processEvents()
            viewport=window.right_scroll.viewport()
            assert viewport.rect().contains(window.bound_edits[-1].mapTo(viewport,window.bound_edits[-1].rect().center()))
            controls=[window.bounds_grid.itemAt(i).widget() for i in range(window.bounds_grid.count())]
            control_rects=[viewport_bounds(widget) for widget in [*controls,window.quality]]
            assert all(not rect.intersects(other)
                       for i,rect in enumerate(control_rects) for other in control_rects[i+1:])
            assert window._bounds()==(-5.,5.,-5.,5.,-5.,5.)
            for field in window.bound_edits:
                assert field.buttonSymbols()==QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
                assert field.lineEdit().alignment() & QtCore.Qt.AlignmentFlag.AlignHCenter
                # Qt's style option must explicitly say there are no spinner arrows,
                # rather than relying on visual spacing or a larger window.
                opt=QtWidgets.QStyleOptionSpinBox()
                field.initStyleOption(opt)
                assert opt.buttonSymbols==QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
                assert field.lineEdit().geometry().width()>=field.width()-24
            from PySide6.QtTest import QTest
            field=window.bound_edits[0]
            field.setFocus()
            field.lineEdit().selectAll()
            QTest.keyClicks(field.lineEdit(),'-12.5')
            QTest.keyClick(field.lineEdit(),QtCore.Qt.Key.Key_Return)
            assert window._bounds()[0]==-12.5 and not window.auto_view_checkbox.isChecked()
            field.setValue(-5)

        window.resize(1366,728)
        window.panel_tabs.setCurrentIndex(0)
        app.processEvents()
        assert not window.explanation.isVisible()
        window.explanation_toggle.click()
        for _ in range(4): app.processEvents()
        viewport=window.input_scroll.viewport()
        assert window.explanation.isVisible()
        assert viewport.rect().contains(window.explanation.mapTo(viewport,window.explanation.rect().center()))
        window.explanation_toggle.click()
        assert not window.explanation.isVisible()
        from .app import EXAMPLES
        assert window.help_button.isVisible() and not hasattr(window,'examples')
        old_input='x=9'
        window.raw_edit.setPlainText(old_input)
        chosen=[]
        errors=[]
        def verify_catalog():
            modal=app.activeModalWidget()
            try:
                assert modal is not None and modal.objectName()=='examplesDialog'
                tree=modal.findChild(QtWidgets.QTreeWidget,'exampleTree')
                use=modal.findChild(QtWidgets.QPushButton,'useExample')
                item=tree.currentItem()
                assert item.childCount() and not use.isEnabled()
                while item.childCount():
                    item=item.child(0)
                tree.setCurrentItem(item)
                key=item.data(0,QtCore.Qt.ItemDataRole.UserRole)
                assert key in EXAMPLES and use.isEnabled()
                assert window.raw_edit.toPlainText()==old_input
                assert window.last_result is None
                chosen.append(key)
                use.click()
            except Exception as exc:
                errors.append(exc)
                if modal is not None:
                    modal.reject()
        open_examples_via_help(app,window,verify_catalog)
        if errors:
            raise errors[0]
        assert chosen and window.raw_edit.toPlainText()==EXAMPLES[chosen[0]]
        assert window.current_spec is None and window.last_result is None
        assert window.view._initialized is False
    return {'ok':True,'centered_restore_cases':cases,'startup':startup,'compact_tabs':True,
            'help_catalog_one_click_fill_verified':True,'bottom_actions_accessible':True,'non_overlapping_range_controls':True,
            'range_input_no_arrows':True,'signed_decimal_input_verified':True}



def run_corpus_audit(plan, target, resources, first=None, last=None):
    """Trace the actual OCR/conversion/model stages; not a math acceptance score."""
    import hashlib
    import json
    import math
    import re
    import sys
    from io import BytesIO
    from PIL import Image
    from .embedded_ocr import make_recognizer
    from .spec import MissingParameterValues

    plan=Path(plan).resolve(strict=True)
    doc=json.loads(plan.read_text(encoding='utf8'))
    rows=doc['rows']
    if (doc.get('validated_cloud_candidate')!=306 or
            doc.get('same_original_manifest_sha256')!='b7fcfd05fc182dc3f9b828af29f7621bd9356bf67e07275c392e31b888092273' or
            not isinstance(rows,list) or len(rows)!=357):
        raise ValueError('必须使用已冻结的 357 张原图清单。')
    params=doc.get('explicit_test_parameters',{})
    if not isinstance(params,dict) or set(params)-{str(i) for i in range(1,358)}:
        raise ValueError('验收参数清单无效。')
    for groups in params.values():
        if not isinstance(groups,dict):
            raise ValueError('验收参数必须列出适用项。')
        for key, values in groups.items():
            if not re.fullmatch(r'(?:whole|part:[1-9][0-9]*)',key) or not isinstance(values,dict) or not values:
                raise ValueError('验收参数必须明确对应单个公式。')
            for name,value in values.items():
                if (not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,27}',name) or
                        type(value) not in (int,float) or not math.isfinite(value)):
                    raise ValueError('测试值必须是明确的有限实数。')
    seen=set()
    for i,row in enumerate(rows,1):
        key=(row['source'],row['id'])
        if (row['file']!=f'inputs/{i:03d}.png' or key in seen or
                key[0] not in ('existing_images','word_original_layout') or
                not isinstance(key[1],str) or not key[1] or
                not re.fullmatch(r'[0-9a-f]{64}',row['sha256']) or
                type(row['bytes']) is not int or not 1<=row['bytes']<=16_000_000):
            raise ValueError('原图清单含重复、不支持或错误的记录。')
        seen.add(key)
    first=1 if first is None else first
    last=len(rows) if last is None else last
    if not 1<=first<=last<=len(rows):
        raise ValueError('原图序号范围无效。')
    target=Path(target)
    target.mkdir(exist_ok=False)

    def save(name, obj):
        out=target/name
        tmp=out.with_suffix('.partial')
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
        tmp.replace(out)

    def construct(formula, resolution, params=None):
        result={'geometry':'not_run','parameter_values':params or {}}
        if not formula:
            return result
        try:
            spec=parse_problem(formula,parameters=params)
            mesh=build_geometry(spec,resolution)
            metrics=mesh_acceptance_metrics(mesh)
            lines=[x for x in mesh.lines if not x.surface_guide]
            valid=bool(mesh.surfaces or lines or (mesh.points is not None and len(mesh.points)))
            if spec.kind=='solid':
                valid &= bool(metrics.get('closed_edges') and metrics.get('volume'))
            result.update(geometry='generated' if valid else 'quality_failed',kind=spec.kind,mesh=metrics,
                          line_sizes=[len(x.points) for x in lines])
            if lines:
                endpoints=np.asarray([[x.points[0],x.points[-1]] for x in lines if len(x.points)])
                result['line_endpoints']=endpoints.tolist()
            if mesh.points is not None:
                result['points']=np.asarray(mesh.points).tolist()
        except MissingParameterValues as exc:
            result.update(geometry='parameters_required',missing_parameters=list(exc.names))
        except Exception as exc:
            result.update(geometry='error',error=f'{type(exc).__name__}: {exc}')
        return result

    save('invocation.json',dict(schema=1,first=first,last=last,network_guard_requested=True,
         frozen_process=bool(getattr(sys,'frozen',False)),platform=sys.platform,
         plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
         images_are_not_math_accepted_by_this_tool=True))
    recognizer=make_recognizer(resources/'assets/models')
    errors=0
    for i in range(first,last+1):
        row=rows[i-1]
        info=dict(id=row['id'],source=row['source'],file=row['file'],expected_sha256=row['sha256'],
                  image='not_run',ocr='not_run',conversion='not_run',whole={'geometry':'not_run'},parts=[])
        try:
            path=(plan.parent/row['file']).resolve(strict=True)
            if not path.is_relative_to(plan.parent) or path.stat().st_size!=row['bytes']:
                raise ValueError('原图不在验收目录内，或文件大小不符。')
            blob=path.read_bytes()
            actual=hashlib.sha256(blob).hexdigest()
            info['actual_sha256']=actual
            if actual!=row['sha256']:
                raise ValueError('原图 SHA-256 不符；未运行识别。')
            with Image.open(BytesIO(blob),formats=['PNG']) as im:
                im.load()
                info['image']='opened'
                item=recognizer.recognize(im,mode='ocr')
            info.update(ocr='transcribed' if item.original_text.strip() else 'empty',
                        ocr_text=item.original_text,stem=item.question_stem,
                        conversion=item.conversion_status,formula=item.geometry_formula,
                        explanation=item.geometry_explanation,unresolved_math=item.unresolved_math)
            sample=params.get(str(i),{})
            units={str(p.number) for p in item.question_parts}
            if set(sample)-({'whole'} if item.geometry_formula else set())-{f'part:{n}' for n in units}:
                raise ValueError('验收清单为不存在的公式提供了测试参数。')
            def report_formula(formula,resolution,key):
                result=construct(formula,resolution)
                if key in sample:
                    if not formula:
                        raise ValueError('没有公式的位置不能提供测试参数。')
                    result['explicit_sample']=construct(formula,resolution,sample[key])
                return result
            # An optional geometry choice is not a unique answer. Keep its text
            # diagnostic and never automatically select/display it as the answer.
            if item.conversion_status not in ('ambiguous_geometry','source_formula_conflict'):
                info['whole']=report_formula(item.geometry_formula,32,'whole')
            for pos,p in enumerate(item.question_parts,1):
                part=dict(position=pos,number=p.number,label=getattr(p,'label',None),
                          text=p.text,formula=p.formula,explanation=p.explanation)
                part.update(report_formula(p.formula,48,f'part:{p.number}'))
                info['parts'].append(part)
        except Exception as exc:
            info['execution_error']=f'{type(exc).__name__}: {exc}'
            errors+=1
        save(f'{i:03d}.json',info)
    save('summary.json',dict(rows_written=last-first+1,execution_errors=errors,
                           complete=True,passed_mathematical_acceptance=False))
    return 2 if errors else 0
