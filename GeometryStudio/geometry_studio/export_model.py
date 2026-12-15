"""Write self-contained glTF 2.0 binaries from the mathematical model."""
import colorsys
import json
import struct
import numpy as np

_TRIANGLES, _LINES, _LINE_STRIP, _POINTS = 4, 1, 3, 0


def _linear(channel):
    channel = min(1.0, max(0.0, float(channel)))
    return channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4


def _vivid_rgb(rgb):
    # Work in display RGB before the glTF linear conversion. Hold hue and
    # peak brightness fixed; neutral and fully saturated colors stay put.
    hue, saturation, value = colorsys.rgb_to_hsv(*rgb)
    if saturation <= 0 or saturation >= 1:
        return rgb
    return colorsys.hsv_to_rgb(hue, saturation / (.46 + .54 * saturation), value)


def glb_bytes(result, shown_faces, *, axes=(), vivid=False):
    """Export visible math geometry and, when supplied, separate 3D coordinate axes."""
    parts = []
    for mesh, rgb, opacity in shown_faces:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if faces.ndim != 2 or faces.shape[1] != 3 or not faces.size:
            continue
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("\u6a21\u578b\u542b\u6709\u65e0\u6548\u7684\u7f51\u683c\u7d22\u5f15\u3002")
        used, index = np.unique(faces, return_inverse=True)
        parts.append((mesh.label, vertices[used], index.ravel(), _TRIANGLES, rgb, opacity))
    for line in result.lines:
        if line.surface_guide:
            continue
        points = np.asarray(line.points, dtype=np.float64)
        if len(points) < 2:
            continue
        mode = _LINE_STRIP
        if line.dashed:
            selected = [i for start in range(0, len(points) - 1, 3) for i in (start, start + 1)]
            points = points[selected]
            mode = _LINES
        parts.append((line.label, points, None, mode, line.color, 1.0))
    if result.points is not None and np.size(result.points):
        parts.append(("\u70b9", np.asarray(result.points, dtype=np.float64).reshape(-1,3),
                      None, _POINTS, (.78,.08,.07), 1.0))
    if not parts:
        raise ValueError("\u6ca1\u6709\u53ef\u5bfc\u51fa\u7684\u53ef\u89c1\u6a21\u578b\uff0c\u8bf7\u5148\u663e\u793a\u81f3\u5c11\u4e00\u4e2a\u9762\u3002")
    main_count = len(parts)
    parts.extend((label, vertices, faces.ravel(), _TRIANGLES, color, 1.0)
                 for label, vertices, faces, color in axes)
    for _, vertices, _, _, _, _ in parts:
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("\u6a21\u578b\u5305\u542b\u65e0\u6548\u5750\u6807\u3002")

    # Subtract a shared origin before converting float64 to float32. A GLB
    # parent node restores the translation, so distant, thin geometry does
    # not collapse while baking the mesh. Z-up math goes to glTF's Y-up.
    low=np.min([p[1].min(axis=0) for p in parts[:main_count]],axis=0)
    high=np.max([p[1].max(axis=0) for p in parts[:main_count]],axis=0)
    origin=low/2 + high/2
    def y_up(p):
        return np.stack((p[...,0],p[...,2],-p[...,1]),axis=-1)
    views, accessors, meshes, nodes, materials = [], [], [], [], []
    binary=bytearray()
    def insert(array,target,kind,component):
        binary.extend(b'\0'*((-len(binary))%4))
        data=array.tobytes(order='C')
        views.append({'buffer':0,'byteOffset':len(binary),'byteLength':len(data),'target':target})
        binary.extend(data)
        a={'bufferView':len(views)-1,'componentType':component,
           'count':len(array),'type':kind}
        if kind=='VEC3':
            a.update(min=array.min(axis=0).tolist(),max=array.max(axis=0).tolist())
        accessors.append(a)
        return len(accessors)-1
    for part_index, (title, verts, indices, mode, rgb, opacity) in enumerate(parts):
        with np.errstate(over='ignore',invalid='ignore'):
            positions=np.asarray(y_up(verts-origin if part_index < main_count else verts),dtype='<f4')
        if not np.isfinite(positions).all():
            raise ValueError("\u5750\u6807\u8303\u56f4\u8d85\u51fa GLB \u7684\u6570\u503c\u9650\u5236\u3002")
        if vivid and part_index < main_count:
            rgb = _vivid_rgb(rgb)
        rgba=[*map(_linear,rgb),float(opacity)]
        material={'name':title,'doubleSided':True,
                  'pbrMetallicRoughness':{'baseColorFactor':rgba,'metallicFactor':0,'roughnessFactor':1},
                  'extensions':{'KHR_materials_unlit':{}}}
        if opacity<1:material['alphaMode']='BLEND'
        materials.append(material)
        primitive={'attributes':{'POSITION':insert(positions,34962,'VEC3',5126)},
                   'material':len(materials)-1,'mode':mode}
        if indices is not None:
            component, dtype=(5123,'<u2') if len(verts)<=65535 else (5125,'<u4')
            primitive['indices']=insert(np.asarray(indices,dtype=dtype),34963,'SCALAR',component)
        meshes.append({'name':title,'primitives':[primitive]})
        nodes.append({'name':title,'mesh':len(meshes)-1})
    root=len(nodes)
    nodes.append({'name':'GeometryStudio','children':list(range(main_count)),
                  'translation':y_up(origin).tolist()})
    scene_nodes=[root]
    if root > main_count:
        scene_nodes.append(len(nodes))
        nodes.append({'name':'Coordinate axes','children':list(range(main_count,root))})
    payload={'asset':{'version':'2.0','generator':'GeometryStudio'},
             'extensionsUsed':['KHR_materials_unlit'],
             'scene':0,'scenes':[{'nodes':scene_nodes}],'nodes':nodes,'meshes':meshes,
             'materials':materials,'accessors':accessors,'bufferViews':views,
             'buffers':[{'byteLength':len(binary)}]}
    contents=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    contents+=b' '*((-len(contents))%4)
    binary.extend(b'\0'*((-len(binary))%4))
    total=12+8+len(contents)+8+len(binary)
    return b''.join((struct.pack('<4sII',b'glTF',2,total),
        struct.pack('<I4s',len(contents),b'JSON'),contents,
        struct.pack('<I4s',len(binary),b'BIN\0'),binary))
