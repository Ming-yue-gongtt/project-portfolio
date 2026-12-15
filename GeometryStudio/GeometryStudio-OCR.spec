# -*- mode: python ; coding: utf-8 -*-
"""Lightweight offline OCR profile; separate from the legacy Paddle release."""
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata
import json, hashlib

root=Path(SPECPATH).resolve()
model=root/'assets/models/geometry_ocr'
manifest=json.loads((model/'source_manifest.json').read_text(encoding='utf-8'))
files={sub+'/'+entry['file']:entry['sha256'] for sub in ('formula','text') for entry in manifest[sub]['files']}
def bundle_file(n):
    path=model/n
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==files[n],n
    return(str(path),str(Path('assets/models/geometry_ocr')/Path(n).parent))
datas=[bundle_file(n) for n in sorted(files)]
datas += [(str(model/'source_manifest.json'),'assets/models/geometry_ocr')]
for f in (model/'notices').glob('*'):
    if f.is_file():datas.append((str(f),'assets/models/geometry_ocr/notices'))
datas += collect_data_files('rapidocr',excludes=['models/**','**/*.onnx','**/*.pth'])
datas += copy_metadata('rapidocr')
datas += copy_metadata('onnxruntime')
datas += copy_metadata('tokenizers')
hiddenimports=[
 'geometry_studio.embedded_ocr','vtkmodules.qt.QVTKRenderWindowInteractor','vtkmodules.util.numpy_support',
 'vtkmodules.vtkCommonCore','vtkmodules.vtkCommonMath','vtkmodules.vtkCommonDataModel',
 'vtkmodules.vtkCommonExecutionModel','vtkmodules.vtkCommonTransforms','vtkmodules.vtkFiltersCore',
 'vtkmodules.vtkFiltersGeneral','vtkmodules.vtkFiltersGeometry','vtkmodules.vtkFiltersSources',
 'vtkmodules.vtkImagingCore','vtkmodules.vtkRenderingCore','vtkmodules.vtkRenderingOpenGL2',
 'vtkmodules.vtkRenderingFreeType','vtkmodules.vtkRenderingAnnotation','vtkmodules.vtkRenderingUI',
 'vtkmodules.vtkInteractionStyle','vtkmodules.vtkInteractionWidgets','vtkmodules.vtkIOImage',
 'scipy.optimize._linprog','scipy.special._ufuncs','sympy.solvers.simplex','PIL.ImageQt','pymupdf',
 'numpy','onnxruntime','tokenizers','cv2',
]
hiddenimports+=collect_submodules('rapidocr',on_error='warn once')
excludes=['torch','torchvision','transformers','paddle','paddlex','tensorflow','keras','jax','openvino','mnn',
          'tkinter','IPython','notebook','jupyter','pytest','pandas','matplotlib','PyQt5','PyQt6',
          'PySide6.QtWebEngineCore','PySide6.QtWebEngineWidgets','PySide6.QtWebEngineQuick',
          'PySide6.QtWebView','PySide6.QtQml','PySide6.QtQuick','huggingface_hub']
a=Analysis([str(root/'run.py')],pathex=[str(root)],binaries=collect_dynamic_libs('onnxruntime'),datas=datas,
           hiddenimports=hiddenimports,excludes=excludes,noarchive=False,optimize=0)
a.binaries=[entry for entry in a.binaries if Path(entry[0]).name.lower() not in ('icuuc.dll','icudt78.dll')]
pyz=PYZ(a.pure)
name='GeometryStudio-OCR'
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name=name,debug=False,strip=False,upx=False,console=False,
        disable_windowed_traceback=False,contents_directory='_internal')
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name=name)
