"""Native VTK viewport. No browser, HTML, JavaScript or web engine."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkFeatureEdges, vtkPolyDataNormals, vtkTriangleFilter
from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkSphereSource
from vtkmodules.vtkRenderingCore import vtkActor, vtkAssembly, vtkPolyDataMapper, vtkRenderer, vtkWindowToImageFilter
from vtkmodules.vtkRenderingAnnotation import vtkCaptionActor2D
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401: register native rendering backend
import vtkmodules.vtkRenderingFreeType  # noqa: F401: register font rendering
from .spec import GeometryResult, SurfaceMesh


@dataclass
class FaceAppearance:
    label: str
    mesh: SurfaceMesh
    actor: vtkActor
    edge: vtkActor
    default_color: tuple[float, float, float]
    opacity: float
    visible: bool = True


def render_window_png(window):
    """Capture the active camera without copying other desktop windows."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    window.Render()
    capture=vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.ReadFrontBufferOff()
    capture.SetInputBufferTypeToRGB()
    capture.Update()
    img=capture.GetOutput()
    pixels=img.GetPointData().GetScalars()
    if pixels is None or min(img.GetDimensions()[:2])<2:
        raise ValueError('\u65e0\u6cd5\u8bfb\u53d6\u5f53\u524d\u4e09\u7ef4\u89c6\u56fe\u3002')
    colors=vtk_to_numpy(pixels)
    if not np.any(colors.min(axis=0)!=colors.max(axis=0)):
        raise ValueError('\u6355\u83b7\u5230\u7a7a\u767d\u89c6\u56fe\uff0c\u8bf7\u6062\u590d\u7a97\u53e3\u540e\u91cd\u8bd5\u3002')
    writer=vtkPNGWriter()
    writer.SetWriteToMemory(True)
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()
    result=writer.GetResult()
    data=vtk_to_numpy(result).tobytes() if result is not None else b''
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('PNG \u751f\u6210\u5931\u8d25\u3002')
    return data


class NativeView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)
        self.window = self.vtk_widget.GetRenderWindow()
        self.window.SetAlphaBitPlanes(1)
        self.window.SetMultiSamples(0)
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(1.0, 1.0, 1.0)
        self.renderer.SetUseDepthPeeling(True)
        self.renderer.SetMaximumNumberOfPeels(80)
        self.renderer.SetOcclusionRatio(0.05)
        self.window.AddRenderer(self.renderer)
        style = vtkInteractorStyleTrackballCamera()
        style.SetAutoAdjustCameraClippingRange(False)
        self.vtk_widget.SetInteractorStyle(style)
        self._initialized = False
        self.surface_actors = []
        self.face_appearances = []
        self.surface_guides = []
        self.geometry_actors = []
        self.axes_actor = None
        self._axis_captions = []
        self._axis_parts = []
        self.axis_overrides = (None, None, None)
        self.axis_lengths = (3.0,)*3
        self._axis_auto_length = 3.0
        self._frame_bounds = None
        self.opacity = 0.62
        self.current_result = None
        self._geometry_bounds = None
        self._clipping_observer = self.renderer.AddObserver('StartEvent', self._prepare_frame)
        self._make_axes(3.0)
        self.reset_view()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._initialized:
            QtCore.QTimer.singleShot(0, self._initialize_native)

    def _initialize_native(self):
        if self._initialized:
            return
        # QWidget reparenting during construction may replace its HWND. Bind
        # only after the final native widget hierarchy exists.
        self.window.SetWindowInfo(str(int(self.vtk_widget.winId())))
        self.vtk_widget.Initialize()
        self._initialized = True
        self.window.Render()

    def _render(self):
        if self._initialized:
            self.window.Render()

    def _prepare_frame(self, caller=None, event=None):
        # Interaction changes the camera. Fit depth clipping to the object on
        # each frame; distant world-origin axes must not clip a translated model.
        if self._frame_bounds is not None:
            self.renderer.ResetCameraClippingRange(self._frame_bounds)

    @staticmethod
    def _actor(polydata, color, opacity=1.0, line_width=1.0):
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(opacity)
        actor.GetProperty().SetLineWidth(line_width)
        return actor

    def _make_axes(self, length):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        self._axis_auto_length = length
        self.axis_lengths = tuple(length if item is None else item for item in self.axis_overrides)
        if self.axes_actor is not None:
            self.renderer.RemoveActor(self.axes_actor)
        for caption in self._axis_captions:
            self.renderer.RemoveActor(caption)
        self._axis_captions = []
        self._axis_parts = []
        self.axes_actor = vtkAssembly()
        colors = ((.90,.10,.10), (.08,.59,.26), (.12,.27,.94))
        for i, (name, axis_length, color) in enumerate(zip('XYZ', self.axis_lengths, colors)):
            arrow = vtkArrowSource()
            arrow.SetTipLength(.20)
            # Very long manual axes should not grow into thick columns.
            radius = min(axis_length, length)
            arrow.SetTipRadius(.055 * radius / axis_length)
            arrow.SetShaftRadius(.010 * radius / axis_length)
            arrow.SetTipResolution(32)
            arrow.SetShaftResolution(24)
            arrow.Update()
            poly = vtkPolyData()
            poly.DeepCopy(arrow.GetOutput())
            points = vtkPoints()
            points.SetDataTypeToDouble()
            for source in vtk_to_numpy(arrow.GetOutput().GetPoints().GetData()):
                p = np.roll(source.astype(float), i) * axis_length
                points.InsertNextPoint(*p)
            poly.SetPoints(points)
            actor = self._actor(poly, color)
            actor.GetProperty().LightingOff()
            self.axes_actor.AddPart(actor)
            self._axis_parts.append((name + ' axis', actor))
            caption = vtkCaptionActor2D()
            caption.SetCaption(name)
            endpoint = [0.,0.,0.]
            endpoint[i] = axis_length
            caption.SetAttachmentPoint(*endpoint)
            caption.SetPosition(4, 2)
            caption.BorderOff()
            caption.LeaderOff()
            caption.GetTextActor().SetTextScaleModeToNone()
            style = caption.GetCaptionTextProperty()
            style.SetColor(*color)
            style.BoldOn()
            style.ItalicOff()
            style.ShadowOff()
            style.SetFontFamilyToArial()
            style.SetFontSize(17)
            caption.SetPickable(False)
            self.renderer.AddActor(caption)
            self._axis_captions.append(caption)
        sphere = vtkSphereSource()
        sphere.SetOutputPointsPrecision(1)
        sphere.SetRadius(min(length, *self.axis_lengths) * .009)
        sphere.SetThetaResolution(16)
        sphere.SetPhiResolution(12)
        sphere.Update()
        origin = self._actor(sphere.GetOutput(), (.05,.07,.12))
        self.axes_actor.AddPart(origin)
        self._axis_parts.append(('Coordinate origin', origin))
        self.axes_actor.SetPickable(False)
        self.renderer.AddActor(self.axes_actor)
        self._frame_bounds = self._geometry_bounds
        if self._geometry_bounds is not None:
            box = np.asarray(self._geometry_bounds).reshape(3,2)
            distance = np.maximum(0, np.maximum(box[:,0], -box[:,1]))
            # Do not let a far-away world origin shrink a translated object.
            if distance.max() <= length:
                axes_box = np.asarray(self.axes_actor.GetBounds()).reshape(3,2)
                self._frame_bounds = tuple(np.stack((np.minimum(box[:,0],axes_box[:,0]),
                    np.maximum(box[:,1],axes_box[:,1])),axis=1).ravel())

    def set_axis_lengths(self, overrides):
        values = tuple(None if value is None else float(value) for value in overrides)
        if len(values) != 3 or any(value is not None and
                (not np.isfinite(value) or value <= 0) for value in values):
            raise ValueError('Axis lengths must be positive and finite.')
        if values == self.axis_overrides:
            return
        self.axis_overrides = values
        self._make_axes(self._axis_auto_length)
        # Fit without reverting the user's rotation.
        self._fit_camera()
        self._render()

    def show_geometry(self, result: GeometryResult, reset=True):
        # Validate and compact before replacing the visible scene. Unreferenced
        # points otherwise enlarge both the camera fit and the mapper's bounds.
        surface_data, line_data, all_points = [], [], []
        for surface in result.surfaces:
            vertices = np.asarray(surface.vertices, dtype=float)
            faces = np.asarray(surface.faces, dtype=np.int64)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError('曲面包含无效坐标。')
            if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
                continue
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError('曲面的三角形索引无效。')
            used = np.unique(faces)
            vertices = vertices[used]
            faces = np.searchsorted(used, faces)
            surface_data.append((surface, vertices, faces))
            all_points.append(vertices)
        for line in result.lines:
            vertices = np.asarray(line.points, dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError('曲线包含无效坐标。')
            if len(vertices) < 2:
                continue
            if line.dashed:
                used = np.array([index for start in range(0, len(vertices)-1, 3)
                                 for index in (start, start+1)], dtype=np.int64)
                vertices = vertices[used]
            line_data.append((line, vertices))
            all_points.append(vertices)
        point_vertices = None
        if result.points is not None:
            try:
                point_vertices = np.asarray(result.points, dtype=float).reshape(-1, 3)
            except (TypeError, ValueError) as exc:
                raise ValueError('标记点包含无效坐标。') from exc
            if not np.isfinite(point_vertices).all():
                raise ValueError('标记点包含无效坐标。')
            if len(point_vertices):
                all_points.append(point_vertices)
        max_extent = 1.0
        geometry_bounds = None
        if all_points:
            values = np.concatenate(all_points, axis=0)
            minimum, maximum = values.min(axis=0), values.max(axis=0)
            max_extent = float((maximum-minimum).max()) or 1.0
            # Point markers are display glyphs: size them relative to this
            # object and include that radius in the camera's clipping bounds.
            marker_margin = max_extent * .018 if point_vertices is not None and len(point_vertices) else 0.0
            geometry_bounds = tuple(value for lo, hi in zip(minimum, maximum)
                                    for value in (float(lo-marker_margin), float(hi+marker_margin)))
        for actor in self.geometry_actors:
            self.renderer.RemoveActor(actor)
        self.geometry_actors = []
        self.surface_actors = []
        self.face_appearances = []
        self.surface_guides = []
        self.current_result = result
        self._geometry_bounds = geometry_bounds
        for surface, vertices, faces in surface_data:
            points = vtkPoints()
            points.SetDataTypeToDouble()
            for p in vertices:
                points.InsertNextPoint(*p)
            cells = vtkCellArray()
            for face in faces:
                cells.InsertNextCell(3)
                for index in face:
                    cells.InsertCellPoint(int(index))
            poly = vtkPolyData()
            poly.SetPoints(points)
            poly.SetPolys(cells)
            normals = vtkPolyDataNormals()
            normals.SetInputData(poly)
            normals.SplittingOff()
            normals.ConsistencyOn()
            normals.ComputePointNormalsOn()
            normals.Update()
            actor = self._actor(normals.GetOutput(), surface.color, self.opacity)
            actor.GetProperty().SetInterpolationToPhong()
            actor.GetProperty().SetAmbient(0.38)
            actor.GetProperty().SetDiffuse(0.62)
            actor.GetProperty().SetSpecular(0.08)
            actor.GetProperty().BackfaceCullingOff()
            self.renderer.AddActor(actor)
            self.geometry_actors.append(actor)
            self.surface_actors.append(actor)
            edges = vtkFeatureEdges()
            edges.SetInputData(poly)
            edges.BoundaryEdgesOn()
            edges.FeatureEdgesOff()
            edges.NonManifoldEdgesOff()
            edges.ManifoldEdgesOff()
            edges.Update()
            edge_color = tuple(max(0.05, c * 0.62) for c in surface.color)
            edge_actor = self._actor(edges.GetOutput(), edge_color, 1.0, 1.5)
            self.renderer.AddActor(edge_actor)
            self.geometry_actors.append(edge_actor)
            self.face_appearances.append(FaceAppearance(surface.label,surface,actor,edge_actor,
                                                         tuple(surface.color),self.opacity))
            self._apply_face_appearance(self.face_appearances[-1])
        for line, vertices in line_data:
            points = vtkPoints()
            points.SetDataTypeToDouble()
            for p in vertices:
                points.InsertNextPoint(*p)
            cells = vtkCellArray()
            if line.dashed:
                for i in range(0, len(vertices)-1, 2):
                    cells.InsertNextCell(2)
                    cells.InsertCellPoint(i)
                    cells.InsertCellPoint(i+1)
            else:
                cells.InsertNextCell(len(vertices))
                for i in range(len(vertices)):
                    cells.InsertCellPoint(i)
            poly = vtkPolyData()
            poly.SetPoints(points)
            poly.SetLines(cells)
            actor = self._actor(poly, line.color, 1.0, 2.4)
            self.renderer.AddActor(actor)
            self.geometry_actors.append(actor)
            if line.surface_guide and self.face_appearances:
                self.surface_guides.append(actor)
        self._sync_surface_guides()
        if point_vertices is not None:
            for p in point_vertices:
                sphere = vtkSphereSource()
                sphere.SetOutputPointsPrecision(1)
                sphere.SetCenter(*p)
                sphere.SetRadius(max_extent * .018)
                sphere.Update()
                actor = self._actor(sphere.GetOutput(), (0.78,0.08,0.07))
                self.renderer.AddActor(actor)
                self.geometry_actors.append(actor)
        self._make_axes(max_extent * .78 if all_points else 3.0)
        if reset:
            self.reset_view()
        else:
            self._render()

    @staticmethod
    def _apply_face_appearance(face):
        shown=face.visible and face.opacity>0
        face.actor.SetVisibility(shown)
        face.edge.SetVisibility(shown)
        face.actor.GetProperty().SetOpacity(face.opacity)
        face.edge.GetProperty().SetOpacity(min(1.0,face.opacity/.62))

    def _sync_surface_guides(self):
        # Joined seam polylines may span multiple faces. When isolating one
        # face, its own edge actor remains, not the hidden faces' wire outline.
        show_all=all(face.visible and face.opacity>0 for face in self.face_appearances)
        for actor in self.surface_guides:
            actor.SetVisibility(show_all)
            actor.GetProperty().SetOpacity(min(1.0,min(f.opacity for f in self.face_appearances)/.62))

    def set_face_appearance(self, index, *, visible=None, opacity=None, color=None):
        face=self.face_appearances[index]
        if visible is not None: face.visible=bool(visible)
        if opacity is not None: face.opacity=max(0.0,min(1.0,float(opacity)))
        if color is not None:
            face.actor.GetProperty().SetColor(*color)
            face.edge.GetProperty().SetColor(*(max(.05,c*.62) for c in color))
        self._apply_face_appearance(face)
        self._sync_surface_guides()
        self._render()

    def set_opacity(self, value):
        self.opacity=max(0.0,min(1.0,float(value)))
        for face in self.face_appearances:
            face.opacity=self.opacity
            self._apply_face_appearance(face)
        self._sync_surface_guides()
        self._render()

    def reset_face_appearances(self):
        for face in self.face_appearances:
            face.visible=True
            face.opacity=self.opacity
            face.actor.GetProperty().SetColor(*face.default_color)
            face.edge.GetProperty().SetColor(*(max(.05,c*.62) for c in face.default_color))
            self._apply_face_appearance(face)
        self._sync_surface_guides()
        self._render()

    def reset_view(self):
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(7, -10, 6)
        camera.SetFocalPoint(0, 0, 0)
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        self._fit_camera()
        self._render()

    def _fit_camera(self):
        if self._frame_bounds is None:
            self.renderer.ResetCamera()
            self.renderer.ResetCameraClippingRange()
        else:
            self.renderer.ResetCamera(self._frame_bounds)
            self.renderer.ResetCameraClippingRange(self._frame_bounds)

    def _export_axes(self):
        """Export the same meshes the preview draws, without screen-space letters."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        for name, actor in self._axis_parts:
            triangulate = vtkTriangleFilter()
            triangulate.PassVertsOff()
            triangulate.PassLinesOff()
            triangulate.SetInputData(actor.GetMapper().GetInput())
            triangulate.Update()
            poly = triangulate.GetOutput()
            points = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
            faces = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3)
            yield name, points, faces.copy(), actor.GetProperty().GetColor()

    def export_glb_bytes(self, *, vivid=False):
        from .export_model import glb_bytes
        if self.current_result is None:
            raise ValueError('\u8bf7\u5148\u751f\u6210\u6a21\u578b\u3002')
        visible=((face.mesh,face.actor.GetProperty().GetColor(),face.opacity)
                 for face in self.face_appearances if face.visible and face.opacity>0)
        return glb_bytes(self.current_result,visible, axes=self._export_axes(),vivid=vivid)

    def export_png_bytes(self):
        if not self._initialized or self.current_result is None:
            raise ValueError('\u8bf7\u5148\u751f\u6210\u6a21\u578b\uff0c\u5e76\u7b49\u5f85\u4e09\u7ef4\u89c6\u56fe\u663e\u793a\u540e\u518d\u5bfc\u51fa\u3002')
        return render_window_png(self.window)

    def capture_for_verification(self, path):
        """Legacy capture used by native display checks."""
        self.window.Render()
        capture = vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.ReadFrontBufferOff()
        capture.Update()
        writer = vtkPNGWriter()
        writer.SetFileName(str(path))
        writer.SetInputConnection(capture.GetOutputPort())
        writer.Write()

    def closeEvent(self, event):
        if self._clipping_observer is not None:
            self.renderer.RemoveObserver(self._clipping_observer)
            self._clipping_observer = None
        self.vtk_widget.Finalize()
        super().closeEvent(event)
