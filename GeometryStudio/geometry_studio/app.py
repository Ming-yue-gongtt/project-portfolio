"""Native, fully local desktop application."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from PySide6 import QtCore, QtGui, QtWidgets
from PIL import Image, ImageQt
from .spec import GeometryError
from .native_view import NativeView


MANUAL_EXAMPLE = 'x^2 + y^2 <= R^2\n0 <= z <= h'
MANUAL_PARAMETERS = 'R=2; h=3'
MANUAL_INPUT_GUIDE = '手动输入：不用导入图片，也不用点「识别」\n\n1. 在第 1 栏「手动输入公式／识别原文」写下完整边界，一行一条。\n   等式 = 表示曲面；<=、>= 表示取哪一侧。画实体时，把侧面、底面、顶面或其它限制都写齐，不要只写被积函数。\n2. 如果公式含有 R、h 等参数，在「参数赋值」填具体数值；多个参数用英文分号隔开。x、y、z 是坐标，不用赋值。\n3. 点「校验公式」，检查第 2 栏和中文解释，再点「校验并重新生成三维图形」。如要改已校验或已识别的公式，可直接改第 2 栏再生成。\n\n完整示例：半径为 2、高度为 3 的实心圆柱\n  第 1 栏：\nx^2 + y^2 <= R^2\n0 <= z <= h\n\n  参数赋值：\nR=2; h=3\n\n第一行取柱面里面，第二行给出底面和顶面。把第一行的 <= 改成 =，就只画圆柱侧面。\n空间曲线示例：把球面 x^2+y^2+z^2=4 和平面 z=1 分两行输入，画的是两者的交线。\n写法：x^2 是平方，2*x 是乘法，sqrt(x) 是根号，pi 是 π。显示范围只改变预览，不能代替公式里的数学边界。\n\n截图输入'


def resource_root():
    return Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))


EXAMPLES = {
    '选择数学示例…': '',
    '直线 · 对称式': '(x-1)/2=(y+2)/3=z/(-1)',
    '直线 · 参数式': 'x=1+2*t\ny=3-t\nz=4',
    '直线 · 两平面一般式': 'x+y+z=1\nx-y=0',
    '平面 · 一般式': 'x+2*y+3*z=6',
    '平面 · 点和法向量': '(x-1,y-2,z-3)·(2,-1,4)=0',
    '平面 · 截距式': 'x/2+y/3+z/4=1',
    '球面 · 二次曲面': 'x^2+y^2+z^2=4',
    '椭球面': 'x^2/9+y^2/4+z^2=1',
    '旋转曲面 · 圆锥面': 'x^2+y^2=z^2\nz>=0',
    '柱面 · 倾斜圆柱面': '(x-z)^2/2+y^2=1',
    '曲面的一部分 · 不含端盖': 'x^2+y^2=2*z\n2<=z<=8',
    '曲面 · 双曲抛物面': 'z=x^2-y^2',
    '旋转定义 · 绕 Z 轴': '绕z轴旋转:r^2=h\n0<=h<=2',
    '旋转定义 · 任意轴': '绕轴[(1,0,0),(1,1,0)]旋转:r^2=h\n0<=h<=2',
    '封闭实体 · 有限圆柱': 'x^2+y^2<=1\n0<=z<=3',
    '封闭实体 · 半球': 'x^2+y^2+z^2<=4\nz>=0',
    '封闭实体 · 抛物面与两个端盖': 'x^2+y^2<=2*z\n2<=z<=8',
    '函数边界实体 · 鞍形顶面': '0<=x<=1\n0<=y<=1\n0<=z<=x*y',
    '函数边界实体 · 根号柱面与斜平面（例4）': 'pi/4<=x<=pi/2\n0<=y<=sqrt(x)\n0<=z<=pi/2-x',
}

EXAMPLE_NOTES = {
    '直线 · 对称式':'画一条空间直线。三个比值表示同一参数；分母是方向分量。直线本身无限延伸。',
    '直线 · 参数式':'用同一个 t 给出 x、y、z。不写 t 范围就是无限直线；加 0<=t<=1 可得到有限线段。',
    '直线 · 两平面一般式':'画两个平面的交线。两个方程同时成立，而不是画两张独立平面。',
    '平面 · 一般式':'画二维平面。系数 (1,2,3) 是一个法向量；窗口边缘只是显示裁剪。',
    '平面 · 点和法向量':'平面经过点 (1,2,3)，法向量为 (2,-1,4)。点积等于零表示平面内的方向与法向量垂直。',
    '平面 · 截距式':'平面分别交 X、Y、Z 轴于 2、3、4。三个截距应是明确的非零数。',
    '球面 · 二次曲面':'只画半径 2 的球壳（等式 =），不表示球体内部。若要球体，请改为 <=。',
    '椭球面':'画沿三个坐标方向半轴长分别为 3、2、1 的椭球壳。它也是二次曲面。',
    '旋转曲面 · 圆锥面':'画圆锥侧面 z>=0 的部分；等式只描述侧面，没有圆盘端盖。',
    '柱面 · 倾斜圆柱面':'沿方向 (1,0,1) 无限延伸的圆柱面。垂直于轴的截面为半径 1 的圆；分母 2 用于补偿坐标倾斜。显示范围截断它，不会添加实际端盖。',
    '封闭实体 · 有限圆柱':'不等式给出圆柱内部，0<=z<=3 给出真实底面和顶面，因此应显示两个圆盘端盖。',
    '封闭实体 · 半球':'球体内部与 z>=0 的公共部分。除了弯曲球面，还包含 z=0 上的圆盘底面。',
    '封闭实体 · 抛物面与两个端盖':'对应本次题图：抛物面内部、z=2 底面、z=8 顶面共同围成立体。底半径 2、顶半径 4。',
    '函数边界实体 · 鞍形顶面':'对应曲面 z=xy 与 x=0、y=0、z=0、x=1、y=1 围成的区域。x、y 均在 0 到 1 之间，z 从底面 0 到曲面 xy。坐标轴处的侧面退化为边，不应添加零面积面。',
    '函数边界实体 · 根号柱面与斜平面（例4）':'对应例4：由 y=0、z=0、y=√x、x+z=π/2 围成，且介于 x=π/4 与 x=π/2 之间。先取 π/4≤x≤π/2；每个 x 处，y 从 0 到 √x，z 从 0 到 π/2−x。这是柱面与斜平面围成的实体，不是旋转体。x=π/2 处高度为零，右端退化成一条边；其余五片真实边界共同闭合。题中的 y·sin(x)/x 是被积函数，不参与几何边界。',
    '曲面的一部分 · 不含端盖':'等式 x²+y²=2z 只描述抛物侧面，2≤z≤8 限定高度。它没有实体内部或两个圆盘端盖。若要围成立体，请查看“实体 → 抛物体（上下两端盖）”。',
    '曲面 · 双曲抛物面':'画马鞍形曲面 z=x²-y²。它是曲面，不是封闭实体。',
    '旋转定义 · 绕 Z 轴':'将 r²=h 绕 Z 轴旋转，r 是到轴的距离，h 是高度。此例只画高度 0 到 2 的抛物侧面，不包含实体内部或顶面。',
    '旋转定义 · 任意轴':'轴经过 (1,0,0)，方向为 (1,1,0)。r 是到轴的距离，h 是从轴点沿轴正方向的距离；画 0≤h≤2 的抛物侧面，不填成实体。',
}

# Each nonempty EXAMPLES entry appears exactly once. These are navigation
# groups for example discovery, never hints used to classify a user's input.
EXAMPLE_GROUPS = (
    ('直线', (
        ('对称式（无限直线）', '直线 · 对称式'),
        ('参数式（无限直线）', '直线 · 参数式'),
        ('一般式（两平面的交线）', '直线 · 两平面一般式'),
    )),
    ('平面', (
        ('一般式', '平面 · 一般式'),
        ('点法式（点＋法向量）', '平面 · 点和法向量'),
        ('截距式', '平面 · 截距式'),
    )),
    ('曲面', (
        ('二次曲面', (
            ('球面（球壳）', '球面 · 二次曲面'),
            ('椭球面', '椭球面'),
            ('圆锥侧面（上半支）', '旋转曲面 · 圆锥面'),
            ('抛物侧面（有限高度，无端盖）', '曲面的一部分 · 不含端盖'),
            ('双曲抛物面（马鞍面）', '曲面 · 双曲抛物面'),
        )),
        ('柱面', (
            ('倾斜圆柱面（无限延伸）', '柱面 · 倾斜圆柱面'),
        )),
        ('旋转曲面', (
            ('绕 Z 轴旋转（给出半径与高度）', '旋转定义 · 绕 Z 轴'),
            ('绕任意轴旋转（给出轴点与方向）', '旋转定义 · 任意轴'),
        )),
    )),
    ('实体', (
        ('有限圆柱体（含顶底）', '封闭实体 · 有限圆柱'),
        ('半球体（含底面）', '封闭实体 · 半球'),
        ('抛物体（上下两端盖）', '封闭实体 · 抛物面与两个端盖'),
        ('函数边界实体', (
            ('鞍形顶面（z=xy）', '函数边界实体 · 鞍形顶面'),
            ('根号柱面与斜平面（例4）', '函数边界实体 · 根号柱面与斜平面（例4）'),
        )),
    )),
)

EXAMPLE_GROUP_NOTES = {
    '直线': '直线的三种常见表示放在一起：对称式、参数式、两平面联立的一般式。选择下面的具体示例查看公式。',
    '平面': '平面的常见表示放在一起：一般式、点法式、截距式。它们都描述二维平面，不表示实体内部。',
    '曲面': '按示例的主要写法分组。二次曲面、柱面和旋转曲面的数学属性可能重叠；每条示例只出现一次，方便查找。曲面等式不会自动填成实体。',
    '二次曲面': '常见二次曲面集中在这里，包括球面、椭球面、圆锥面和抛物面。部分也具有旋转对称性；此处使用普通方程写法。',
    '柱面': '柱面的母线沿固定方向延伸。这里演示倾斜的圆柱面；显示范围裁剪不会变成真实端盖。',
    '旋转曲面': '这里演示明确输入旋转轴、轴距 r 和沿轴距离 h 的写法。同一曲面也可能属于二次曲面，示例不会重复列出。',
    '实体': '实体使用不等式表示内部。有限高度及平面约束形成真实顶底面，与只画侧面的曲面示例分开放置。',
    '函数边界实体': '适用于变量上限由函数给出的实体，不要求旋转对称。将题干边界写成坐标范围，再给出每个坐标的上下限；这里集中放置 z=xy 的鞍形区域和例4的根号柱面、斜平面区域。示例不计算三重积分，被积函数不决定模型。',
}


class Task(QtCore.QObject):
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    done = QtCore.Signal()

    def __init__(self, function):
        super().__init__()
        self.function = function

    @QtCore.Slot()
    def run(self):
        try:
            self.finished.emit(self.function())
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        finally:
            self.done.emit()


class CompactDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Keep double precision while allowing compact scientific input/output."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Qt otherwise rounds the stored value to its displayed decimal count.
        # Formatting is overridden, so this does not create long zero strings.
        self.setDecimals(100)
        self.setKeyboardTracking(False)
        self.valueChanged.connect(lambda value:self.setToolTip(self.textFromValue(value)))

    def textFromValue(self, value):
        text = repr(float(value))
        return text[:-2] if text.endswith('.0') else text

    def valueFromText(self, text):
        import math
        try:
            value = float(text.strip())
        except ValueError:
            return self.value()
        return value if math.isfinite(value) else self.value()

    def validate(self, text, position):
        import math
        import re
        value = text.strip()
        intermediate = QtGui.QValidator.State.Intermediate
        if value in {'', '+', '-', '.', '+.', '-.'}:
            return intermediate, text, position
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d*)?', value):
            return QtGui.QValidator.State.Invalid, text, position
        try:
            number = float(value)
        except ValueError:
            return intermediate, text, position
        if not math.isfinite(number):
            return QtGui.QValidator.State.Invalid, text, position
        state = (QtGui.QValidator.State.Acceptable if self.minimum() <= number <= self.maximum()
                 else intermediate)
        return state, text, position


class ImagePreview(QtWidgets.QLabel):
    selectionChanged = QtCore.Signal(object)
    fileDropped = QtCore.Signal(str)
    bitmapDropped = QtCore.Signal(object)
    dropRejected = QtCore.Signal(str)

    def __init__(self):
        super().__init__('\u5c06\u56fe\u7247\u6216 PDF \u62d6\u5230\u8fd9\u91cc')
        self.setAcceptDrops(True)
        self.setWordWrap(True)
        self.setToolTip('\u62d6\u5165\u56fe\u7247\u5373\u53ef\u8f7d\u5165\uff0c\u52a0\u8f7d\u540e\u4ecd\u53ef\u62d6\u62fd\u6846\u9009\u516c\u5f0f\u3002')
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(130)
        self.setMaximumHeight(220)
        self._drop_active=None
        self._highlight_drop(False)
        self.original_image = None
        self.display_rect = QtCore.QRect()
        self.start = None
        self.selection = None
        self.rubber = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Shape.Rectangle, self)

    def _highlight_drop(self, active):
        if self._drop_active==active:
            return
        self._drop_active=active
        self.setStyleSheet(
            'background:#e7f1ff;border:2px dashed #2b71c6;border-radius:8px;color:#225895;'
            if active else 'background:#f5f8fc;border:1px solid #dce5ef;border-radius:8px;color:#778397;')

    @staticmethod
    def _local_image_path(url):
        from .document_input import IMAGE_EXTENSIONS
        if not url.isLocalFile() or url.host():
            return None
        filename=url.toLocalFile()
        if not filename or filename.startswith(('//','\\\\')):
            return None
        return filename if Path(filename).suffix.lower() in IMAGE_EXTENSIONS|{'.pdf'} else None

    def _can_drop(self,event):
        if not event.possibleActions() & QtCore.Qt.DropAction.CopyAction:
            return False
        data=event.mimeData()
        return data.hasImage() or any(self._local_image_path(u) for u in data.urls())

    def _drag_hover(self,event):
        ok=self._can_drop(event)
        self._highlight_drop(ok)
        if ok:
            event.setDropAction(QtCore.Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragEnterEvent(self,event):
        self._drag_hover(event)

    def dragMoveEvent(self,event):
        self._drag_hover(event)

    def dragLeaveEvent(self,event):
        self._highlight_drop(False)
        event.accept()

    def dropEvent(self,event):
        self._highlight_drop(False)
        if not self._can_drop(event):
            event.ignore()
            return
        data=event.mimeData()
        urls=data.urls()
        paths=[p for u in urls if (p:=self._local_image_path(u))]
        event.setDropAction(QtCore.Qt.DropAction.CopyAction)
        event.accept()
        if paths:
            if len(urls)!=1:
                self.dropRejected.emit('\u4e00\u6b21\u53ea\u80fd\u62d6\u5165\u4e00\u5f20\u56fe\u7247\u6216\u4e00\u4efd PDF\u3002')
                return
            self.fileDropped.emit(paths[0])
        elif data.hasImage():
            image=data.imageData()
            if isinstance(image,QtGui.QPixmap):
                image=image.toImage()
            if isinstance(image,QtGui.QImage) and not image.isNull():
                self.bitmapDropped.emit(image.copy())
            else:
                self.dropRejected.emit('\u65e0\u6cd5\u8bfb\u53d6\u62d6\u5165\u7684\u56fe\u50cf\uff0c\u8bf7\u62d6\u5165\u672c\u5730\u56fe\u7247\u6587\u4ef6\u3002')

    def set_image(self, image):
        self.original_image = image.convert('RGB')
        self.selection = None
        self.rubber.hide()
        self.refresh()

    def refresh(self):
        if self.original_image is None:
            return
        qimage = ImageQt.ImageQt(self.original_image)
        pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
            max(self.width()-8,1),max(self.height()-8,1),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap)
        self.display_rect = QtCore.QRect((self.width()-pixmap.width())//2,
            (self.height()-pixmap.height())//2,pixmap.width(),pixmap.height())
        if self.selection is not None and self.start is None:
            left, top, right, bottom = self.selection
            sx = self.display_rect.width()/self.original_image.width
            sy = self.display_rect.height()/self.original_image.height
            rect = QtCore.QRect(self.display_rect.left()+round(left*sx),
                self.display_rect.top()+round(top*sy), round((right-left)*sx), round((bottom-top)*sy))
            self.rubber.setGeometry(rect.intersected(self.display_rect))
            self.rubber.show()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def mousePressEvent(self, event):
        if self.original_image and self.display_rect.contains(event.position().toPoint()):
            self.start = event.position().toPoint()
            self.rubber.setGeometry(QtCore.QRect(self.start,QtCore.QSize()))
            self.rubber.show()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.rubber.setGeometry(QtCore.QRect(self.start,event.position().toPoint()).normalized().intersected(self.display_rect))

    def mouseReleaseEvent(self, event):
        if self.start is None:
            return
        self.start = None
        rect = self.rubber.geometry().intersected(self.display_rect)
        if rect.width()<8 or rect.height()<8:
            self.rubber.hide()
            self.selection=None
        else:
            sx=self.original_image.width/self.display_rect.width()
            sy=self.original_image.height/self.display_rect.height()
            self.selection=(max(0, int((rect.left()-self.display_rect.left())*sx)),
                max(0, int((rect.top()-self.display_rect.top())*sy)),
                min(self.original_image.width, int((rect.right()+1-self.display_rect.left())*sx)),
                min(self.original_image.height, int((rect.bottom()+1-self.display_rect.top())*sy)))
        self.selectionChanged.emit(self.selection)

    def selected_image(self):
        if self.original_image is None:
            return None
        return self.original_image.crop(self.selection) if self.selection else self.original_image.copy()


def centered_window_rect(area, frame_margins, preferred=(1460,960)):
    """Return the client rectangle from the target screen's logical work area."""
    dx=frame_margins.left()+frame_margins.right()
    dy=frame_margins.top()+frame_margins.bottom()
    gap_x=8 if area.width()>440 else 0
    gap_y=8 if area.height()>400 else 0
    width=max(1,min(preferred[0],area.width()-dx-2*gap_x))
    height=max(1,min(preferred[1],area.height()-dy-2*gap_y))
    x=area.x()+(area.width()-width-dx)//2+frame_margins.left()
    y=area.y()+(area.height()-height-dy)//2+frame_margins.top()
    return QtCore.QRect(x,y,width,height)


def parser_for_review(explicit_review,strict,preview):
    return strict if explicit_review else preview


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('几何识别与建模 · 离线原生版')
        self.resize(1460,960)
        self.setMinimumSize(350,300)
        self._tasks=[]
        self._task_callback=None
        self._recognizer=None
        self._cancel_event=threading.Event()
        self.current_spec=None
        self.current_document=None
        self.current_path=None
        self.last_result=None
        self._input_origin='raw'
        self._parse_snapshot=None
        self._preview_values={}
        self._prefilled_values={}
        self._applying_view_bounds=False
        self._build_ui()
        self._set_status('就绪：输入公式，或导入图片／PDF。所有计算在本机完成。')

    def show_fitted(self):
        """Start maximized; keep a fitting, centered rectangle for Restore."""
        screen=QtGui.QGuiApplication.screenAt(QtGui.QCursor.pos()) or QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            self.winId()
            handle=self.windowHandle()
            if handle is not None and handle.screen()!=screen:
                handle.setScreen(screen)
            margins=handle.frameMargins() if handle is not None else QtCore.QMargins()
            if margins.isNull():
                margins=QtCore.QMargins(8,31,8,8)
            area=screen.availableGeometry()
            self.setMinimumSize(min(350,max(1,area.width()-margins.left()-margins.right())),
                                min(300,max(1,area.height()-margins.top()-margins.bottom())))
            self.setGeometry(centered_window_rect(area,margins))
        # Let Windows handle the real monitor work area, invisible resize
        # borders, and the DPI transition. No post-show timer moves the frame.
        self.showMaximized()

    def _apply_panel_layout(self,width):
        if not hasattr(self,'panel_tabs'):
            return
        compact=width<930
        self.panel_tabs.setVisible(compact)
        self.header_subtitle.setVisible(width>=720)
        self.left_card.setMinimumWidth(0 if compact else 396)
        self.right_card.setMinimumWidth(0 if compact else 420)
        self.left_card.setVisible(not compact or self.panel_tabs.currentIndex()==0)
        self.right_card.setVisible(not compact or self.panel_tabs.currentIndex()==1)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._apply_panel_layout(event.size().width())
        self._apply_panel_density(event.size().height())

    def _apply_panel_density(self,height):
        if not hasattr(self,'explanation'):
            return
        dense=height<790
        self.preview.setMinimumHeight(82 if dense else 110)
        self.raw_edit.setMinimumHeight(68 if dense else 90)
        self.raw_edit.setMaximumHeight(78 if dense else 114)
        self.normalized_edit.setMinimumHeight(64 if dense else 81)
        self.normalized_edit.setMaximumHeight(72 if dense else 96)
        self.explanation.setMinimumHeight(60)
        self.explanation.setMaximumHeight(144)
        # Leave enough room for the view while avoiding a separate scroll
        # for the range controls at ordinary desktop heights.
        self.right_scroll.setMaximumHeight(354 if dense else 410)
        self.right_scroll.setMinimumHeight(330 if height>=780 else (298 if height>=680 else 96))

    def _build_ui(self):
        center=QtWidgets.QWidget()
        outer=QtWidgets.QVBoxLayout(center)
        outer.setContentsMargins(18,14,18,12)
        outer.setSpacing(10)
        header=QtWidgets.QHBoxLayout()
        header.setSpacing(12)
        title=QtWidgets.QLabel('几何识别与建模')
        title.setObjectName('appTitle')
        header.addWidget(title)
        subtitle=QtWidgets.QLabel('完全离线  ·  原生三维  ·  识别结果可校正')
        subtitle.setObjectName('subtitle')
        self.header_subtitle=subtitle
        header.addStretch(); header.addWidget(subtitle)
        help_button=QtWidgets.QPushButton('手动输入帮助')
        self.help_button=help_button
        help_button.setObjectName('manualHelpButton')
        help_button.clicked.connect(self.show_input_help)
        header.addWidget(help_button)
        outer.addLayout(header)
        self.panel_tabs=QtWidgets.QTabBar()
        self.panel_tabs.setExpanding(True)
        self.panel_tabs.addTab('输入与识别')
        self.panel_tabs.addTab('三维视图')
        self.panel_tabs.currentChanged.connect(lambda _index:self._apply_panel_layout(self.width()))
        outer.addWidget(self.panel_tabs)
        splitter=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        self.main_splitter=splitter
        left_card=QtWidgets.QFrame()
        left_card.setObjectName('leftCard')
        left_card.setMinimumWidth(0)
        self.left_card=left_card
        left_shell=QtWidgets.QVBoxLayout(left_card)
        left_shell.setContentsMargins(13,10,13,12)
        left_shell.setSpacing(7)
        input_header=QtWidgets.QLabel('输入与识别')
        input_header.setObjectName('inputTitle')
        input_header.setFixedHeight(36)
        input_header.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft|QtCore.Qt.AlignmentFlag.AlignVCenter)
        left_shell.addWidget(input_header)
        self.input_scroll=QtWidgets.QScrollArea()
        self.input_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.input_scroll.setWidgetResizable(True)
        self.input_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.input_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_shell.addWidget(self.input_scroll,1)
        left=QtWidgets.QWidget()
        self.input_scroll.setWidget(left)
        left_layout=QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0,0,0,0)
        left_layout.setSpacing(7)
        load_row=QtWidgets.QHBoxLayout()
        self.open_shortcut=QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Open,self)
        self.open_shortcut.activated.connect(self.import_document)
        self.page_shortcuts=[]
        for key,step in (('Ctrl+PgUp',-1),('Ctrl+PgDown',1)):
            shortcut=QtGui.QShortcut(QtGui.QKeySequence(key),self)
            shortcut.activated.connect(lambda step=step:self._step_page(step))
            self.page_shortcuts.append(shortcut)
        self.clipboard_button=QtWidgets.QPushButton('粘贴截图／文字')
        self.clipboard_button.clicked.connect(self.paste_input)
        load_row.addWidget(self.clipboard_button,1)
        load_row.setSpacing(7)
        self.clipboard_button.setFixedHeight(36)
        left_layout.addLayout(load_row)
        self.preview=ImagePreview()
        self.preview.fileDropped.connect(self.load_document)
        self.preview.bitmapDropped.connect(self._load_bitmap)
        self.preview.dropRejected.connect(lambda msg:self._set_status(msg,True))
        left_layout.addWidget(self.preview)
        ai_row=QtWidgets.QHBoxLayout()
        self.mode_combo=QtWidgets.QComboBox()
        self.mode_combo.addItem('整题截图（提取几何条件）','ocr')
        self.mode_combo.addItem('仅文字转录','text')
        self.mode_combo.addItem('仅公式（已框选公式）','formula')
        self.recognize_button=QtWidgets.QPushButton('识别')
        self.recognize_button.clicked.connect(self.recognize_image)
        self.cancel_button=QtWidgets.QPushButton('取消'); self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_task)
        ai_row.setSpacing(7)
        self.mode_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mode_combo.setMinimumContentsLength(14)
        for widget in (self.mode_combo,self.recognize_button,self.cancel_button):
            widget.setFixedHeight(36)
        self.recognize_button.setObjectName('recognizeButton')
        self.recognize_button.setFixedWidth(67)
        self.cancel_button.setFixedWidth(67)
        ai_row.addWidget(self.mode_combo,1)
        ai_row.addWidget(self.recognize_button)
        ai_row.addWidget(self.cancel_button)
        left_layout.addLayout(ai_row)
        left_layout.addWidget(QtWidgets.QLabel('1  手动输入公式／识别原文'))
        self.raw_edit=QtWidgets.QPlainTextEdit()
        self.raw_edit.setPlaceholderText('手动输入：一行一条边界。例如：\n'+MANUAL_EXAMPLE+'\n参数赋值填：'+MANUAL_PARAMETERS)
        self.raw_edit.setMinimumHeight(110); left_layout.addWidget(self.raw_edit,2)
        parse_row=QtWidgets.QHBoxLayout()
        self.parse_button=QtWidgets.QPushButton('校验公式')
        self.parse_button.clicked.connect(self.parse_original)
        self.parse_button.setFixedHeight(36)
        self.convert_text_button=QtWidgets.QPushButton('重新转换题干')
        self.convert_text_button.setToolTip('重新读取上方可编辑的题干，不需要再识别图片。')
        self.convert_text_button.setFixedHeight(36)
        self.convert_text_button.clicked.connect(self.convert_question_text)
        parse_row.addWidget(self.convert_text_button)
        self.parts_button=QtWidgets.QPushButton('选小问或对象')
        self.parts_button.setToolTip('每次只载入一组公式，不把不同题目或几何对象的条件拼在一起。')
        self.parts_button.clicked.connect(self._choose_question_part)
        self.parts_button.hide()
        self._question_parts=()
        parse_row.addWidget(self.parts_button)
        self.review_button=QtWidgets.QPushButton('选候选或补条件')
        self.review_button.setFixedHeight(36)
        self.review_button.setToolTip('只能逐项载入，不自动选边、填参数或生成。')
        self.review_button.clicked.connect(self._choose_geometry_review)
        self.review_button.hide()
        self._geometry_reviews=()
        self._explicit_review=False
        parse_row.addWidget(self.review_button)
        parse_row.addStretch()
        parse_row.addWidget(self.parse_button)
        left_layout.addLayout(parse_row)
        left_layout.addWidget(QtWidgets.QLabel('2  规范公式（可手动修正，修改后重新生成）'))
        self.normalized_edit=QtWidgets.QPlainTextEdit()
        self.normalized_edit.setPlaceholderText('校验后的公式显示在这里。若要更正边界，直接修改这里再生成。')
        self.normalized_edit.setMinimumHeight(95); left_layout.addWidget(self.normalized_edit,2)
        self.raw_edit.textChanged.connect(self._raw_changed)
        self.normalized_edit.textChanged.connect(self._normalized_changed)
        parameters_row=QtWidgets.QHBoxLayout()
        parameters_row.addWidget(QtWidgets.QLabel('参数赋值'))
        self.parameter_edit=QtWidgets.QLineEdit(); self.parameter_edit.setPlaceholderText('例如 a=2; b=3（未赋值参数会提示）')
        self.parameter_edit.textEdited.connect(self._parameter_changed)
        parameters_row.addWidget(self.parameter_edit)
        left_layout.addLayout(parameters_row)
        self.parameter_hint=QtWidgets.QLabel()
        self.parameter_hint.setWordWrap(True)
        self.parameter_hint.setObjectName('notice')
        self.parameter_hint.hide()
        left_layout.addWidget(self.parameter_hint)
        self.explanation_toggle=QtWidgets.QToolButton()
        self.explanation_toggle.setText('中文几何解释')
        self.explanation_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.explanation_toggle.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        self.explanation_toggle.setCheckable(True)
        left_layout.addWidget(self.explanation_toggle,0,QtCore.Qt.AlignmentFlag.AlignLeft)
        self.explanation=QtWidgets.QTextBrowser()
        self.explanation.setOpenExternalLinks(False)
        self.explanation.hide()
        left_layout.addWidget(self.explanation)
        def toggle_explanation(expanded):
            self.explanation_toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded
                                                    else QtCore.Qt.ArrowType.RightArrow)
            self.explanation.setVisible(expanded)
            if expanded:
                QtCore.QTimer.singleShot(0,lambda: self.input_scroll.verticalScrollBar().triggerAction(QtWidgets.QAbstractSlider.SliderAction.SliderToMaximum)
                                          if self.explanation.isVisible() else None)
        self.explanation_toggle.toggled.connect(toggle_explanation)
        self.generate_button=QtWidgets.QPushButton('校验并重新生成三维图形')
        self.generate_button.setObjectName('primaryButton')
        self.generate_button.clicked.connect(self.generate_geometry)
        left_shell.addWidget(self.generate_button)
        right=QtWidgets.QFrame()
        right.setObjectName('rightCard')
        right.setMinimumWidth(0)
        self.right_card=right
        right_layout=QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(13,10,13,12)
        right_layout.setSpacing(7)
        right_bar=QtWidgets.QWidget()
        right_bar.setFixedHeight(36)
        view_header=QtWidgets.QHBoxLayout(right_bar)
        view_header.setContentsMargins(0,0,0,0)
        view_header.setSpacing(7)
        self.object_label=QtWidgets.QLabel('三维视图'); self.object_label.setObjectName('sectionTitle')
        self.object_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)
        view_header.addWidget(self.object_label,1)
        reset_button=QtWidgets.QPushButton('复位视角'); reset_button.clicked.connect(lambda:self.view.reset_view())
        reset_button.setFixedHeight(34)
        self.export_png_button=QtWidgets.QPushButton('\u5bfc\u51fa PNG')
        self.export_glb_button=QtWidgets.QPushButton('\u5bfc\u51fa GLB')
        self.export_png_button.setToolTip('\u4fdd\u5b58\u4e09\u7ef4\u89c6\u56fe\u5f53\u524d\u89c6\u89d2\u7684\u56fe\u7247\uff08\u542b\u5750\u6807\u8f74\uff09')
        self.export_glb_button.setToolTip('\u4fdd\u5b58\u5f53\u524d\u53ef\u89c1\u7684\u6a21\u578b\uff08\u5305\u542b\u5750\u6807\u8f74\uff0c\u4e0d\u542b\u9690\u85cf\u7684\u9762\uff09')
        for ext,button in (('png',self.export_png_button),('glb',self.export_glb_button)):
            button.setEnabled(False)
            button.setFixedHeight(34)
            button.clicked.connect(lambda checked=False,kind=ext:self.export_current(kind))
            view_header.addWidget(button)
        view_header.addWidget(reset_button)
        right_layout.addWidget(right_bar)
        self.view=NativeView()
        self.view.setMinimumHeight(145)
        right_layout.addWidget(self.view,1)
        self.right_scroll=QtWidgets.QScrollArea()
        self.right_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setMinimumHeight(96)
        self.right_scroll.setMaximumHeight(410)
        self.right_scroll.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,QtWidgets.QSizePolicy.Policy.Preferred)
        right_layout.addWidget(self.right_scroll)
        right_body=QtWidgets.QWidget()
        self.right_scroll.setWidget(right_body)
        right_layout=QtWidgets.QVBoxLayout(right_body)
        right_layout.setContentsMargins(0,0,2,0)
        right_layout.setSpacing(8)
        controls=QtWidgets.QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(QtWidgets.QLabel('整体不透明度'))
        opacity=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); opacity.setRange(15,100); opacity.setValue(62)
        self.global_opacity=opacity
        opacity.setToolTip('移动会统一调整各面，不恢复隐藏的面。')
        opacity.valueChanged.connect(self._set_all_face_opacity)
        opacity.setMaximumWidth(140); controls.addWidget(opacity)
        self.axis_settings_button=QtWidgets.QPushButton('坐标轴设置')
        self.axis_settings_button.setToolTip('分别调整 X、Y、Z 轴长度，预览与 GLB 同步。')
        self.axis_settings_button.clicked.connect(self.show_axis_settings)
        controls.addWidget(self.axis_settings_button)
        self.glb_vivid=QtWidgets.QCheckBox('GLB 鲜艳色')
        self.glb_vivid.setChecked(True)
        self.glb_vivid.setToolTip('提高 GLB 模型颜色的饱和度，不改变透明度、预览和坐标轴。')
        controls.addWidget(self.glb_vivid)
        controls.addStretch()
        mouse_help=QtWidgets.QLabel('左键旋转 · 滚轮缩放 · 中键平移')
        mouse_help.setObjectName('mouseHelp')
        mouse_help.setWordWrap(True)
        mouse_help.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight|QtCore.Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(mouse_help)
        right_layout.addLayout(controls)
        self._create_face_controls(controls, right_layout)
        bounds_box=QtWidgets.QFrame()
        bounds_box.setObjectName('boundsCard')
        self.bounds_card=bounds_box
        bounds_shell=QtWidgets.QVBoxLayout(bounds_box)
        bounds_shell.setContentsMargins(10,8,10,8)
        bounds_shell.setSpacing(5)
        settings_row=QtWidgets.QHBoxLayout()
        heading=QtWidgets.QLabel('显示范围')
        heading.setObjectName('boundsHeading')
        settings_row.addWidget(heading)
        settings_row.addStretch()
        settings_row.addWidget(QtWidgets.QLabel('精度'))
        self.quality=QtWidgets.QComboBox()
        for label,value in [('快速',40),('标准',64),('精细',96)]: self.quality.addItem(label,value)
        self.quality.setCurrentIndex(1)
        self.quality.setMinimumWidth(78)
        settings_row.addWidget(self.quality)
        bounds_shell.addLayout(settings_row)
        hint=QtWidgets.QLabel('只裁剪预览，不会补成几何边界。')
        hint.setObjectName('boundsHint')
        hint.setWordWrap(True)
        bounds_shell.addWidget(hint)
        bounds_layout=QtWidgets.QGridLayout()
        self.bounds_grid=bounds_layout
        bounds_layout.setHorizontalSpacing(8)
        bounds_layout.setVerticalSpacing(4)
        for column,caption in enumerate(('坐标轴','下限','上限')):
            label=QtWidgets.QLabel(caption)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            bounds_layout.addWidget(label,0,column)
        self.bound_edits=[]
        for row,axis in enumerate('XYZ',1):
            axis_caption=QtWidgets.QLabel(axis)
            axis_caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            bounds_layout.addWidget(axis_caption,row,0)
            for column,initial,direction in ((1,-5,'下限'),(2,5,'上限')):
                spin=CompactDoubleSpinBox()
                spin.setObjectName('rangeValue')
                spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
                spin.setKeyboardTracking(False)
                spin.setRange(-100000,100000)
                spin.setValue(initial)
                spin.setMinimumWidth(75)
                spin.setFixedHeight(32)
                spin.setAccessibleName(axis+' '+direction)
                spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                spin.setToolTip('\u70b9\u51fb\u6570\u503c\u76f4\u63a5\u8f93\u5165\uff0c\u56de\u8f66\u786e\u8ba4\u3002')
                spin.valueChanged.connect(self._manual_view_bound_changed)
                bounds_layout.addWidget(spin,row,column)
                self.bound_edits.append(spin)
        bounds_layout.setColumnStretch(1,1)
        bounds_layout.setColumnStretch(2,1)
        bounds_shell.addLayout(bounds_layout)
        right_layout.addWidget(bounds_box)
        self.auto_view_checkbox=QtWidgets.QCheckBox('自动适配有界对象')
        self.auto_view_checkbox.setToolTip('按数学边界调整显示范围；手动修改范围时关闭。')
        self.auto_view_checkbox.setChecked(True)
        right_layout.addWidget(self.auto_view_checkbox)
        self.notice=QtWidgets.QLabel('白底坐标系：X 红色、Y 绿色、Z 蓝色。识别结果须经数学解析后生成。')
        self.notice.setWordWrap(True); self.notice.setObjectName('notice')
        right_layout.addWidget(self.notice)
        splitter.addWidget(left_card); splitter.addWidget(right)
        splitter.setStretchFactor(0,1); splitter.setStretchFactor(1,2)
        splitter.setSizes([480,920])
        outer.addWidget(splitter,1)
        self.progress=QtWidgets.QProgressBar(); self.progress.setRange(0,0); self.progress.setMaximumHeight(4)
        self.progress.hide(); outer.addWidget(self.progress)
        self.status=QtWidgets.QLabel(); self.status.setWordWrap(True); outer.addWidget(self.status)
        self.setCentralWidget(center)
        self._apply_panel_layout(self.width())
        self._apply_panel_density(self.height())
        self.setStyleSheet('''
            QMainWindow,QWidget {font-family:"Microsoft YaHei UI","Microsoft YaHei",sans-serif;font-size:13px;color:#25384b;}
            QMainWindow {background:#f3f6fa;}
            QLabel#appTitle {font-size:24px;font-weight:700;color:#17324d;}
            QFrame#leftCard,QFrame#rightCard {background:#ffffff;border:1px solid #dce5ef;border-radius:10px;}
            QFrame#boundsCard {background:#f5f8fc;border:1px solid #dce5ef;border-radius:7px;}
            QLabel#boundsHeading {font-weight:700;color:#17324d;}
            QLabel#boundsHint {color:#60768a;font-size:12px;}
            QTabBar::tab {background:#e9f0f8;padding:7px 18px;}
            QTabBar::tab:selected {background:#ffffff;color:#155bab;font-weight:700;}
            QSplitter::handle {background:transparent;}
            QSplitter::handle:hover {background:#e0ebf5;}
            QLabel#subtitle,QLabel#mouseHelp {color:#60768a;font-size:12px;}
            QLabel#sectionTitle,QLabel#inputTitle {font-size:17px;font-weight:700;color:#17324d;}
            QPushButton#recognizeButton {background:#e9f2ff;color:#1656a2;border-color:#b4cff1;font-weight:700;}
            QPushButton#recognizeButton:hover {background:#dcecff;}
            QPushButton#recognizeButton:disabled {background:#edf1f5;color:#98a7b7;border-color:#c6d5e4;}
            QPlainTextEdit,QTextBrowser,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {background:white;border:1px solid #ccd8e5;border-radius:5px;padding:6px;selection-background-color:#d4e7ff;}
            QPlainTextEdit {font-family:"Cascadia Code","Consolas","Microsoft YaHei";font-size:14px;}
            QPushButton {background:white;border:1px solid #c6d5e4;border-radius:6px;padding:8px 11px;}
            QPushButton:hover {background:#eaf3ff;border-color:#75a7df;}
            QPushButton:disabled {color:#98a7b7;background:#edf1f5;}
            QPushButton#primaryButton {background:#1769d2;color:white;font-size:15px;font-weight:600;padding:12px;}
            QPushButton#primaryButton:hover {background:#125bb7;}
            QGroupBox {border:1px solid #d8e2ec;border-radius:6px;margin-top:12px;padding-top:10px;}
            QGroupBox::title {subcontrol-origin:margin;left:10px;padding:0 5px;}
            QLabel#notice {color:#687c90;padding:7px;background:#edf3f9;border-radius:5px;}
        ''')

    def show_axis_settings(self):
        dialog=QtWidgets.QDialog(self)
        dialog.setWindowTitle('坐标轴设置')
        layout=QtWidgets.QVBoxLayout(dialog)
        hint=QtWidgets.QLabel('长度从原点量到正向箭头尖端，单位与模型相同。\n设为「自动」时随模型大小调整。设置同步用于 GLB 导出。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form=QtWidgets.QFormLayout()
        layout.addLayout(form)
        fields=[]
        for name,value in zip('XYZ', self.view.axis_overrides):
            spin=QtWidgets.QDoubleSpinBox(dialog)
            spin.setObjectName('axisLength'+name)
            spin.setDecimals(6)
            spin.setRange(0,1e9)
            spin.setSingleStep(.5)
            spin.setSpecialValueText('自动')
            spin.setValue(0 if value is None else value)
            form.addRow(name+' 轴长度',spin)
            fields.append(spin)
        buttons=QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText('应用')
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).setText('取消')
        auto=buttons.addButton('全部恢复自动',QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
        auto.setObjectName('resetAxisLengths')
        auto.clicked.connect(lambda: [field.setValue(0) for field in fields])
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.view.set_axis_lengths(tuple(field.value() or None for field in fields))
        dialog.deleteLater()

    def _set_status(self,text,error=False):
        self.status.setText(text)
        self.status.setStyleSheet('color:#b3342f;' if error else 'color:#536d85;')

    def _raw_changed(self):
        self._set_geometry_reviews()
        self._question_parts=()
        self.parts_button.hide()
        self._clear_prefilled_parameters()
        self._set_normalized_text('')
        self.explanation.clear()
        self.current_spec=None
        self._input_origin='raw'
        if self.last_result is not None:
            self.notice.setText('原始输入已修改，右侧图形尚未更新；请重新解析并生成。')

    @staticmethod
    def _parameter_text(values):
        return '; '.join(f'{name}={float(value)!r}' for name,value in values.items())

    def _show_parameter_hint(self):
        hint=('\u9884\u89c8\u503c\uff08\u4e0d\u662f\u9898\u8bbe\uff0c\u53ef\u4fee\u6539\uff09\uff1a'+self._parameter_text(self._preview_values)
              if self._preview_values else '')
        self.parameter_hint.setText(hint)
        self.parameter_hint.setVisible(bool(hint))

    def _clear_prefilled_parameters(self, preview_only=False):
        old=self._preview_values if preview_only else self._prefilled_values
        if old:
            try: current=self._parameters()
            except GeometryError: current=None
            if current is not None:
                self.parameter_edit.setText(self._parameter_text(
                    {k:v for k,v in current.items() if old.get(k)!=v}))
        self._preview_values={}
        self._prefilled_values={k:v for k,v in self._prefilled_values.items() if k not in old}
        self._show_parameter_hint()

    def _show_parameters(self,spec):
        try: before=self._parameters()
        except GeometryError: before={}
        after=spec.parameters
        defaults=spec.metadata.get('preview_parameters',{})
        self._preview_values={k:v for k,v in (self._preview_values|defaults).items() if after.get(k)==v}
        self._prefilled_values={k:v for k,v in self._prefilled_values.items() if after.get(k)==v}
        self._prefilled_values.update({k:v for k,v in after.items() if k not in before})
        self.parameter_edit.setText(self._parameter_text(after))
        self._show_parameter_hint()

    def _normalized_changed(self,*unused):
        self._clear_prefilled_parameters(preview_only=True)
        self.current_spec=None
        self.explanation.clear()
        self._input_origin='normalized'
        self.notice.setText('公式或参数已修改，右侧图形尚未更新；请校验并重新生成。')

    def _parameter_changed(self,*unused):
        try: current=self._parameters()
        except GeometryError: current={}
        self._preview_values={k:v for k,v in self._preview_values.items() if current.get(k)==v}
        self._prefilled_values={k:v for k,v in self._prefilled_values.items() if current.get(k)==v}
        self._show_parameter_hint()
        self.current_spec=None;self.explanation.clear()
        self.notice.setText('参数已修改，右侧图形尚未更新；请核对后重新生成。')
        if self.normalized_edit.toPlainText().strip():self._input_origin='normalized'

    def _manual_parsed(self,spec):
        origin,text,parameters=self._parse_snapshot
        editor=self.normalized_edit if self._input_origin=='normalized' else self.raw_edit
        try:unchanged=(origin==self._input_origin and text==editor.toPlainText().strip() and parameters==self._parameters())
        except GeometryError:unchanged=False
        if not unchanged:
            self.current_spec=None
            self._set_status('校验期间输入已改变，请核对后再次点击校验公式。',True)
            return
        self._parsed(spec,rewrite=origin!='normalized')

    def _manual_view_bound_changed(self,*unused):
        if not self._applying_view_bounds and hasattr(self,'auto_view_checkbox'):
            self.auto_view_checkbox.setChecked(False)

    def _set_normalized_text(self,text):
        self.normalized_edit.blockSignals(True)
        self.normalized_edit.setPlainText(self._editable_formula(text))
        self.normalized_edit.blockSignals(False)

    @staticmethod
    def _editable_formula(text):
        return text.replace('**','^').replace('; ','\n')

    def show_input_help(self):
        dialog=QtWidgets.QDialog(self)
        dialog.setObjectName('manualInputHelp')
        dialog.setWindowTitle('数学输入与识别说明')
        dialog.resize(760,610)
        layout=QtWidgets.QVBoxLayout(dialog)
        text=QtWidgets.QTextBrowser()
        text.setPlainText(MANUAL_INPUT_GUIDE+'''
• 标准公式可以直接输入，多个方程／约束换行书写，按联立关系处理。
• 题干、解答、插图一起截进来时，先选「整题截图（提取几何条件）」。如提取不可靠，再框选题干或单个公式。
• 原始转录会保留。检查负号、指数、不等号和参数后再解析／生成。
• 输入或识别后先人工核对。点击“校验公式”才更新规范公式和解释；点击生成才创建图形。
• “所围成的立体”与单独的曲面含义不同；有明确题意才推导实体范围，不凭图猜测。
• PDF 可选择页码；扫描页使用图像识别，文本页可直接解析提取内容。

常见形式
直线对称式：(x-1)/2=(y+2)/3=z/4
直线参数式：x=1+2t; y=3-t; z=4; 0<=t<=1
直线一般式：x+y+z=1; x-y=0
点法平面：(x-1,y-2,z-3)·(2,-1,4)=0
截距平面：x/2+y/3+z/4=1
二次曲面：x^2/9+y^2/4+z^2=1
斜柱面：(x-z)^2+y^2=1
旋转曲面：绕z轴旋转:r^2=h
任意轴旋转：绕轴[(1,0,0),(1,1,0)]旋转:r^2=h
参数曲面：x=2*cos(u)*sin(v); y=2*sin(u)*sin(v); z=2*cos(v); 0<=u<=2*pi; 0<=v<=pi
有限圆柱体：x^2+y^2<=1; 0<=z<=3
函数边界实体（例4）：pi/4<=x<=pi/2; 0<=y<=sqrt(x); 0<=z<=pi/2-x
例4可在“查看输入示例 → 实体 → 函数边界实体 → 根号柱面与斜平面（例4）”中选择。
本次题图的完整实体：x^2+y^2<=2*z; 2<=z<=8
仅抛物侧面：x^2+y^2=2*z; 2<=z<=8（没有顶底圆盘）

参数与范围
参数可写在赋值框，例如 a=2; b=3，修改后重新生成。
未给数值时，如能校验，会标明可修改的预览值，不把它当作题设；冲突值仍会报错。
新增明确公式格式（可直接粘贴）
柱坐标: 0<=r<=1; 0<=theta<=pi/2; 0<=z<=2
球坐标: 0<=rho<=2; 0<=theta<=2*pi; 0<=phi<=pi/2
原始课件例 3（柱坐标积分）：柱坐标:\\int_2^8 dz\\int_0^{2\\pi} d\\theta\\int_0^{\\sqrt{2z}} r^3 dr
也可写：柱坐标: 2<=z<=8; 0<=theta<=2*pi; 0<=r<=sqrt(2*z)
球坐标例：球坐标: 0<=phi<=pi/4; 0<=rho<=2*a*cos(phi)（参数框填 a）
迭代积分用三层明确上下限和三个微分，只按积分限建模；复合上下限写在 LaTeX 花括号内。
绕z轴旋转: 0<=r<=1; 0<=h<=2; 0<=theta<=pi/2
并集用 || 或 ∪ 分隔两个闭区域；差集写作「区域 A 差集 区域 B」，差集两侧留空格。
三参数可逆仿射实体：x=t;y=u;z=v;0<=t<=1;0<=u<=1;0<=v<=1
角度为弧度。球坐标 phi 从 +z 量起；默认 z 轴方位角从 +x 朝 +y。
显示范围只用于裁剪，不能用来定义真实端盖或参数区间。
“自动显示完整的有界对象”会依据可证明的数学边界调整显示范围；手动修改范围会关闭它。
无界直线／平面只显示范围内的部分；数值曲面有采样误差。

能力边界
本程序支持明确的数学表达，不是任意自然语言解题器。
无法可靠解析、奇异或低于采样精度的结构会提示，不自动补写条件。
模型识别可能出错；手工核对和校正后可重新生成。
''')
        layout.addWidget(text)
        actions=QtWidgets.QHBoxLayout()
        copy_example=QtWidgets.QPushButton('复制示例公式')
        copy_params=QtWidgets.QPushButton('复制示例参数')
        copy_example.clicked.connect(lambda:QtWidgets.QApplication.clipboard().setText(MANUAL_EXAMPLE))
        copy_params.clicked.connect(lambda:QtWidgets.QApplication.clipboard().setText(MANUAL_PARAMETERS))
        browse=QtWidgets.QPushButton('查看输入示例')
        browse.setObjectName('browseInputExamples')
        browse.clicked.connect(lambda:dialog.done(2))
        actions.addWidget(browse)
        actions.addWidget(copy_example)
        actions.addWidget(copy_params)
        actions.addStretch()
        close=QtWidgets.QPushButton('关闭'); close.clicked.connect(dialog.accept)
        actions.addWidget(close); layout.addLayout(actions)
        if dialog.exec()==2:
            self.show_examples()

    def _start_task(self,function,callback,description):
        if self._tasks:
            self._set_status('当前任务仍在运行，请等待完成或取消。',True); return
        thread=QtCore.QThread(self); worker=Task(function); worker.moveToThread(thread)
        thread.started.connect(worker.run)
        self._task_callback=callback
        worker.finished.connect(self._task_succeeded)
        worker.failed.connect(self._task_failed)
        worker.done.connect(thread.quit)
        worker.done.connect(worker.deleteLater)
        thread.finished.connect(lambda:self._finish_task(thread))
        self._tasks.append((thread,worker))
        self._cancel_event.clear()
        self.progress.show()
        self._set_input_enabled(False)
        self._set_status(description); thread.start()

    @QtCore.Slot(object)
    def _task_succeeded(self,result):
        if self._cancel_event.is_set():
            self._set_status('任务已取消，保留此前输入和图形。')
            return
        self._task_callback(result)

    @QtCore.Slot(str)
    def _task_failed(self,message):
        if self._cancel_event.is_set():
            self._set_status('任务已取消，保留此前输入和图形。')
        else:
            self._set_status(message,True)

    def _finish_task(self,thread):
        self._tasks=[pair for pair in self._tasks if pair[0] is not thread]
        self._task_callback=None
        thread.deleteLater(); self.progress.hide(); self.cancel_button.setEnabled(False)
        self._set_input_enabled(True)

    def _set_input_enabled(self,enabled):
        for widget in (self.parse_button,self.convert_text_button,self.parts_button,self.review_button,self.generate_button,self.recognize_button,
                       self.clipboard_button,self.help_button,self.mode_combo,self.preview,
                       self.raw_edit,self.normalized_edit,self.parameter_edit,self.quality,
                       self.auto_view_checkbox,*self.bound_edits):
            widget.setEnabled(enabled)
        self.open_shortcut.setEnabled(enabled)
        for shortcut in self.page_shortcuts: shortcut.setEnabled(enabled)

    def cancel_task(self):
        self._cancel_event.set()
        self._set_status('已请求取消；正在等待当前推理步骤结束。')

    def choose_example(self,label):
        text=EXAMPLES.get(label,'')
        if text:
            self.raw_edit.setPlainText(text)
            self._set_normalized_text('')
            self.parameter_edit.clear()
            self._set_status('示例已填入，请核对公式后点击校验或生成。')

    def show_examples(self):
        dialog=QtWidgets.QDialog(self)
        dialog.setObjectName('examplesDialog')
        dialog.setWindowTitle('输入示例：按直线、平面、曲面、实体分类')
        dialog.resize(960,680)
        layout=QtWidgets.QVBoxLayout(dialog)
        info=QtWidgets.QLabel('相同类别集中展示。先展开分类，再选具体示例查看；点击“使用此示例”才替换输入。')
        info.setWordWrap(True);layout.addWidget(info)
        split=QtWidgets.QSplitter();listing=QtWidgets.QTreeWidget();listing.setObjectName('exampleTree')
        listing.setHeaderHidden(True);listing.setIndentation(18)
        listing.setUniformRowHeights(True);listing.setMinimumWidth(310)
        listing.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        def add_items(entries,parent=None):
            for caption,value in entries:
                item=QtWidgets.QTreeWidgetItem(parent if parent is not None else listing,[caption])
                if isinstance(value,str):
                    item.setData(0,QtCore.Qt.ItemDataRole.UserRole,value)
                    item.setToolTip(0,EXAMPLE_NOTES[value])
                else:
                    font=item.font(0);font.setBold(True);item.setFont(0,font)
                    item.setForeground(0,QtGui.QColor('#17324d'))
                    item.setToolTip(0,'分类标题：展开后选择具体示例，标题不会写入公式。')
                    add_items(value,item)
                    item.setExpanded(parent is None)
        add_items(EXAMPLE_GROUPS)
        detail=QtWidgets.QTextBrowser();detail.setObjectName('exampleDetails')
        split.addWidget(listing);split.addWidget(detail);split.setSizes([365,555]);layout.addWidget(split,1)
        hint=QtWidgets.QLabel('分类仅用于查找示例。填入后请核对公式，再手动校验或生成。')
        hint.setWordWrap(True);layout.addWidget(hint)
        row=QtWidgets.QHBoxLayout();use=QtWidgets.QPushButton('使用此示例');use.setObjectName('useExample')
        use.setEnabled(False);use.setAutoDefault(False)
        close=QtWidgets.QPushButton('关闭');close.setAutoDefault(False)
        row.addStretch();row.addWidget(use);row.addWidget(close);layout.addLayout(row)
        def show_detail(item,previous=None):
            label=item.data(0,QtCore.Qt.ItemDataRole.UserRole) if item is not None else None
            is_example=bool(label in EXAMPLES and EXAMPLES[label])
            use.setEnabled(is_example)
            if not is_example:
                caption=item.text(0) if item is not None else '按类别查找示例'
                note=EXAMPLE_GROUP_NOTES.get(caption,'请选择一个具体示例查看公式和用途。')
                detail.setPlainText(caption+'\n\n'+note+'\n\n分类标题不能作为公式使用。查看示例不会改变你的输入。')
                return
            path=[];current=item
            while current is not None:
                path.append(current.text(0));current=current.parent()
            detail.setPlainText(' › '.join(reversed(path))+'\n\n用途与含义\n'+EXAMPLE_NOTES[label]
                +'\n\n可直接输入的公式\n'+EXAMPLES[label]
                +'\n\n选中或双击只查看说明；点击“使用此示例”才替换输入。生成仍需确认。')
        def use_example():
            item=listing.currentItem()
            label=item.data(0,QtCore.Qt.ItemDataRole.UserRole) if item is not None else None
            if label in EXAMPLES and EXAMPLES[label]:
                dialog.accept();self.choose_example(label)
        listing.currentItemChanged.connect(show_detail)
        listing.setCurrentItem(listing.topLevelItem(0))
        use.clicked.connect(use_example);close.clicked.connect(dialog.reject)
        dialog.exec()

    def _parameters(self):
        import re
        text=self.parameter_edit.text().strip()
        if not text: return {}
        values={}
        for clause in re.split(r'[;,；\n]+',text):
            if not clause.strip(): continue
            name,separator,value=clause.partition('=')
            if not separator or not re.fullmatch(r'[A-Za-z][A-Za-z0-9]{0,30}',name.strip()):
                raise GeometryError('参数格式应为 a=2; b=3。')
            try: number=float(value)
            except ValueError: raise GeometryError('参数值应是明确的实数，例如 a=2。')
            import math
            if not math.isfinite(number): raise GeometryError('参数值必须为有限实数。')
            if name.strip() in values and values[name.strip()]!=number:
                raise GeometryError(f'参数 {name.strip()} 有相互冲突的重复赋值。')
            values[name.strip()]=number
        return values

    def _bounds(self):
        bounds=tuple(v.value() for v in self.bound_edits)
        if any(bounds[i]>=bounds[i+1] for i in (0,2,4)):
            raise GeometryError('显示范围每个坐标轴的下限必须小于上限。')
        return bounds

    def parse_original(self):
        from .parameter_preview import propose_preview
        from .problem_parser import parse_problem
        parse=parser_for_review(self._explicit_review,parse_problem,propose_preview)
        if self._tasks:
            self._set_status('当前任务仍在运行，请等待完成或取消。',True);return
        origin=self._input_origin
        editor=self.normalized_edit if origin=='normalized' else self.raw_edit
        text=editor.toPlainText().strip()
        try: parameters=self._parameters(); bounds=self._bounds()
        except GeometryError as exc: self._set_status(str(exc),True); return
        if not text: self._set_status('请在当前公式框输入有效公式，再点击校验。',True); return
        if origin=='raw' and text==getattr(self,'_unverified_whole_text',None):
            self._set_status('整题边界未确认。请修订转录里的边界，或框选公式重新识别。',True);return
        if self._explicit_review and any(v in text for v in ('f(x)','g(x)','h(x)','f(y)','g(y)','h(y)')):
            self._set_status('请先在规范公式中把占位函数换成题目的实际母线，再校验或生成。',True)
            return
        self._parse_snapshot=(origin,text,parameters)
        self._start_task(lambda:parse(text,parameters,bounds),self._manual_parsed,'正在校验你提交的公式…')

    def _parsed(self,spec,rewrite=True):
        self.current_spec=spec
        self._show_parameters(spec)
        if rewrite:self._set_normalized_text(spec.normalized)
        self.explanation.setPlainText(spec.explanation)
        self.notice.setText('\n'.join(spec.warnings+['公式校验完成，右侧图形尚未更新；点击生成后显示。显示范围仅用于裁剪。']))
        self._set_status('公式已校验。请核对规范公式和中文解释，再点击生成；也可手动修正。')

    def generate_geometry(self):
        from .parameter_preview import propose_preview
        from .problem_parser import parse_problem
        parse=parser_for_review(self._explicit_review,parse_problem,propose_preview)
        from .geometry_engine import build_geometry
        editor=self.normalized_edit if self._input_origin=='normalized' else self.raw_edit
        text=editor.toPlainText().strip()
        if self._input_origin=='raw' and self.current_spec is not None:
            text=self.normalized_edit.toPlainText().strip() or text
        if not text:self._set_status('请在当前公式框输入有效公式，再确认生成。',True);return
        if self._input_origin=='raw' and text==getattr(self,'_unverified_whole_text',None):
            self._set_status('整题边界未确认，不生成图形。请修订公式或框选后重试。',True);return
        try: parameters=self._parameters(); bounds=self._bounds()
        except GeometryError as exc: self._set_status(str(exc),True); return
        if self._explicit_review and any(v in text for v in ('f(x)','g(x)','h(x)','f(y)','g(y)','h(y)')):
            self._set_status('请先在规范公式中把占位函数换成题目的实际母线，再校验或生成。',True)
            return
        quality=self.quality.currentData()
        auto_view=self.auto_view_checkbox.isChecked()
        original_spec=None
        if self.current_spec is not None and self.current_spec.parameters==parameters:
            if self._editable_formula(self.current_spec.normalized).strip()==text.strip():
                import copy
                original_spec=copy.deepcopy(self.current_spec)
        def generate():
            spec=parse(text,parameters,bounds)
            if original_spec is not None and original_spec.kind==spec.kind:
                spec.original=original_spec.original
                spec.metadata.update({key:value for key,value in original_spec.metadata.items() if key!='auto_view_fit'})
                spec.explanation=original_spec.explanation
                spec.title=original_spec.title
                spec.bounded=original_spec.bounded
                if original_spec.metadata.get('interpretation_mode','').startswith('natural_rotation'):
                    spec.normalized=original_spec.normalized
            if auto_view:
                from .view_bounds import fit_geometry_bounds
                fitted=fit_geometry_bounds(spec)
                if fitted is not None:
                    import math
                    values=[]
                    scale=max(fitted[1]-fitted[0],fitted[3]-fitted[2],fitted[5]-fitted[4],1e-6)
                    for lo,hi in zip(fitted[::2],fitted[1::2]):
                        margin=.08*max(hi-lo,scale*.05)
                        values.extend((math.floor((lo-margin)*1000)/1000,math.ceil((hi+margin)*1000)/1000))
                    if any(abs(value)>100000 for value in values):
                        raise GeometryError('对象范围超过界面当前可设置范围，请调整数学单位后重试。')
                    spec.display_bounds=tuple(values)
                    spec.metadata['auto_view_fit']=True
                else:
                    spec.warnings.append('未能证明完整对象的有限视域，沿用当前显示范围；裁剪处不会自动封口。')
            result=build_geometry(spec,quality)
            return spec,result
        self._start_task(generate,self._generated,'正在校验公式并生成几何数据…')

    def _create_face_controls(self, controls, right_layout):
        self.face_rows=[]
        self.face_toggle=QtWidgets.QPushButton('\u9010\u9762\u63a7\u5236')
        self.face_toggle.setCheckable(True)
        self.face_toggle.setEnabled(False)
        controls.insertWidget(2,self.face_toggle)
        self.face_panel=QtWidgets.QGroupBox('\u9010\u9762\u63a7\u5236')
        section=QtWidgets.QVBoxLayout(self.face_panel)
        header=QtWidgets.QHBoxLayout()
        note=QtWidgets.QLabel('\u53ea\u6539\u663e\u793a\uff0c\u4e0d\u6539\u6a21\u578b\u6216\u516c\u5f0f\u3002')
        note.setWordWrap(True)
        header.addWidget(note,1)
        restore=QtWidgets.QPushButton('\u6062\u590d\u5168\u90e8\u9762')
        restore.setToolTip('\u6062\u590d\u663e\u793a\u3001\u9ed8\u8ba4\u989c\u8272\u548c\u6574\u4f53\u4e0d\u900f\u660e\u5ea6')
        restore.clicked.connect(self._reset_face_controls)
        header.addWidget(restore)
        section.addLayout(header)
        self.face_table=QtWidgets.QTableWidget(0,4)
        self.face_table.setHorizontalHeaderLabels(('\u663e\u793a','\u8fb9\u754c\u9762','\u4e0d\u900f\u660e\u5ea6','\u989c\u8272'))
        self.face_table.verticalHeader().hide()
        self.face_table.setShowGrid(False)
        self.face_table.setAlternatingRowColors(True)
        self.face_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.face_table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        headers=self.face_table.horizontalHeader()
        for col in (0,2,3):
            headers.setSectionResizeMode(col,QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        headers.setSectionResizeMode(1,QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.face_table.setMinimumHeight(63)
        self.face_table.setMaximumHeight(165)
        section.addWidget(self.face_table)
        self.face_panel.hide()
        self.face_toggle.toggled.connect(self.face_panel.setVisible)
        right_layout.addWidget(self.face_panel)

    def _refresh_face_controls(self):
        faces=self.view.face_appearances
        self.face_rows.clear()
        self.face_table.setRowCount(0)
        self.face_table.setRowCount(len(faces))
        for i,face in enumerate(faces):
            show=QtWidgets.QCheckBox()
            show.setAccessibleName('\u663e\u793a\uff1a'+face.label)
            show.setChecked(face.visible)
            show.toggled.connect(lambda checked,index=i:self.view.set_face_appearance(index,visible=checked))
            name=QtWidgets.QTableWidgetItem(face.label)
            name.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            name.setToolTip(face.label)
            alpha=QtWidgets.QSpinBox()
            alpha.setAccessibleName('\u4e0d\u900f\u660e\u5ea6\uff1a'+face.label)
            alpha.setRange(0,100)
            alpha.setSuffix('%')
            alpha.setValue(round(face.opacity*100))
            alpha.valueChanged.connect(lambda value,index=i:self.view.set_face_appearance(index,opacity=value/100))
            color=QtWidgets.QPushButton('\u9009\u8272')
            color.setAccessibleName('\u9009\u62e9\u989c\u8272\uff1a'+face.label)
            color.clicked.connect(lambda _checked=False,index=i:self._choose_face_color(index))
            self.face_table.setCellWidget(i,0,show)
            self.face_table.setItem(i,1,name)
            self.face_table.setCellWidget(i,2,alpha)
            self.face_table.setCellWidget(i,3,color)
            self.face_rows.append((show,alpha,color))
            self._update_face_color(i)
        self.face_table.resizeRowsToContents()
        height=self.face_table.horizontalHeader().sizeHint().height()+sum(self.face_table.rowHeight(i) for i in range(len(faces)))+5
        self.face_table.setFixedHeight(min(165,max(63,height)))
        self.face_toggle.setEnabled(bool(faces))
        self.face_toggle.setText(f'\u9010\u9762\u63a7\u5236 ({len(faces)})' if faces else '\u9010\u9762\u63a7\u5236')
        if not faces:
            self.face_toggle.setChecked(False)

    def _set_all_face_opacity(self,value):
        self.view.set_opacity(value/100)
        for _show,alpha,_color in self.face_rows:
            with QtCore.QSignalBlocker(alpha):
                alpha.setValue(value)

    def _update_face_color(self,index):
        rgb=self.view.face_appearances[index].actor.GetProperty().GetColor()
        color=QtGui.QColor.fromRgbF(*rgb)
        swatch=QtGui.QPixmap(14,14)
        swatch.fill(color)
        self.face_rows[index][2].setIcon(QtGui.QIcon(swatch))

    def _choose_face_color(self,index):
        face=self.view.face_appearances[index]
        before=QtGui.QColor.fromRgbF(*face.actor.GetProperty().GetColor())
        selected=QtWidgets.QColorDialog.getColor(before,self,'\u9009\u62e9\u8fb9\u754c\u9762\u989c\u8272')
        if selected.isValid() and index<len(self.view.face_appearances) and self.view.face_appearances[index] is face:
            self.view.set_face_appearance(index,color=selected.getRgbF()[:3])
            self._update_face_color(index)

    def _reset_face_controls(self):
        self.view.reset_face_appearances()
        for i,(show,alpha,_color) in enumerate(self.face_rows):
            with QtCore.QSignalBlocker(show),QtCore.QSignalBlocker(alpha):
                show.setChecked(True)
                alpha.setValue(round(self.view.opacity*100))
            self._update_face_color(i)

    def export_current(self, kind):
        if self.view.current_result is None or kind not in ('png','glb'):
            return
        import re
        title=re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', self.object_label.text()).strip(' .')[:70]
        if not title:title='GeometryStudio'
        folder=getattr(self,'_export_directory',None)
        if folder is None:
            folder=Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.DocumentsLocation) or str(Path.home()))
        filters={'png':'PNG \u56fe\u7247 (*.png)','glb':'GLB \u4e09\u7ef4\u6a21\u578b (*.glb)'}
        filename,_=QtWidgets.QFileDialog.getSaveFileName(
            self, f'\u5bfc\u51fa {kind.upper()}', str(folder/f'GeometryStudio-{title}.{kind}'), filters[kind])
        if not filename:
            return
        target=Path(filename)
        if target.suffix.lower()!=f'.{kind}':
            target=target.with_name(target.name+f'.{kind}')
            if target.exists() and QtWidgets.QMessageBox.question(
                self,'\u8986\u76d6\u6587\u4ef6\uff1f',f'{target.name} \u5df2\u5b58\u5728\uff0c\u662f\u5426\u8986\u76d6\uff1f'
            )!=QtWidgets.QMessageBox.StandardButton.Yes:return
        try:
            data=(self.view.export_png_bytes() if kind=='png' else
                  self.view.export_glb_bytes(vivid=self.glb_vivid.isChecked()))
            dest=QtCore.QSaveFile(str(target))
            if not dest.open(QtCore.QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(dest.errorString())
            if dest.write(data)!=len(data):
                dest.cancelWriting()
                raise OSError(dest.errorString())
            if not dest.commit():
                raise OSError(dest.errorString())
        except (OSError,ValueError,RuntimeError,OverflowError) as exc:
            QtWidgets.QMessageBox.warning(self,'\u5bfc\u51fa\u5931\u8d25',str(exc))
            return
        self._export_directory=target.parent
        self._set_status(f'\u5df2\u5bfc\u51fa\uff1a{target}')

    def _generated(self,payload):
        spec,result=payload
        try: self.view.show_geometry(result)
        except Exception as exc: self._set_status(f'原生显示失败：{exc}',True); return
        self._refresh_face_controls()
        self.current_spec=spec; self.last_result=result
        self.export_png_button.setEnabled(True)
        self.export_glb_button.setEnabled(True)
        if spec.metadata.get('auto_view_fit'):
            self._applying_view_bounds=True
            try:
                for spin,value in zip(self.bound_edits,spec.display_bounds):spin.setValue(value)
            finally:self._applying_view_bounds=False
        self._show_parameters(spec)
        self._set_normalized_text(spec.normalized)
        self.explanation.setPlainText(spec.explanation)
        self.object_label.setText(spec.title)
        self.object_label.setToolTip(spec.title)
        if self.width()<930: self.panel_tabs.setCurrentIndex(1)
        warnings=list(dict.fromkeys(spec.warnings+result.warnings))
        if spec.metadata.get('auto_view_fit'):warnings.insert(0,'已依据数学边界自动调整显示范围，完整显示有界对象。')
        self.notice.setText('\n'.join(warnings) or '已按数学定义生成。鼠标可旋转、缩放和平移视图。')
        triangles=sum(len(mesh.faces) for mesh in result.surfaces)
        self._set_status(f'生成完成：{len(result.surfaces)} 个曲面片，{len(result.lines)} 条曲线，{triangles:,} 个三角形。')

    def import_document(self):
        filename,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入文本、图片或 PDF','',
            '支持的文件 (*.txt *.tex *.md *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pdf);;所有文件 (*)')
        if filename: self.load_document(filename)

    def load_document(self,filename,page_index=0):
        from .document_input import read_document
        if self._tasks:
            self._set_status('当前任务仍在运行，请等待完成或取消。',True); return
        self._pending_document_path=Path(filename)
        self._start_task(lambda:read_document(filename,page_index=page_index),
            self._document_loaded,'正在读取本地文件…')

    def _document_loaded(self,doc):
        self._set_geometry_reviews()
        self.current_path=self._pending_document_path
        self.current_document=doc
        self.parameter_edit.clear()
        self._clear_prefilled_parameters()
        if doc.image is not None: self.preview.set_image(doc.image)
        else:
            self.preview.original_image=None; self.preview.clear(); self.preview.setText('当前文件为文本输入')
        self.raw_edit.setPlainText(doc.text or '')
        self._set_normalized_text(''); self.explanation.clear()
        self._set_status('文件已读取。'+('可直接解析提取文本，或框选公式后识别。' if doc.text else '可框选公式后识别。'))
        if doc.warnings: self.notice.setText('\n'.join(doc.warnings))

    def _step_page(self,step):
        doc=self.current_document
        if self.current_path is None or doc is None or self._tasks:
            return
        page=doc.page_index+step
        if 0<=page<doc.page_count:
            self.load_document(str(self.current_path),page)

    def _load_bitmap(self, image):
        if self._tasks:
            self._set_status('\u5f53\u524d\u4efb\u52a1\u4ecd\u5728\u8fd0\u884c\uff0c\u8bf7\u7b49\u5f85\u5b8c\u6210\u6216\u53d6\u6d88\u3002', True)
            return
        from .document_input import MAX_SOURCE_PIXELS, read_document
        if image.isNull() or image.width()*image.height()>MAX_SOURCE_PIXELS:
            self._set_status('\u56fe\u7247\u4e3a\u7a7a\u6216\u50cf\u7d20\u6570\u8fc7\u5927\uff0c\u8bf7\u7f29\u5c0f\u540e\u91cd\u8bd5\u3002', True)
            return
        rgba=image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
        pixels=Image.frombytes('RGBA',(rgba.width(),rgba.height()),rgba.bits().tobytes(),
                               'raw','RGBA',rgba.bytesPerLine(),1)
        background=Image.new('RGBA',pixels.size,'white')
        background.alpha_composite(pixels)
        def loaded(doc):
            self._document_loaded(doc)
            self._set_status('\u56fe\u7247\u5df2\u8f7d\u5165\uff0c\u53ef\u76f4\u63a5\u70b9\u300c\u8bc6\u522b\u300d\u6216\u5148\u6846\u9009\u516c\u5f0f\u3002')
        self._pending_document_path=None
        self._start_task(lambda:read_document(background.convert('RGB')),loaded,'\u6b63\u5728\u8bfb\u53d6\u56fe\u7247\u2026')

    def paste_input(self):
        if self._tasks:
            self._set_status('当前任务仍在运行，请等待完成或取消。',True); return
        clipboard=QtWidgets.QApplication.clipboard()
        if clipboard.mimeData().hasImage():
            self._load_bitmap(clipboard.image())
        elif clipboard.mimeData().hasText():
            self._set_geometry_reviews()
            self.current_document=None; self.current_path=None
            self.preview.original_image=None; self.preview.selection=None; self.preview.rubber.hide()
            self.preview.clear(); self.preview.setText('当前为剪贴板文本输入')
            self.parameter_edit.clear()
            self.raw_edit.setPlainText(clipboard.text()); self._set_normalized_text('')
            self._set_status('已粘贴文本，请核对后手动校验或生成。')
        else: self._set_status('剪贴板没有可用图片或文本。',True)

    def _set_geometry_reviews(self,status='',notes=()):
        from .candidate_review import build_reviews
        self._explicit_review=False
        self._geometry_reviews=build_reviews(status,notes)
        self.review_button.setVisible(bool(self._geometry_reviews))

    def _load_geometry_review(self,choice):
        """Only a deliberate, current selection can replace the draft."""
        if choice not in self._geometry_reviews or self._tasks:
            return False
        self._clear_prefilled_parameters()
        self.parameter_edit.clear()
        self.current_spec=None
        self._set_normalized_text(choice.formula)
        self._explicit_review=True
        self._input_origin='normalized'
        self.explanation.setPlainText(choice.title+'\n'+choice.purpose+'\n\n'+choice.formula)
        self.notice.setText(choice.purpose+' 右侧图形尚未更新。')
        self._set_status('已载入待确认公式。请补齐实际条件后再生成；不会自动代填参数。')
        return True

    def _choose_geometry_review(self):
        if self._tasks or not self._geometry_reviews:
            return
        dialog=QtWidgets.QDialog(self)
        dialog.setWindowTitle('核对边界或补齐条件')
        dialog.resize(570,330)
        layout=QtWidgets.QVBoxLayout(dialog)
        label=QtWidgets.QLabel('先选一项查看。只有点击“载入公式”才会更新左侧；不会自动生成模型。')
        label.setWordWrap(True)
        layout.addWidget(label)
        choices=QtWidgets.QComboBox()
        options=self._geometry_reviews
        for item in options:
            choices.addItem(item.title)
        choices.setPlaceholderText('请选择要核对的选项')
        choices.setCurrentIndex(-1)
        layout.addWidget(choices)
        info=QtWidgets.QPlainTextEdit(readOnly=True)
        layout.addWidget(info)
        buttons=QtWidgets.QDialogButtonBox()
        accept=buttons.addButton('载入公式',QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        cancel=buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        accept.setEnabled(False)
        layout.addWidget(buttons)
        def detail(i):
            accept.setEnabled(0<=i<len(options))
            info.setPlainText(options[i].purpose+'\n\n'+options[i].formula if 0<=i<len(options) else '')
        choices.currentIndexChanged.connect(detail)
        cancel.clicked.connect(dialog.reject)
        accept.clicked.connect(dialog.accept)
        if dialog.exec()==QtWidgets.QDialog.DialogCode.Accepted:
            i=choices.currentIndex()
            if 0<=i<len(options):
                self._load_geometry_review(options[i])

    def _choose_question_part(self):
        from .parameter_preview import propose_preview
        if not self._question_parts or self._tasks:
            return
        names=[getattr(part,'label',None) or f'第 {part.number} 问' for part in self._question_parts]
        labels=[f'{name}（'+('有候选公式' if part.formula else '待补条件或核对')+'）'
                for name,part in zip(names,self._question_parts)]
        label,ok=QtWidgets.QInputDialog.getItem(self,'选择小问或对象','每次只载入一组公式：',labels,0,False)
        if not ok:
            return
        idx=labels.index(label)
        part=self._question_parts[idx]
        name=names[idx]
        self._clear_prefilled_parameters()
        self.current_spec=None
        self._set_normalized_text(part.formula or '')
        self._input_origin='normalized' if part.formula else 'raw'
        self._unverified_whole_text=self.raw_edit.toPlainText().strip()
        self.explanation.setPlainText(f'{name}：\n'+part.text+'\n\n'+part.explanation)
        if not part.formula:
            self._set_status(part.explanation or '这一项没有可靠公式。请对照原图，在第 2 栏手动补全。',True)
            return
        try:
            self._show_parameters(propose_preview(part.formula,self._parameters()))
        except GeometryError:
            pass
        self._set_status(f'已载入{name}。请对照原图核对公式、参数及方向。')

    def convert_question_text(self):
        from .exercise_ocr import _decode_region,clean_question_text
        from .parameter_preview import propose_preview
        if self._tasks:
            return
        raw=self.raw_edit.toPlainText()
        self._set_geometry_reviews()
        pending=getattr(self,'_optical_bound_conflict_raw',None)
        if pending is not None and raw.strip()==pending:
            self._set_status('这条坐标限有两种读法。请对照原图修正第 1 栏，或在第 2 栏手动填写已核对的公式。',True)
            return
        text=clean_question_text(raw)
        self._set_normalized_text('')
        self._input_origin='raw'
        self.current_spec=None
        if not text:
            self._set_status('请在第 1 栏输入或贴入题干。',True)
            return
        from .question_parts import convert_numbered, convert_named_objects
        if parts:=(convert_named_objects(text) or convert_numbered(text)):
            self._question_parts=parts
            self.parts_button.show()
            self._unverified_whole_text=self.raw_edit.toPlainText().strip()
            self._choose_question_part()
            return
        from .exercise_ocr import _semantic_abstention
        state, alternatives=_semantic_abstention(text)
        if state:
            self._unverified_whole_text=self.raw_edit.toPlainText().strip()
            self._question_parts=()
            self.parts_button.hide()
            self._set_geometry_reviews(state,alternatives)
            if state=='ambiguous_geometry':
                self.explanation.setPlainText('题面允许的候选取法：\n'+'\n\n'.join(alternatives))
                self._set_status('原题没有指定唯一几何或朝向。可核对候选模型，也可手动补条件。',True)
            elif state=='unbounded_geometry':
                self.explanation.setPlainText('\n\n'.join(alternatives))
                self._set_status('这些边界围出无界区域。若要画有限部分，请先补上截取条件。',True)
            elif state=='source_formula_conflict':
                self.explanation.setPlainText('\n\n'.join(alternatives))
                self._set_status('题面条件不一致，请对照说明核对原图；不会自动改公式或建模。',True)
            elif state=='no_geometry_object':
                self.explanation.setPlainText('该题要求推导公式或求函数，没有指定要画的几何对象。')
                self._set_status('题干已保留，不会人为补画形状。',True)
            else:
                self.explanation.setPlainText('\n\n'.join(alternatives) if alternatives else '请给出一条具体曲线，或补全边界规定。')
                self._set_status('题面未指定唯一轨迹或边界，暂不能自动建模。',True)
            return
        try:
            exercise=_decode_region(text)
        except (GeometryError,ValueError,TypeError,ArithmeticError) as exc:
            self._set_status(f'题干中的公式不完整：{exc}。请核对后重新转换。',True)
            return
        if exercise is None:
            self._set_status('还不能从这段题干得到完整几何条件。请核对边界或在第 2 栏填入明确公式。',True)
            return
        try:
            draft=propose_preview(exercise.formula,self._parameters())
        except GeometryError as exc:
            self._set_normalized_text(exercise.formula)
            self._input_origin='normalized'
            self._set_status(f'提取了候选公式，尚不能建模：{exc}',True)
            return
        self._set_normalized_text(exercise.formula)
        self._input_origin='normalized'
        self._unverified_whole_text=None
        self._show_parameters(draft)
        self.explanation.setPlainText(exercise.explanation)
        self._set_status('已从第 1 栏重新转换。请核对第 2 栏公式后再生成。')

    def recognize_image(self):
        from .embedded_ocr import make_recognizer
        image=self.preview.selected_image()
        if image is None: self._set_status('请先导入图片、PDF 或粘贴截图。',True); return
        if self._recognizer is None: self._recognizer=make_recognizer(resource_root()/'assets'/'models')
        mode=self.mode_combo.currentData()
        self.cancel_button.setEnabled(True)
        from .parameter_preview import propose_preview
        try:
            incoming=self._parameters()
            incoming={k:v for k,v in incoming.items() if self._prefilled_values.get(k)!=v}
        except GeometryError:
            incoming=None
        def recognize():
            result=self._recognizer.recognize(image,mode=mode,cancel_event=self._cancel_event)
            draft=None
            if result.geometry_formula and not result.requires_manual_edit and incoming is not None:
                try: draft=propose_preview(result.geometry_formula,incoming)
                except GeometryError: pass
            return result,draft
        self._start_task(recognize,
            self._recognized,'正在本地加载模型并识别；首次加载可能较慢，请稍候…')

    def _recognized(self,payload):
        result,draft=payload if isinstance(payload,tuple) else (payload,None)
        self._clear_prefilled_parameters()
        self.raw_edit.setPlainText(result.original_text)
        self._set_normalized_text(''); self.explanation.clear()
        self._input_origin='raw'
        self.current_spec=None
        self._unverified_whole_text=(result.original_text.strip() if result.requires_manual_edit else None)
        self._optical_bound_conflict_raw=(result.original_text.strip() if result.optical_bound_conflict else None)
        self._question_parts=getattr(result,'question_parts',())
        self.parts_button.setVisible(bool(self._question_parts))
        self._set_geometry_reviews(result.conversion_status,result.unresolved_math)
        if result.geometry_formula:
            self._set_normalized_text(result.geometry_formula)
            self._input_origin='normalized'
            if draft is not None: self._show_parameters(draft)
            self.explanation.setPlainText((result.geometry_explanation or '')+'\n\n提取时使用的题干：\n'+(result.question_stem or ''))
            self._set_status(f'已提取几何条件，用时 {result.elapsed:.1f} 秒。请核对公式与参数，再校验。')
        else:
            guidance={
                'stem_not_found':'识别到了文字，但没定位到完整题干。可框选一题重试。',
                'multiple_questions':'图中有多道题或多个独立区域。可在「选小问或对象」中查看，或框选某题再识别。',
                'parts_available':'已分开题目或几何对象。点「选小问或对象」逐项核对公式，不会合并建模。',
                'formula_read_incomplete':'有公式读得不完整。已保留识别原文，修改后点「重新转换题干」。',
                'layout_unreliable':'保留了识别文字，但公式和题干的位置对不上。请框选一题，或修改文字后重新转换。',
                'conflicting_readings':'同一公式有两种读法。请对照原图修正后重新转换题干。',
                'no_geometry_object':'这题要求推导公式或求函数，没有指定要画的几何对象。已保留题干，不自动建模。',
                'source_formula_conflict':'题面条件不一致。已保留原式和核对说明，不会自动改公式或建模。',
                'unbounded_geometry':'读到了边界，但题面给出的区域无界。已列出原因；若要画有限部分，请在公式中补上截取条件再建模。',
                'insufficient_geometry':'题干没有指定唯一的路径或区域。缺少几何条件，不能自动画图。',
                'arbitrary_trajectory':'题目允许任意路径。同一对端点可以连出多条曲线；请先给出具体曲线方程或更明确的边界。',
                'ambiguous_geometry':'题面允许不同边界选法，未自动建模。请核对候选公式，选择合适的一种或补充条件。',
                'conversion_unresolved':'暂时无法从这段题干可靠提取完整边界。请核对文字、几何限制和缺失条件。',
            }
            msg=guidance.get(result.conversion_status,f'本地转录完成，用时 {result.elapsed:.1f} 秒。请核对转录，再手动校验。')
            self._set_status(msg,result.requires_manual_edit)
            if result.question_stem or result.unresolved_math:
                diagnostic='题干候选：\n'+(result.question_stem or '')
                if result.unresolved_math:
                    diagnostic+='\n\n待核对的公式片段：\n'+'\n'.join(dict.fromkeys(result.unresolved_math))
                self.explanation.setPlainText(diagnostic)
        self.notice.setText('\n'.join(result.warnings) or '模型转录可能存在错误，请重点核对负号、指数、不等号及参数条件。')

    def closeEvent(self,event):
        if self._tasks:
            self._cancel_event.set()
            self._set_status('正在结束任务，请完成或取消后再关闭。')
            event.ignore(); return
        self.view.close()
        super().closeEvent(event)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--qa-output',default=None)
    parser.add_argument('--qa-faces', action='store_true')
    parser.add_argument('--qa-exports', action='store_true')
    parser.add_argument('--qa-parameters', action='store_true')
    parser.add_argument('--qa-layout', action='store_true')
    parser.add_argument('--qa-native-layout', action='store_true')
    parser.add_argument('--qa-formula',default=None)
    parser.add_argument('--qa-input',default=None)
    parser.add_argument('--qa-drop',action='store_true')
    parser.add_argument('--qa-text-file',default=None)
    parser.add_argument('--qa-example',default=None)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--verify-image',default=None)
    parser.add_argument('--verify-ocr-mode',choices=('formula','ocr','text'),default='formula')
    parser.add_argument('--verify-parameters',default='{}')
    parser.add_argument('--block-network',action='store_true')
    parser.add_argument('--qa-corpus-plan')
    parser.add_argument('--qa-corpus-first',type=int)
    parser.add_argument('--qa-corpus-last',type=int)
    args=parser.parse_args(argv)
    if args.block_network:
        import socket
        def denied(*unused,**kwargs):
            raise RuntimeError('验证模式已禁止联网。')
        socket.socket.connect=denied
        socket.create_connection=denied
    if args.qa_corpus_plan:
        if not args.block_network or not args.qa_output:
            parser.error('Corpus audit requires --block-network and a new --qa-output directory.')
        from .packaged_checks import run_corpus_audit
        return run_corpus_audit(args.qa_corpus_plan,args.qa_output,resource_root(),
                                args.qa_corpus_first,args.qa_corpus_last)
    if args.verify_image:
        from .document_input import read_document
        from .embedded_ocr import make_recognizer
        report={'network_blocked':args.block_network,'stages':{'image':'not_run','ocr':'not_run','conversion':'not_run','model':'not_run'}}
        try:
            source=read_document(args.verify_image,prefer_text=False)
            stages=report['stages']
            stages['image']='opened'
            result=make_recognizer(resource_root()/'assets/models').recognize(source.image,mode=args.verify_ocr_mode)
            stages['ocr']='transcribed' if result.original_text.strip() else 'empty'
            stages['conversion']=result.conversion_status
            report.update(original_text=result.original_text,question_stem=result.question_stem,
                          suggested_formula=result.geometry_formula,unresolved_math=result.unresolved_math)
            from .problem_parser import parse_problem
            from .geometry_engine import build_geometry
            params=json.loads(args.verify_parameters)
            if not isinstance(params,dict):raise ValueError('参数必须是对象')
            if args.verify_ocr_mode=='ocr' and not result.geometry_formula:
                raise ValueError('题干未可靠提取几何条件')
            spec=parse_problem(result.geometry_formula or result.original_text,parameters=params)
            stages['model']='parsing_complete'
            geometry=build_geometry(spec,32)
            if not (geometry.surfaces or geometry.lines or len(geometry.points)):
                raise ValueError('没有生成可用几何')
            stages['model']='generated'
            from .packaged_checks import mesh_acceptance_metrics
            report.update({'ok':True,'original_text':result.original_text,'model_name':result.model_name,
                    'elapsed':result.elapsed,'kind':spec.kind,'surface_count':len(geometry.surfaces),
                    'line_count':len(geometry.lines),'network_blocked':args.block_network,
                    'suggested_formula':result.geometry_formula,'mesh':mesh_acceptance_metrics(geometry)})
        except Exception:
            report.update(ok=False,error=traceback.format_exc())
        target=Path(args.qa_output or (Path(os.environ.get('TEMP','.'))/'geometry-recognition-check.json'))
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return 0 if report['ok'] else 2
    if args.self_check:
        from .packaged_checks import run_checks, verify_recognition_assets
        assets=verify_recognition_assets(resource_root())
        try:
            report=run_checks()
            report['geometry_ok']=True
        except Exception:
            report={'geometry_ok':False,'error':traceback.format_exc()}
        report.update(ok=bool(report['geometry_ok'] and assets['ok']),model_present=assets['ok'],recognition_assets=assets)
        target=Path(args.qa_output or (Path(os.environ.get('TEMP','.'))/'geometry-self-check.json'))
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return 0 if report['ok'] else 2
    if args.qa_faces or args.qa_exports or args.qa_parameters or args.qa_layout:
        os.environ['QT_QPA_PLATFORM']='offscreen'
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName('几何识别与建模')
    app.setOrganizationName('GeometryStudio')
    window=MainWindow()
    if args.qa_layout or args.qa_native_layout:
        from .packaged_checks import run_layout_checks
        try: report=run_layout_checks(app,window,native=args.qa_native_layout)
        except Exception: report={'ok':False,'error':traceback.format_exc()}
        target=Path(args.qa_output or (Path(os.environ.get('TEMP','.'))/'geometry-layout.json'))
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        window.close()
        return 0 if report['ok'] else 2
    if not (args.qa_faces or args.qa_exports or args.qa_parameters): window.show_fitted()
    if args.qa_input:
        from .packaged_checks import run_native_input_check
        run_native_input_check(app,window,args.qa_input,args.qa_output or 'native-input-qa',args.block_network,face_controls=args.qa_faces,exports=args.qa_exports,parameter_defaults=args.qa_parameters,drag_drop=args.qa_drop)
    elif args.qa_output:
        from .packaged_checks import run_native_input_check
        formula=Path(args.qa_text_file).read_text(encoding='utf-8') if args.qa_text_file else args.qa_formula
        run_native_input_check(app,window,None,args.qa_output,args.block_network,
            text_input=formula or 'x^2+y^2+z^2<=4\nz>=0',example_key=args.qa_example,face_controls=args.qa_faces,exports=args.qa_exports,parameter_defaults=args.qa_parameters)
    return app.exec()
