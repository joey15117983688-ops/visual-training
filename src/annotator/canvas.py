"""Circle-only editor. Every geometry edit uses original-image pixel coordinates."""
# 圆心与半径始终保存为原图像素；缩放、黑边和平移只改变显示变换。
# 圈内拖动移动、边缘拖动缩放；点击选择不修改数据，也不撤销已复核状态。
# 编辑开始前通知持久化层锁定该图的人工优先权，拖动结束后自动保存。

from copy import deepcopy
import math
from PyQt5.QtCore import QEvent, QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView

from src.ball_classes import CLASS_COLORS, SNOOKER_CLASSES


class CircleCanvas(QGraphicsView):
    edited=pyqtSignal(object)
    edit_started=pyqtSignal()
    selected=pyqtSignal(int)
    zoom_changed=pyqtSignal(str)
    mode_changed=pyqtSignal(str)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self)); self.setRenderHint(QPainter.Antialiasing)
        self.setBackgroundBrush(QColor('#0B1220')); self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName('圆形标注画布，D 画圆，V 选择，双指捏合或滚轮缩放，空白处左键拖动平移')
        self.class_names = SNOOKER_CLASSES
        self.circles=[];self.selection=-1;self.items=[];self.mode='select';self.class_id=0
        self.image_size=(0,0);self.drag=None;self.pan=None;self.history=[];self.future=[];self.fit_mode=True
        self.setTransformationAnchor(self.NoAnchor)
        self.setResizeAnchor(self.NoAnchor)

    def clear(self):
        self.scene().clear();self.items=[];self.circles=[];self.selection=-1
        self.image_size=(0,0);self.drag=None;self.pan=None;self.history=[];self.future=[];self.selected.emit(-1)

    def load(self,path,circles):
        pixmap=QPixmap(str(path))
        if pixmap.isNull():raise ValueError('项目图片无法显示')
        self.scene().clear();self.items=[];self.scene().addPixmap(pixmap)
        self.image_size=(pixmap.width(),pixmap.height())
        self.scene().setSceneRect(0,0,*self.image_size)
        self.circles=deepcopy(circles);self.selection=-1;self.history=[];self.future=[];self.drag=None;self.pan=None
        self.render_circles();self.fit_image();self.selected.emit(-1)

    def set_mode(self,mode):
        self.mode=mode;self.setCursor(Qt.CrossCursor if mode=='draw' else Qt.ArrowCursor);self.mode_changed.emit(mode)

    def fit_image(self):
        if self.image_size[0]:
            self.fitInView(self.sceneRect(),Qt.KeepAspectRatio);self.fit_mode=True;self.zoom_changed.emit('适配画布')

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fit_mode:self.fit_image()

    def render_circles(self):
        for item in self.items:self.scene().removeItem(item)
        self.items=[]
        for index,c in enumerate(self.circles):
            ellipse=QGraphicsEllipseItem(c['x']-c['r'],c['y']-c['r'],2*c['r'],2*c['r'])
            color='#FFFFFF' if index==self.selection else ('#94A3B8' if c['class_id']<0 else CLASS_COLORS[self.class_names[c['class_id']]])
            pen=QPen(QColor(color),3 if index==self.selection else 2);pen.setCosmetic(True)
            ellipse.setPen(pen);ellipse.setZValue(1);self.scene().addItem(ellipse);self.items.append(ellipse)
            label=QGraphicsSimpleTextItem(str(index+1)+(' · 非台球' if c['class_id']==-1 else ' · 待分类' if c['class_id']==-2 else ''),ellipse)
            font=QFont();font.setPointSize(11);font.setBold(True);label.setFont(font);label.setBrush(QColor(color))
            label.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            label.setPos(c['x'],c['y']);label.setZValue(2)

    def select(self,index):
        self.selection=index if 0<=index<len(self.circles) else -1
        self.render_circles();self.selected.emit(self.selection)

    def remember(self):
        self.history.append(deepcopy(self.circles));self.history=self.history[-60:];self.future=[]
        self.edit_started.emit()

    def commit(self):
        self.render_circles();self.edited.emit(deepcopy(self.circles));self.selected.emit(self.selection)

    def undo(self):
        if not self.history:return
        self.edit_started.emit();self.future.append(deepcopy(self.circles));self.circles=self.history.pop()
        self.selection=min(max(self.selection,0),len(self.circles)-1) if self.circles else -1;self.commit()

    def redo(self):
        if not self.future:return
        self.edit_started.emit();self.history.append(deepcopy(self.circles));self.circles=self.future.pop()
        self.selection=min(max(self.selection,0),len(self.circles)-1) if self.circles else -1;self.commit()

    def delete_selected(self):
        if self.selection<0:return
        self.remember();self.circles.pop(self.selection);self.selection=-1;self.commit()

    def replace_selected(self,**values):
        if self.selection<0:return
        self.remember();self.circles[self.selection].update(values);self.circles[self.selection]['origin']='manual';self.commit()

    def zoom_at(self, point, factor):
        if not self.image_size[0] or self.drag or self.pan:
            return
        current = self.transform().m11()
        # A large image can fit at less than 3%. Let it zoom in from there.
        target = max(min(.03, current), min(30., current * factor))
        if math.isclose(current, target):
            return
        # Anchor at the viewport point. Circle geometry stays in image pixels.
        before = self.mapToScene(point)
        self.fit_mode = False
        self.scale(target / current, target / current)
        delta = self.mapToScene(point) - before
        self.translate(delta.x(), delta.y())
        self.zoom_changed.emit(f'{self.transform().m11()*100:.0f}%')

    def viewportEvent(self, event):
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            # The OS sends a relative magnification for each pinch update.
            self.zoom_at(event.localPos().toPoint(), 1. + event.value())
            event.accept()
            return True
        return super().viewportEvent(event)

    def wheelEvent(self, event):
        if not self.image_size[0]:
            event.ignore()
            return
        pixel_delta = event.pixelDelta()
        # Trackpad scrolling has pixel deltas or a scroll phase, including inertia.
        # A conventional mouse wheel uses discrete angle deltas without a phase.
        if not pixel_delta.isNull() or event.phase() != Qt.NoScrollPhase:
            if not self.drag and not self.pan:
                delta = pixel_delta if not pixel_delta.isNull() else event.angleDelta() / 8
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        steps = event.angleDelta().y() / 120.
        if not steps:
            event.ignore()
            return
        self.zoom_at(event.pos(), 1.2 ** max(-12., min(12., steps)))
        event.accept()

    def hit(self,point):
        tolerance=7/max(self.transform().m11(),.001)
        for i in range(len(self.circles)-1,-1,-1):
            c=self.circles[i];distance=math.hypot(point.x()-c['x'],point.y()-c['y'])
            if distance<c['r']*.55:return i,'move'
            if abs(distance-c['r'])<=tolerance:return i,'resize'
            if distance<c['r']:return i,'move'
        return None

    def mousePressEvent(self,event):
        if event.button()==Qt.MiddleButton:
            self.pan=(event.pos(),self.horizontalScrollBar().value(),self.verticalScrollBar().value(), Qt.MiddleButton)
            self.setCursor(Qt.ClosedHandCursor);event.accept();return
        if event.button()!=Qt.LeftButton or not self.image_size[0]:return super().mousePressEvent(event)
        self.setFocus();point=self.mapToScene(event.pos());w,h=self.image_size
        if self.mode == 'draw' and not (0 <= point.x() <= w and 0 <= point.y() <= h):
            return
        hit=self.hit(point) if self.mode=='select' else None
        if hit:
            index,action=hit;self.select(index)
            self.drag={'action':action,'start':point,'circle':deepcopy(self.circles[index]),'begun':False}
        elif self.mode=='draw':
            if len(self.circles)>=2000:return
            self.remember();self.circles.append({'x':point.x(),'y':point.y(),'r':1.,'class_id':self.class_id,'origin':'manual'})
            self.selection=len(self.circles)-1;self.drag={'action':'create','start':point,'circle':deepcopy(self.circles[-1]),'begun':True}
            self.render_circles();self.selected.emit(self.selection)
        else:
            self.select(-1)
            self.pan = (event.pos(), self.horizontalScrollBar().value(),
                        self.verticalScrollBar().value(), Qt.LeftButton)
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self,event):
        if self.pan:
            start,x,y,button=self.pan;delta=event.pos()-start
            self.horizontalScrollBar().setValue(x-delta.x());self.verticalScrollBar().setValue(y-delta.y());return
        if self.drag is None:
            if self.mode=='select':
                hit=self.hit(self.mapToScene(event.pos()));self.setCursor(Qt.SizeFDiagCursor if hit and hit[1]=='resize' else Qt.OpenHandCursor)
            return super().mouseMoveEvent(event)
        point=self.mapToScene(event.pos())
        if not self.drag['begun']:
            if (event.pos()-self.mapFromScene(self.drag['start'])).manhattanLength()<3:return
            self.remember();self.drag['begun']=True
        c=self.drag['circle'];w,h=self.image_size
        current=self.circles[self.selection]
        if self.drag['action']=='move':
            current['x']=max(0.,min(float(w),c['x']+point.x()-self.drag['start'].x()))
            current['y']=max(0.,min(float(h),c['y']+point.y()-self.drag['start'].y()))
        else:current['r']=max(1.,min(math.hypot(w,h),math.hypot(point.x()-c['x'],point.y()-c['y'])))
        current['origin']='manual';self.render_circles();self.selected.emit(self.selection)

    def mouseReleaseEvent(self,event):
        if self.pan and event.button()==self.pan[3]:
            self.pan=None;self.set_mode(self.mode);event.accept();return
        if self.drag and event.button()==Qt.LeftButton:
            changed=self.drag['begun'];self.drag=None
            if changed:self.commit()
            event.accept();return
        super().mouseReleaseEvent(event)

    def finish_drag(self):
        self.pan = None
        if self.drag:
            changed=self.drag['begun'];self.drag=None
            if changed:self.commit()

    def keyPressEvent(self,event):
        key=event.key()
        if key==Qt.Key_D:self.set_mode('draw')
        elif key==Qt.Key_V:self.set_mode('select')
        elif key in (Qt.Key_Delete,Qt.Key_Backspace):self.delete_selected()
        elif key==Qt.Key_F:self.fit_image()
        elif key in (Qt.Key_Left,Qt.Key_Right,Qt.Key_Up,Qt.Key_Down) and self.selection>=0:
            c=self.circles[self.selection];step=10 if event.modifiers()&Qt.ShiftModifier else 1
            dx=(int(key==Qt.Key_Right)-int(key==Qt.Key_Left))*step;dy=(int(key==Qt.Key_Down)-int(key==Qt.Key_Up))*step
            self.replace_selected(x=max(0.,min(self.image_size[0],c['x']+dx)),y=max(0.,min(self.image_size[1],c['y']+dy)))
        else:return super().keyPressEvent(event)
        event.accept()
