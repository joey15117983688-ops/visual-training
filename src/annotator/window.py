"""Local circle-annotation workstation: import → proposals → human review → export."""
# 主线程只负责界面与当前图片；ZIP 导入/导出在 QThread 中执行，模型在 QProcess 中执行。
# 图片队列只缓存文件信息，不为所有图片生成缩略图或预加载原图。
# 所有人工修改自动保存；后台进程结果只能更新未改动图片，复核状态决定默认导出范围。

from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
import uuid

from PyQt5.QtCore import QAbstractListModel, QModelIndex, QProcess, QSize, QSortFilterProxyModel, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QTabWidget, QDialog, QDialogButtonBox, QSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QListView, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QShortcut, QSplitter, QVBoxLayout, QWidget)

from src.ball_classes import CLASS_LABELS
from .canvas import CircleCanvas
from .widgets import HoverComboBox, ImageQueueView
from .model_selection import selected_model, select_model
from .store import Cancelled, MODES, Project, STATUSES

ROOT=Path(__file__).resolve().parents[2]
STYLE='''
QMainWindow, QWidget { background: #101827; color: #e5edf8; font-size: 13px; }
QLabel {background: transparent;}
QLabel#title {font-size: 23px; font-weight: 700; color: #f8fafc;}
QLabel#muted {color: #a8b8cd;}
QWidget#workspace_sidebar {background: #131f30; border: 1px solid #26384d; border-radius: 8px;}
QLabel#section {font-size: 15px; font-weight: 600; color: #e5edf8;}
QLabel#empty_canvas {font-size: 16px; color: #a8b8cd; padding: 18px;}
QFrame#workspace_divider {background: #304155; border: none;}
QWidget#workspace_toolbar {background: #131f30; border: 1px solid #26384d; border-radius: 8px;}
QPushButton {background: #26354a; border: 1px solid #40536c; border-radius: 6px; padding: 9px 12px; min-height: 22px;}
QPushButton:hover {background: #354a65;}
QPushButton:focus, QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {border: 2px solid #5eead4;}
QPushButton:disabled {color: #8091a7; background: #1d293b; border-color: #334155;}
QPushButton:checked {background: #14534e; border-color: #5eead4;}
QPushButton#primary {background: #0f766e; border-color: #14b8a6; color: white; font-weight: 600;}
QPushButton#primary:hover {background: #115e59;}
QPushButton#primary:disabled {background: #1d293b; border-color: #334155; color: #8091a7;}
QPushButton[compact="true"] {padding: 5px 9px; min-height: 18px; font-size: 12px;}
QLineEdit, QComboBox, QDoubleSpinBox {background: #1c293d; border: 1px solid #40536c; border-radius: 5px; padding: 6px; min-height: 24px;}
QComboBox:hover {background: #263c54; border-color: #5eead4;}
QComboBox QAbstractItemView {background: #18293d; color: #e5edf8; border: 1px solid #506b82; outline: 0; selection-background-color: #176b64; selection-color: white;}
QComboBox QAbstractItemView::item {min-height: 30px; padding: 4px 12px; border: none;}
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {background: #176b64; color: white; border: none;}
QTabWidget::pane {border: 1px solid #26354a;}
QTabBar::tab {background: #1c293d; color: #a8b8cd; padding: 10px 22px; border: 1px solid #334155;}
QTabBar::tab:hover {background: #263c54; color: white;}
QTabBar::tab:selected {background: #14534e; color: #f8fafc; border-bottom: 2px solid #5eead4;}
QFrame#panel {background: #142033; border: 1px solid #334155; border-radius: 8px;}
QToolButton {color: #b6c8df; padding: 8px; border: 1px solid transparent;}
QToolButton:hover {background: #263c54; border-color: #40536c; border-radius: 5px;}
QListView {background: #142033; border: 1px solid #334155; border-radius: 6px; outline: 0;}
QListView::item {padding: 7px; border-bottom: 1px solid #26354a;}
QListView::item:selected {background: #184c50; color: white; border-left: 3px solid #5eead4;}
QListView::item:hover {background: #24374e;}
QProgressBar {border: 1px solid #334155; background: #142033; border-radius: 5px; text-align: center; min-height: 20px;}
QProgressBar::chunk {background: #0f766e; border-radius: 4px;}
QCheckBox {spacing: 8px; padding: 5px 0;}
QCheckBox::indicator {width: 19px; height: 19px;}
QSplitter::handle {background: #26354a; width: 4px;}
QScrollBar:vertical {background: #142033; width: 10px; margin: 0;}
QScrollBar::handle:vertical {background: #506780; min-height: 30px; border-radius: 4px;}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height: 0;}
QStatusBar {background: #0d1524; color: #b6c8df;}
'''


class EditorSpinBox(QDoubleSpinBox):
    # Scrolling the property panel must not silently resize a circle.
    def wheelEvent(self,event):
        if self.hasFocus():super().wheelEvent(event)
        else:event.ignore()


class Task(QThread):
    progress=pyqtSignal(int,str)
    result=pyqtSignal(object)
    failed=pyqtSignal(str)
    def __init__(self,function,parent=None):
        super().__init__(parent);self.function=function;self.cancelled=threading.Event()
    def run(self):
        last=[0.]
        def report(number,text):
            # Bound UI events during fast multi-thousand-image imports.
            now=time.monotonic()
            if now-last[0]>=.08:
                self.progress.emit(number,text);last[0]=now
        try:self.result.emit(self.function(report,self.cancelled.is_set))
        except Cancelled as exc:self.failed.emit(str(exc))
        except Exception as exc:self.failed.emit(str(exc))


class ImageList(QAbstractListModel):
    """Metadata only; thousands of list rows never load thousands of bitmaps."""
    def __init__(self,parent=None):
        super().__init__(parent);self.rows=[];self.positions={}
    def load(self,project):
        self.beginResetModel();self.rows=project.rows(include_excluded=True) if project else []
        self.positions={row['id']:i for i,row in enumerate(self.rows)};self.endResetModel()
    def rowCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.rows)
    def data(self,index,role=Qt.DisplayRole):
        if not index.isValid():return None
        row=self.rows[index.row()]
        if role==Qt.DisplayRole:return f'{index.row()+1:04d}  {row["name"]}\n{("已排除" if row.get("excluded") else STATUSES[row["status"]])}'
        if role==Qt.UserRole:return row['id']
        if role==Qt.UserRole+1:return row['status']
        if role==Qt.UserRole+2:return bool(row.get('excluded'))
        if role==Qt.ToolTipRole:return row['name']+' · '+('已排除' if row['excluded'] else STATUSES[row['status']])
        if role==Qt.SizeHintRole:return QSize(210,58)
    def refresh(self,project,identity):
        position=self.positions.get(identity)
        if position is None:return
        row=project.image(identity)
        self.rows[position].update(status=row['status'],excluded=row['excluded'])
        index=self.index(position,0);self.dataChanged.emit(index,index)


class ImageFilter(QSortFilterProxyModel):
    def __init__(self,parent=None):super().__init__(parent);self.query='';self.status='all'
    def filterAcceptsRow(self,row,parent):
        item=self.sourceModel().rows[row]
        if self.query.casefold() not in item['name'].casefold():return False
        if self.status=='excluded':return bool(item.get('excluded'))
        if item.get('excluded'):return False
        return self.status=='all' or self.status=='review' and item['status']!='reviewed' or item['status']==self.status


def button(text,callback,parent=None,primary=False):
    b=QPushButton(text,parent);b.clicked.connect(callback);b.setAccessibleName(text)
    if primary:b.setObjectName('primary')
    return b


def label(text,style=None,wrap=False):
    item=QLabel(text);item.setWordWrap(wrap)
    if style:item.setObjectName(style)
    return item


class AnnotationWindow(QMainWindow):
    def __init__(self,project=None):
        super().__init__();self.setWindowTitle('视觉训练工作台');self.resize(1450,940);self.setMinimumSize(1000,700)
        self.setStyleSheet(STYLE);self.project=None;self.current=None;self.task=None;self.process=None
        self.buffer=b'';self.dirty=False;self.close_pending=False;self.last_model_error='';self.loading=False
        self.pending_model_reload = None
        self.active_model = selected_model()
        self.training_panel = None
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        shell = QWidget()
        self.tabs.addTab(shell, '图片标注')
        layout=QVBoxLayout(shell);layout.setContentsMargins(12,10,12,8);layout.setSpacing(10)
        toolbar_shell=QWidget()
        toolbar_shell.setObjectName('workspace_toolbar')
        toolbar=QHBoxLayout(toolbar_shell)
        toolbar.setContentsMargins(8,6,8,6)
        toolbar.setSpacing(6)
        self.prev=button('上一张',lambda:self.navigate(-1))
        self.next=button('下一张',lambda:self.navigate(1))
        self.confirm=button('确认复核',self.review_next,primary=True)
        for control,hint in ((self.prev,'上一张（A）'),(self.next,'下一张（E）'),(self.confirm,'确认本张并下一张（Enter）')):
            control.setProperty('compact',True)
            control.setToolTip(hint)

        self.import_button=button('导入 ZIP',self.choose_import)
        self.image_import_button=button('导入图片',self.choose_images)
        self.video_import_button=button('视频抽帧',self.choose_video)
        self.open_button=button('打开项目',self.choose_project)
        self.auto_button=button('开始自动标注',self.toggle_auto)
        self.export_button=button('导出标注',self.choose_export)
        for group in ((self.import_button,self.image_import_button,self.video_import_button,self.open_button),
                      (self.auto_button,self.export_button)):
            for item in group:
                item.setProperty('compact',True)
                toolbar.addWidget(item)
            toolbar.addSpacing(8)
        self.export_button.setToolTip('导出图片、JSON 和 TXT')
        toolbar.addStretch()
        for item in (self.prev,self.next,self.confirm):
            toolbar.addWidget(item)
        layout.addWidget(toolbar_shell)
        split=QSplitter(Qt.Horizontal);layout.addWidget(split,1)
        left=QWidget();left.setMinimumWidth(200);left_layout=QVBoxLayout(left);left_layout.setContentsMargins(10,12,10,10);left_layout.setSpacing(8)
        left.setObjectName('workspace_sidebar')
        left_layout.addWidget(label('图片队列','section'))
        self.search=QLineEdit();self.search.setPlaceholderText('按图片名搜索');self.search.setAccessibleName('按图片名称搜索');left_layout.addWidget(self.search)
        self.filter=HoverComboBox()
        for text,value in [('全部图片','all'),('待处理 / 待复核','review'),('已复核','reviewed'),('预标注失败','error'),('已排除','excluded')]:self.filter.addItem(text,value)
        self.filter.setAccessibleName('图片复核状态筛选');left_layout.addWidget(self.filter)
        self.model=ImageList(self);self.proxy=ImageFilter(self);self.proxy.setSourceModel(self.model);self.proxy.setDynamicSortFilter(False)
        self.list=ImageQueueView();self.list.exclusion_requested.connect(self.toggle_image_exclusion);self.list.setModel(self.proxy);self.list.setUniformItemSizes(True);self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setAccessibleName('导入图片与复核状态列表');left_layout.addWidget(self.list,1)
        self.project_label=label('项目自动保存在本地','muted',True)
        left_layout.addWidget(self.project_label)
        self.stats=label('0 张图片','muted',True);left_layout.addWidget(self.stats);split.addWidget(left)
        middle=QWidget();middle_layout=QVBoxLayout(middle);middle_layout.setContentsMargins(4,0,4,0)
        tools=QHBoxLayout();self.select_button=button('选择 / 拖动  V',lambda:self.set_tool('select'))
        self.draw_button=button('画圆  D',lambda:self.set_tool('draw'))
        for b in (self.select_button,self.draw_button):b.setCheckable(True);tools.addWidget(b)
        self.select_button.setChecked(True)
        self.zoom=label('','muted')

        self.canvas=CircleCanvas()
        middle_layout.addWidget(self.canvas,1)
        self.empty_canvas=label('导入图片或打开项目以开始标注','empty_canvas',True)
        self.empty_canvas.setAlignment(Qt.AlignCenter)
        self.empty_canvas.setAttribute(Qt.WA_TransparentForMouseEvents)
        empty_layout=QVBoxLayout(self.canvas)
        empty_layout.setContentsMargins(0,0,0,0)
        empty_layout.addWidget(self.empty_canvas)
        self.caption=label('','muted',True)
        footer=QHBoxLayout()
        footer.addWidget(self.caption,1)
        footer.addWidget(self.zoom)
        middle_layout.addLayout(footer)
        split.addWidget(middle)
        right=QWidget();right.setMinimumWidth(235);right.setMaximumWidth(320);right_layout=QVBoxLayout(right);right_layout.setContentsMargins(12,12,12,12);right_layout.setSpacing(8)
        right.setObjectName('workspace_sidebar')
        right_layout.addWidget(label('标注工具','section'));self.selection_label=label('未选择圆圈','muted',True);right_layout.addWidget(self.selection_label)
        self.category=HoverComboBox()
        for identity,name in enumerate(MODES['snooker']):
            self.category.addItem(CLASS_LABELS[name],identity)
        self.category.addItem('其他（非台球）',-1)
        self.category.setAccessibleName('圆圈类别')
        form=QFormLayout();form.setRowWrapPolicy(QFormLayout.WrapLongRows);form.setSpacing(14);form.setLabelAlignment(Qt.AlignLeft);form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow);self.category.setMinimumHeight(38);form.addRow('类别',self.category)
        right_layout.addLayout(tools)
        right_layout.addLayout(form)
        divider=QFrame()
        divider.setObjectName('workspace_divider')
        divider.setFixedHeight(1)
        right_layout.addWidget(divider)
        right_layout.addWidget(label('自动预标注','section'))
        self.threshold=EditorSpinBox();self.threshold.setFocusPolicy(Qt.ClickFocus);self.threshold.setRange(.05,.95);self.threshold.setSingleStep(.05);self.threshold.setValue(.25);self.threshold.setDecimals(2)
        self.threshold.setAccessibleName('自动标注置信度门槛');threshold_form=QFormLayout();threshold_form.setRowWrapPolicy(QFormLayout.WrapLongRows);threshold_form.addRow('置信度门槛',self.threshold);right_layout.addLayout(threshold_form)
        self.threshold.setToolTip('自动标注会跳过已修改或已复核的图片')
        divider=QFrame()
        divider.setObjectName('workspace_divider')
        divider.setFixedHeight(1)
        right_layout.addWidget(divider)
        right_layout.addWidget(label('导出设置','section'))
        self.review_only=QCheckBox('仅导出已复核图片');self.review_only.setChecked(True);right_layout.addWidget(self.review_only)
        self.review_only.setToolTip('已复核且无标注的图片会附带空 TXT')
        right_layout.addStretch()
        right_scroll=QScrollArea();right_scroll.setObjectName('annotation_properties');right_scroll.setWidgetResizable(True);right_scroll.setFrameShape(QScrollArea.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff);right_scroll.setMinimumWidth(245);right_scroll.setMaximumWidth(320)
        right_scroll.setWidget(right)
        split.addWidget(right_scroll);split.setSizes([250,860,270]);split.setStretchFactor(1,1)
        progress_row=QHBoxLayout();self.progress=QProgressBar();self.progress.setRange(0,1);self.progress.setValue(0);self.progress.setFormat('等待导入')
        self.cancel=button('取消当前任务',self.cancel_task);self.cancel.setVisible(False);progress_row.addWidget(self.progress,1);progress_row.addWidget(self.cancel);layout.addLayout(progress_row)
        self.statusBar().showMessage('项目与图片保存在本地')
        self.search.textChanged.connect(self.update_filter);self.filter.currentIndexChanged.connect(self.update_filter)
        self.list.selectionModel().currentChanged.connect(self.open_index)
        self.canvas.edited.connect(self.save_manual);self.canvas.edit_started.connect(self.begin_edit)
        self.canvas.selected.connect(self.update_inspector);self.canvas.zoom_changed.connect(self.update_zoom_label)
        self.category.currentIndexChanged.connect(self.change_category)
        self.canvas.mode_changed.connect(lambda mode:(self.select_button.setChecked(mode=='select'),self.draw_button.setChecked(mode=='draw')))
        for key,callback in [('Ctrl+Z',self.canvas.undo),('Ctrl+Shift+Z',self.canvas.redo),('A',lambda:self.navigate(-1)),('E',lambda:self.navigate(1)),('Return',self.review_next)]:
            for target in (self.canvas,self.list):
                shortcut=QShortcut(QKeySequence(key),target,activated=callback);shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        focus_order=(self.import_button,self.image_import_button,self.video_import_button,self.open_button,
                     self.auto_button,self.export_button,self.prev,self.next,self.confirm,self.search,self.filter,self.list,
                     self.canvas,self.select_button,self.draw_button,self.category,self.threshold,
                     self.review_only)
        for first,second in zip(focus_order,focus_order[1:]):
            QWidget.setTabOrder(first,second)
        self.update_inspector(-1);self.update_controls()
        self.ensure_training_panel()
        if project:self.load_project(project)

    def error(self,text):
        self.statusBar().showMessage(text);QMessageBox.warning(self,'操作未完成',text)

    def set_tool(self,mode):
        self.canvas.finish_drag();self.canvas.set_mode(mode)
        self.select_button.setChecked(mode=='select');self.draw_button.setChecked(mode=='draw')

    def update_zoom_label(self, text):
        self.zoom.setText(text if text.endswith('%') else '')

    def update_filter(self,*_):
        if not self.loading and not self.flush():return
        self.proxy.query=self.search.text();self.proxy.status=self.filter.currentData()
        previous_loading=self.loading;self.loading=True
        self.proxy.invalidateFilter()
        self.loading=previous_loading
        if self.loading:return
        index=self.list.currentIndex()
        if index.isValid():
            self.open_index(index)
        elif self.proxy.rowCount():
            self.list.setCurrentIndex(self.proxy.index(0,0))
        else:
            self.clear_canvas('没有符合条件的图片，请调整搜索或筛选。')
        self.update_controls()

    def clear_canvas(self, message):
        self.current=None
        self.dirty=False
        self.canvas.clear()
        self.zoom.clear()
        self.caption.clear()
        self.empty_canvas.setText(message)
        self.empty_canvas.show()
        self.update_controls()

    def running(self):return self.process is not None and self.process.state()!=QProcess.NotRunning

    def busy(self):return self.running() or self.task is not None and self.task.isRunning()

    def update_controls(self):
        busy=self.busy()
        active_images=any(not row['excluded'] for row in self.model.rows)
        pending=any(not row['excluded'] and row['status'] in ('pending','error')
                    for row in self.model.rows)
        for control in (self.import_button,self.image_import_button,self.video_import_button,self.open_button):
            control.setEnabled(not busy)
        self.export_button.setEnabled(active_images and not busy)
        running=self.running()
        self.auto_button.setEnabled(self.task is None and (running or pending))
        self.auto_button.setText('暂停自动标注' if running else '开始自动标注')
        self.threshold.setEnabled(not busy)
        index=self.list.currentIndex()
        current_visible=index.isValid() and index.data(Qt.UserRole)==self.current
        has_next=current_visible and index.row()+1<self.proxy.rowCount()
        self.prev.setEnabled(current_visible and index.row()>0)
        self.next.setEnabled(has_next)
        self.confirm.setEnabled(current_visible and not index.data(Qt.UserRole+2))
        self.confirm.setText('确认并下一张' if has_next else '确认复核')

    def update_stats(self):
        if not self.project:return
        counts=self.project.counts();total=sum(counts.values());reviewed=counts.get('reviewed',0)
        excluded = sum(bool(row.get('excluded')) for row in self.model.rows)
        self.stats.setText(f'共 {total} 张  ·  已复核 {reviewed}  ·  已排除 {excluded}\n待预标注 {counts.get("pending",0)}  ·  待复核 {counts.get("auto",0)+counts.get("edited",0)}  ·  失败 {counts.get("error",0)}')

    def load_project(self,root):
        project=Project(root);project.upgrade_snooker();self.project=project;self.current=None;self.dirty=False;self.loading=True
        self.search.clear();self.filter.setCurrentIndex(0)
        self.canvas.clear();self.model.load(project);self.proxy.invalidateFilter();self.canvas.class_names=project.classes
        self.category.blockSignals(True);self.category.clear()
        for n,name in enumerate(project.classes):self.category.addItem(CLASS_LABELS[name],n)
        self.category.addItem('其他（非台球）',-1)
        self.category.blockSignals(False);self.canvas.class_id=0;self.loading=False
        self.project_label.setText('项目：'+project.root.name)
        self.project_label.setToolTip('标注修改会自动保存到本地项目')
        self.update_stats();self.update_controls()
        self.progress.setRange(0,1);self.progress.setValue(1);self.progress.setFormat(f'项目已恢复 · {self.model.rowCount()} 张图片')
        if self.proxy.rowCount():
            self.list.setCurrentIndex(self.proxy.index(0,0))
        else:
            self.clear_canvas('队列中没有可标注图片。可导入图片或查看“已排除”。')

    def ensure_training_panel(self):
        if self.training_panel is None:
            from src.trainer.window import TrainingPanel
            self.training_panel = TrainingPanel(self.tabs, before_sync=self.flush,
                                                current_project=lambda:self.project.root if self.project else None)
            self.tabs.addTab(self.training_panel, '模型训练')
            self.training_panel.reload_requested.connect(self.reload_latest_model)

    def open_training(self):
        if not self.flush():
            return
        self.ensure_training_panel()
        self.tabs.setCurrentWidget(self.training_panel)
        self.training_panel.refresh()

    def reload_latest_model(self, path):
        if self.task is not None:
            self.pending_model_reload = path
            self.statusBar().showMessage('当前任务结束后将加载本次训练的模型')
            return
        if self.running():
            self.pending_model_reload = path
            self.pause_auto()
            return
        if not self.flush():
            return
        self.use_trained_model(path)
        if self.active_model != Path(path):
            return
        self.tabs.setCurrentIndex(0)
        if self.project is None:
            self.clear_canvas('已加载最新模型，请导入图片进行识别')
            self.statusBar().showMessage('已加载最新模型')
            return
        source = self.project
        destination = ROOT/'data'/'annotation_projects'/(
            datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6] + '_reload')
        self.reloaded_project = None
        self.start_task(lambda progress,cancel: source.recognition_copy(destination, progress, cancel), 'reload')

    def use_trained_model(self, path):
        try:
            if self.running():
                self.pause_auto()
            select_model(path)
            self.active_model = Path(path)
            self.statusBar().showMessage('已加载训练模型，将使用新模型识别图片')
        except Exception as exc:
            self.error(str(exc))

    def choose_project(self):
        if not self.flush():return
        root=QFileDialog.getExistingDirectory(self,'选择已有标注项目目录',str(ROOT/'data'/'annotation_projects'))
        if not root:return
        try:self.load_project(root)
        except Exception as exc:self.error(str(exc))

    def choose_import(self):
        paths,_=QFileDialog.getOpenFileNames(self,'导入一个或多个图片 ZIP','','ZIP 压缩包 (*.zip)')
        if paths:self.import_paths(paths)

    def choose_images(self):
        paths,_=QFileDialog.getOpenFileNames(self,'导入单张或多张图片','','图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)')
        if paths:self.import_paths(paths,kind='images')

    def choose_video(self):
        path,_=QFileDialog.getOpenFileName(self,'选择本地视频','','视频 (*.mp4 *.mov *.mkv *.avi *.m4v *.webm);;所有文件 (*)')
        if not path:return
        dialog=QDialog(self);dialog.setWindowTitle('视频代表性抽帧');form=QFormLayout(dialog)
        hint=label('按时间分段，优先选清晰且与已选画面不同的帧；近似画面会跳过。\n不会逐帧导入，实际数量可能小于上限。快速击球可能遗漏，抽帧后仍需人工检查。','muted',True)
        form.addRow(hint)
        limit=QSpinBox();limit.setRange(1,500);limit.setValue(100);limit.setSuffix(' 张')
        interval=QDoubleSpinBox();interval.setRange(.1,60);interval.setDecimals(1);interval.setValue(1.);interval.setSuffix(' 秒')
        form.addRow('最多导入',limit);form.addRow('候选采样间隔',interval)
        form.addRow(label('间隔越小，候选越密、分析越慢；长视频仍需扫描解码。','muted',True))
        actions=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Ok).setText('开始精选抽帧');actions.button(QDialogButtonBox.Cancel).setText('取消')
        actions.accepted.connect(dialog.accept);actions.rejected.connect(dialog.reject);form.addRow(actions)
        if dialog.exec_()==QDialog.Accepted:
            self.import_paths([path],kind='video',max_frames=limit.value(),interval=interval.value())

    def import_paths(self,paths,kind='zip',**options):
        if self.busy() or not self.flush():return
        if not self.project:
            root=ROOT/'data'/'annotation_projects'/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6])
            try:self.load_project(Project.create(root,'snooker').root)
            except Exception as exc:self.error(str(exc));return
        project=self.project
        if kind=='video':
            operation=lambda progress,cancel:project.import_video(paths[0],progress=progress,cancelled=cancel,**options)
        elif kind=='images':
            operation=lambda progress,cancel:project.import_images(paths,progress,cancel)
        else:
            operation=lambda progress,cancel:project.import_zips(paths,progress,cancel)
        self.start_task(operation,'import')

    def start_task(self,function,kind):
        self.task=Task(function,self);self.task_kind=kind;self.task_succeeded=False;self.progress.setRange(0,0)
        self.task.progress.connect(lambda n,text:(self.progress.setFormat(text),self.statusBar().showMessage(text)))
        self.task.result.connect(self.task_result);self.task.failed.connect(self.task_failed)
        self.task.finished.connect(self.task_finished);self.cancel.setVisible(True)
        self.task.start();self.update_controls()

    def task_result(self,result):
        self.task_succeeded=True
        if self.task_kind == 'reload':
            self.reloaded_project = result
            return
        if self.task_kind=='import':
            self.statusBar().showMessage(f'导入完成：新增 {result["added"]} 张，恢复 {result.get("restored",0)} 张，重复 {result["duplicates"]} 张，跳过 {result["skipped"]} 项')
            if not result['added'] and not result.get('restored') and not result['duplicates'] and not result['errors']:
                self.statusBar().showMessage('没有导入图片，请检查素材格式或调整视频抽帧设置')
            if result['errors']:self.error('部分图片无法导入：\n'+'\n'.join(result['errors'][:8]))
            self.start_auto_after_import=result['added']>0 or result.get('restored',0)>0
        else:self.statusBar().showMessage(f'导出完成：{result["images"]} 组同名图片 + JSON + TXT')

    def task_failed(self,message):
        self.start_auto_after_import=False;self.error(message) if not self.close_pending else None

    def task_finished(self):
        kind=self.task_kind;self.task.deleteLater();self.task=None;self.cancel.setVisible(False)
        self.progress.setRange(0,1)
        self.progress.setValue(int(self.task_succeeded))
        self.progress.setFormat('已保存到本地' if self.task_succeeded else '任务未完成')
        if kind == 'reload' and self.reloaded_project:
            self.search.clear()
            self.filter.setCurrentIndex(0)
            self.load_project(self.reloaded_project)
        if kind=='import':
            current=self.current;self.loading=True
            # Imported/restored pictures must not remain hidden by a stale filter.
            self.search.clear();self.filter.setCurrentIndex(0)
            self.model.load(self.project);self.proxy.invalidateFilter();self.loading=False
            position=self.model.positions.get(current,0)
            target=self.proxy.mapFromSource(self.model.index(position,0))
            if not target.isValid() and self.proxy.rowCount():
                target=self.proxy.index(0,0)
            if target.isValid():
                self.list.setCurrentIndex(target)
            else:
                self.clear_canvas('还没有可标注的图片，请导入图片或查看“已排除”。')
        self.update_stats();self.update_controls()
        if self.close_pending:self.close()
        elif self.resume_pending_model_reload():
            self.start_auto_after_import=False
        elif kind == 'reload' and self.reloaded_project:
            QTimer.singleShot(0, self.toggle_auto)
        elif kind=='import' and getattr(self,'start_auto_after_import',False):
            self.start_auto_after_import=False;QTimer.singleShot(0,self.toggle_auto)

    def cancel_task(self):
        if self.task:self.task.cancelled.set();self.statusBar().showMessage('正在停止，已完成的图片会保留…')

    def open_index(self,index,previous=QModelIndex()):
        if self.loading or not index.isValid():return
        identity=index.data(Qt.UserRole)
        if identity==self.current:
            self.update_controls()
            return
        if not self.flush():
            self.loading=True
            old=self.model.positions.get(self.current)
            if old is not None:self.list.setCurrentIndex(self.proxy.mapFromSource(self.model.index(old,0)))
            self.loading=False;return
        try:
            row=self.project.image(identity)
            self.canvas.load(self.project.root/'images'/row['file'],row['circles']);self.current=identity
            self.empty_canvas.hide()
            self.caption.setText(f'{row["name"]}  ·  {row["width"]} × {row["height"]}  ·  {STATUSES[row["status"]]}  ·  {len(row["circles"])} 个圆圈')
            self.dirty=False;self.update_controls()
            if row['error']:self.statusBar().showMessage('此图预标注失败，可直接手动标注：'+row['error'])
        except Exception as exc:
            self.loading=True
            old=self.model.positions.get(self.current)
            if old is not None:self.list.setCurrentIndex(self.proxy.mapFromSource(self.model.index(old,0)))
            self.loading=False;self.error(str(exc))

    def begin_edit(self):
        if self.current is None:return
        try:self.project.begin_edit(self.current);self.refresh_row(self.current)
        except Exception as exc:
            if self.running():self.pause_auto()
            self.error('暂时无法保存，请检查磁盘后再继续：'+str(exc))
        self.dirty=True

    def save_manual(self,circles):
        if self.current is None:return
        self.dirty=True
        try:
            self.project.save_manual(self.current,circles);self.dirty=False;self.refresh_row(self.current)
            self.update_controls()
            self.statusBar().showMessage('修改已自动保存 · 本张需重新确认复核')
        except Exception as exc:self.error('修改尚未保存：'+str(exc))

    def flush(self):
        self.canvas.finish_drag()
        if self.dirty:self.save_manual(self.canvas.circles)
        return not self.dirty

    def refresh_row(self,identity):
        self.model.refresh(self.project,identity);self.update_stats()
        if identity==self.current:
            row=self.project.image(identity)
            self.caption.setText(f'{row["name"]}  ·  {row["width"]} × {row["height"]}  ·  {STATUSES[row["status"]]}  ·  {len(row["circles"])} 个圆圈')

    def update_inspector(self,index):
        valid=0<=index<len(self.canvas.circles)
        self.selection_label.setText(f'圆圈 {index+1} / {len(self.canvas.circles)}  ·  '+('自动预标注' if self.canvas.circles[index].get('origin')=='auto' else '人工修改') if valid else '未选择圆圈')
        if valid:
            self.canvas.class_id=self.canvas.circles[index]['class_id']
            self.category.blockSignals(True)
            identity = self.canvas.circles[index]['class_id']
            if identity == -2 and self.category.findData(-2) < 0:
                self.category.addItem('待分类（请选择具体颜色）', -2)
            self.category.setCurrentIndex(self.category.findData(identity))
            self.category.blockSignals(False)

    def change_category(self,index):
        if index<0:return
        identity=self.category.itemData(index)
        self.canvas.class_id=identity
        if self.current is not None and self.canvas.selection>=0:self.canvas.replace_selected(class_id=identity)

    def toggle_image_exclusion(self, identity):
        if self.project is None or self.task is not None or not self.flush():
            return
        row = self.project.image(identity)
        excluded = not bool(row['excluded'])
        old_index = self.proxy.mapFromSource(self.model.index(self.model.positions[identity],0)).row()
        was_current = self.current == identity
        self.project.set_excluded(identity, excluded)
        self.loading = True
        self.model.refresh(self.project,identity)
        self.proxy.invalidateFilter()
        if was_current:
            self.current = None
            self.canvas.clear()
            self.dirty = False
            target = self.proxy.index(min(max(0,old_index),self.proxy.rowCount()-1),0) if self.proxy.rowCount() else QModelIndex()
        else:
            position = self.model.positions.get(self.current)
            target = self.proxy.mapFromSource(self.model.index(position,0)) if position is not None else QModelIndex()
        self.list.setCurrentIndex(target)
        self.loading = False
        if target.isValid() and was_current:
            self.open_index(target)
        elif self.current is None:
            self.clear_canvas('当前队列没有图片，可在“已排除”筛选中恢复。')
        self.update_stats()
        self.update_controls()
        self.statusBar().showMessage('图片已排除，可在“已排除”筛选中恢复。' if excluded else '图片已恢复到队列。')

    def navigate(self,offset):
        if self.current is None:return
        # Navigate in the visible filtered queue, not hidden rows.
        index=self.list.currentIndex();row=index.row()+offset
        if 0<=row<self.proxy.rowCount():self.list.setCurrentIndex(self.proxy.index(row,0))

    def review_next(self):
        if self.current is None or not self.flush():return
        identity=self.current
        if self.project.image(identity)["excluded"]:return
        try:
            self.project.review(identity);self.refresh_row(identity)
            self.statusBar().showMessage('本张已确认复核并保存')
            # Defer filter changes until an explicit review action: merely selecting
            # or dragging a circle must not switch the current image underneath it.
            if self.filter.currentData()!='review':self.navigate(1)
            else:
                row=max(0,self.list.currentIndex().row());self.loading=True
                self.proxy.invalidateFilter()
                if self.proxy.rowCount():self.list.setCurrentIndex(self.proxy.index(min(row,self.proxy.rowCount()-1),0))
                self.loading=False
                if self.proxy.rowCount():self.open_index(self.list.currentIndex())
                else:
                    self.clear_canvas("当前筛选中的图片已全部复核，可切回全部图片。")
        except Exception as exc:self.error(str(exc))

    def toggle_auto(self):
        if self.running():self.pause_auto();return
        if not self.project or self.task or not self.flush():return
        total=sum(self.project.counts().get(s,0) for s in ('pending','error'))
        if not total:self.statusBar().showMessage('全部图片已有预标注或人工修改；请直接复核，不会覆盖现有标注。');return
        self.last_model_error='';self.model_outcome=None;self.buffer=b'';self.process=QProcess(self)
        logs=ROOT/'logs'/'annotation_model';logs.mkdir(parents=True,exist_ok=True)
        self.process.setStandardErrorFile(str(logs/'worker.log'))
        self.process.readyReadStandardOutput.connect(self.read_model)
        self.process.finished.connect(self.model_finished)
        self.process.errorOccurred.connect(self.model_process_error)
        self.progress.setRange(0,0);self.progress.setFormat('正在加载本地台球模型…')
        self.process.start(sys.executable,[str(ROOT/'scripts'/'annotation_worker.py'),'--project',str(self.project.root),'--model',str(self.active_model),'--confidence',str(self.threshold.value())])
        self.update_controls()

    def pause_auto(self):
        process=self.process
        if not process:return
        self.canvas.finish_drag();process.terminate();self.auto_button.setEnabled(False)
        self.statusBar().showMessage('正在暂停，已完成的标注已保存…')
        QTimer.singleShot(3000,lambda:process.kill() if self.process is process and process.state()!=QProcess.NotRunning else None)

    def read_model(self):
        if not self.process:return
        self.buffer+=bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            try:message=json.loads(line)
            except (ValueError,UnicodeDecodeError):continue
            kind=message.get('kind')
            if kind=='ready':self.progress.setRange(0,max(1,message['total']));self.progress.setValue(0);self.progress.setFormat('正在逐张预标注 %v / %m')
            elif kind=='image':
                self.progress.setValue(message['completed']);identity=message['id'];self.refresh_row(identity)
                if message['applied'] and identity==self.current and not self.canvas.drag and not self.dirty:
                    # Preserve view zoom when updating proposals in the current image.
                    self.canvas.circles=self.project.image(identity)['circles'];self.canvas.select(-1)
                if message.get('error'):self.statusBar().showMessage('部分图片预标注失败，可手动修改或稍后重试')
            elif kind=='error':self.last_model_error=message['error']
            elif kind=='done':
                self.model_outcome=message['paused']
                self.statusBar().showMessage('自动标注已暂停，可继续' if message['paused'] else '自动预标注完成，请逐张检查并确认复核')

    def model_process_error(self,error):
        if error==QProcess.FailedToStart:self.last_model_error='模型进程未能启动，请检查 Python 环境；仍可手动画圈';self.model_finished(-1,0)

    def model_finished(self,code,status):
        if not self.process:return
        self.read_model();process=self.process;self.process=None;process.deleteLater()
        self.progress.setRange(0,1);self.progress.setValue(1);self.progress.setFormat('已完成预标注 · 请逐张复核' if getattr(self,'model_outcome',None) is False and code==0 else '预标注已暂停 · 结果已保存')
        self.update_stats();self.update_controls()
        if self.last_model_error and not self.close_pending:self.error('自动标注未完成：'+self.last_model_error+'\n可直接手动画圈后确认复核。')
        elif code not in (0,15,-15,9,-9) and not self.close_pending:self.error('自动标注进程中断，已完成图片已保存。可重新继续或手动标注。')
        if self.close_pending:self.close()
        else:
            self.resume_pending_model_reload()

    def resume_pending_model_reload(self):
        path=self.pending_model_reload
        if path is None:
            return False
        self.pending_model_reload=None
        QTimer.singleShot(0, lambda: self.reload_latest_model(path))
        return True

    def choose_export(self):
        if not self.project or self.busy() or not self.flush():return
        counts = self.project.counts()
        if not sum(counts.values()):
            self.statusBar().showMessage('请先导入图片，再导出标注')
            return
        reviewed = self.review_only.isChecked()
        include_all_confirmed = False
        current = self.project.image(self.current) if self.current is not None else None
        can_confirm_current = current is not None and not current['excluded']
        current_edited = can_confirm_current and current['status'] == 'edited'
        if reviewed and (not counts.get('reviewed', 0) or current_edited):
            prompt = QMessageBox(self)
            prompt.setWindowTitle('选择导出方式')
            prompt.setIcon(QMessageBox.Information)
            prompt.setText('当前有图片待复核，请选择导出方式。')
            prompt.setInformativeText('确认当前图片后，会保存其复核状态并导出已复核图片。也可直接导出全部图片，包含待复核标注。')
            confirm_current = None
            if can_confirm_current:
                confirm_current = prompt.addButton('确认当前图片并导出', QMessageBox.AcceptRole)
            export_all = prompt.addButton('导出全部图片（含待复核）', QMessageBox.ActionRole)
            cancel = prompt.addButton('返回检查', QMessageBox.RejectRole)
            prompt.setDefaultButton(cancel)
            prompt.exec_()
            chosen = prompt.clickedButton()
            if confirm_current is not None and chosen is confirm_current:
                try:
                    self.project.review(self.current)
                    self.refresh_row(self.current)
                    self.update_stats()
                except Exception as exc:
                    self.error(str(exc))
                    return
            elif chosen is export_all:
                reviewed = False
                include_all_confirmed = True
            else:
                return
        destination,_=QFileDialog.getSaveFileName(self,'导出 YOLO 图片与标签 ZIP','billiards_yolo.zip','ZIP 压缩包 (*.zip)',options=QFileDialog.DontConfirmOverwrite)
        if not destination:return
        if not destination.lower().endswith('.zip'):destination+='.zip'
        if Path(destination).exists():
            if QMessageBox.question(self,'替换导出文件','此 ZIP 已存在，是否用本次导出替换？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:return
        if not reviewed and not include_all_confirmed:
            result=QMessageBox.question(self,'包含未复核图片','未复核标注可能有漏标和误标。仍要导出全部图片吗？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No)
            if result!=QMessageBox.Yes:return
        project=self.project
        self.start_task(lambda progress,cancel:project.export(destination,reviewed,progress,cancel,overwrite=True),'export')

    def closeEvent(self,event):
        if self.training_panel is not None and not self.training_panel.can_close():
            self.tabs.setCurrentWidget(self.training_panel)
            event.ignore()
            return
        if not self.flush():event.ignore();return
        if self.busy():
            self.close_pending=True
            if self.task:self.task.cancelled.set()
            if self.running():self.pause_auto()
            self.statusBar().showMessage('正在结束后台任务并保存，完成后自动关闭…');event.ignore();return
        event.accept()
