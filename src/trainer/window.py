"""Integrated annotation-workbench training panel. Model work runs in a separate process."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import uuid

from PyQt5.QtCore import QProcess, QTimer, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QTextCursor
from PyQt5.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QToolButton,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget)

from src.annotator.window import STYLE, Task
from .data import TrainingPool
from src.annotator.model_selection import INCOMPLETE_RUN, available_models

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT/'data'/'training_workbench'


class TrainingPanel(QScrollArea):
    reload_requested = pyqtSignal(str)

    def __init__(self, parent=None, before_sync=None, current_project=None):
        super().__init__(parent)
        self.current_project = current_project
        self.before_sync = before_sync
        self.completion_dialog = None
        self.setStyleSheet(STYLE)
        self.pool = TrainingPool(WORKSPACE/'pool_snooker')
        self.task = None
        self.process = None
        self.preparing_training = False
        self.stop_requested = False
        self.validation_has_objects = True
        self.run_dir = None
        self.shared_validation = False
        self.completed_epochs = 0
        self.log_file = None
        self.model = ROOT/'models'/'billiards_v1.pt'
        self.epochs = 20
        self.imgsz = 640
        self.batch = 1
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        self.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16,14,16,16)
        layout.setSpacing(12)
        title = QLabel('模型训练')
        title.setObjectName('title')
        layout.addWidget(title)
        cards = QHBoxLayout()
        cards.setSpacing(12)
        layout.addLayout(cards)

        data_card = QFrame()
        data_card.setObjectName('panel')
        data_layout = QVBoxLayout(data_card)
        data_layout.setContentsMargins(18,14,18,16)
        data_layout.setSpacing(12)
        heading = QLabel('训练数据')
        heading.setObjectName('section')
        data_layout.addWidget(heading)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        data_layout.addWidget(self.summary)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)
        self.sync_button = QPushButton('同步已复核标注')
        self.import_button = QPushButton('导入 ZIP')
        self.export_data_button = QPushButton('导出训练包')
        self.export_data_button.setEnabled(False)
        self.export_data_button.setToolTip('等待确认目标软件与导出格式后开放')
        self.sync_button.clicked.connect(self.sync)
        self.import_button.clicked.connect(self.import_data)
        self.import_button.setToolTip('图片与同名 YOLO TXT，可附 JSON。同图的新标注会更新旧标注。')
        for button in (self.sync_button,self.import_button,self.export_data_button):
            toolbar.addWidget(button)
        data_layout.addLayout(toolbar)
        hint = QLabel('直接同步本地项目的已复核图片，无需导出 ZIP。修改标注后，请重新复核并同步。')
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        data_layout.addWidget(hint)
        if (WORKSPACE/'pool').is_dir():
            notice = QLabel('旧普通球记录需先补全具体颜色，再同步。')
            notice.setObjectName('muted')
            notice.setWordWrap(True)
            data_layout.addWidget(notice)
        cards.addWidget(data_card,1)

        training_card = QFrame()
        training_card.setObjectName('panel')
        training_layout = QVBoxLayout(training_card)
        training_layout.setContentsMargins(18,14,18,16)
        training_layout.setSpacing(12)
        heading = QLabel('训练进度')
        heading.setObjectName('section')
        training_layout.addWidget(heading)
        self.status = QLabel('请先同步标注或导入训练数据。')
        self.status.setWordWrap(True)
        training_layout.addWidget(self.status)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.start_button = QPushButton('开始训练')
        self.start_button.setObjectName('primary')
        self.stop_button = QPushButton('停止训练')
        self.stop_button.setToolTip('当前轮结束后保存模型并停止')
        self.start_button.clicked.connect(self.start_training)
        self.stop_button.clicked.connect(self.stop_training)
        controls.addWidget(self.start_button,2)
        controls.addWidget(self.stop_button,1)
        training_layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.setRange(0,100)
        self.progress.setValue(0)
        self.progress.setFormat('尚未开始')
        training_layout.addWidget(self.progress)
        cards.addWidget(training_card,1)

        results_card = QFrame()
        results_card.setObjectName('panel')
        results_layout = QVBoxLayout(results_card)
        results_layout.setContentsMargins(18,14,18,16)
        results_layout.setSpacing(8)
        heading = QLabel('训练结果')
        heading.setObjectName('section')
        results_layout.addWidget(heading)
        result_row = QHBoxLayout()
        result_row.setSpacing(10)
        self.reload_button = QPushButton('加载最新模型并返回标注')
        self.output_button = QPushButton('打开训练结果')
        self.reload_button.clicked.connect(self.reload_latest_model)
        self.output_button.clicked.connect(self.open_output)
        result_row.addWidget(self.reload_button)
        result_row.addWidget(self.output_button)
        result_row.addStretch()
        results_layout.addLayout(result_row)
        self.log_toggle = QToolButton()
        self.log_toggle.setText('查看训练日志')
        self.log_toggle.setCheckable(True)
        self.log_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.log_toggle.setArrowType(Qt.RightArrow)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.document().setMaximumBlockCount(1500)
        self.logs.setMinimumHeight(140)
        self.logs.hide()
        self.log_toggle.toggled.connect(self.toggle_logs)
        results_layout.addWidget(self.log_toggle, alignment=Qt.AlignLeft)
        results_layout.addWidget(self.logs)
        layout.addWidget(results_card)
        layout.addStretch()
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.poll_progress)
        self.refresh()

    def refresh(self):
        rows = self.pool.rows()
        objects = sum(row['objects'] for row in rows)
        sources = len({row['group'] for row in rows})
        rejections = sum(row.get('rejections', 0) for row in rows)
        self.summary.setText(
            f'{len(rows)} 张图片 · {objects} 个台球标注\n'
            f'{sources} 个来源 · {rejections} 处非台球修正'
        )
        busy = self.task is not None or self.process is not None
        for control in (self.sync_button,self.import_button):
            control.setEnabled(not busy)
        self.start_button.setEnabled(not busy and objects > 0)
        self.start_button.setText('正在训练…' if self.process is not None else '开始训练')
        self.reload_button.setEnabled(not busy and len(available_models()) > 1)
        can_stop = self.preparing_training or self.process is not None
        self.stop_button.setEnabled(can_stop and not self.stop_requested)
        self.stop_button.setText('取消准备' if self.preparing_training else '本轮结束后停止')
        self.output_button.setEnabled(self.run_dir is not None and self.run_dir.is_dir())

    def data_task(self, function):
        if self.task or self.process:
            return
        self.task = Task(function, self)
        self.task.progress.connect(lambda number,text: self.status.setText(text))
        failures = []
        self.task.failed.connect(failures.append)
        def show_result(report):
            message = (f'数据处理完成 · 新增 {report["added"]} 张 · 更新 {report.get("updated",0)} 张'
                       f' · 重复 {report["duplicates"]} 张 · 待复核 {report["pending"]} 张')
            if 'projects' in report:
                message += f' · 检查 {report["projects"]} 个项目 · 移出 {report["removed"]} 张'
            if report.get('conflicts'):
                message += f' · 同图标注差异 {report["conflicts"]} 处（以最近人工记录为准）'
            if not self.pool.rows():
                message += ' · 请在标注页确认复核，再重新同步'
            self.status.setText(message)
        self.task.result.connect(show_result)
        def finished():
            self.task.deleteLater()
            self.task = None
            self.progress.setRange(0, 100)
            self.progress.setValue(0 if failures else 100)
            self.progress.setFormat('数据处理未完成' if failures else '数据已就绪')
            self.refresh()
            if failures:
                self.fail(failures[0])
        self.task.finished.connect(finished)
        self.progress.setRange(0, 0)
        self.progress.setFormat('正在整理数据…')
        self.refresh()
        self.task.start()

    def sync(self):
        if self.before_sync is not None and not self.before_sync():
            return
        current = self.current_project() if self.current_project else None
        self.data_task(lambda progress,cancel: self.pool.sync(ROOT/'data'/'annotation_projects', progress,
                                                             extra_projects=(current,) if current else ()))

    def import_data(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择训练数据 ZIP', '', 'ZIP (*.zip)')
        if path:
            self.data_task(lambda progress,cancel: self.pool.import_zip(path, progress))

    def toggle_logs(self, visible):
        self.logs.setVisible(visible)
        self.log_toggle.setArrowType(Qt.DownArrow if visible else Qt.RightArrow)
        self.log_toggle.setText('收起训练日志' if visible else '查看训练日志')
        if visible:
            QTimer.singleShot(0, lambda: self.ensureWidgetVisible(self.logs))

    def start_training(self):
        if self.task or self.process:
            return
        if not self.model.is_file():
            self.fail('训练所需模型文件缺失，请检查安装目录中的 models 文件夹')
            return
        run_name = datetime.now().strftime('workbench_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
        dataset = WORKSPACE/'datasets'/run_name
        task = Task(lambda progress, cancel: self.pool.prepare(
            dataset, allow_single=True, progress=progress, cancelled=cancel), self)
        self.task = task
        self.preparing_training = True
        self.stop_requested = False
        self.progress.setRange(0, 0)
        self.status.setText('正在准备训练数据…')
        task.progress.connect(self.show_preparation_progress)
        report = {}
        failures = []
        task.result.connect(report.update)
        task.failed.connect(failures.append)

        def prepared():
            cancelled = task.cancelled.is_set()
            self.task = None
            self.preparing_training = False
            self.stop_requested = False
            task.deleteLater()
            if cancelled or failures:
                self.progress.setRange(0, 100)
                self.progress.setValue(0)
                self.progress.setFormat('已取消' if cancelled else '准备失败')
                self.refresh()
                if cancelled:
                    self.status.setText('已取消准备训练数据')
                else:
                    self.fail(failures[0])
                return
            self.launch_training(run_name, dataset, report)

        task.finished.connect(prepared)
        self.refresh()
        task.start()

    def show_preparation_progress(self, _number, message):
        if not self.stop_requested:
            self.status.setText(message)

    def launch_training(self, run_name, dataset, report):
        run_dir = ROOT/'runs'/'train'/run_name
        try:
            run_dir.mkdir(parents=True)
            (run_dir/INCOMPLETE_RUN).touch()
            self.log_file = (run_dir/'training.log').open('ab')
        except OSError as exc:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress.setFormat('准备失败')
            self.refresh()
            self.fail(str(exc))
            return
        self.run_dir = run_dir
        self.shared_validation = report['shared_validation']
        self.validation_has_objects = report['validation_objects'] > 0
        self.logs.clear()
        self.logs.appendPlainText(f'已生成 {report["detail_tiles"]} 张小球细节切片，保留球体原始像素。')
        if self.shared_validation:
            self.logs.appendPlainText('单图流程试训：训练与验证复用同一张图片，指标仅用于检查流程。')
        self.logs.appendPlainText(f'训练集 {report["train"]} 张，验证集 {report["val"]} 张。' +
            ('按来源划分。' if report['grouped'] else '单来源按图片划分，仅供流程试训。'))
        if not self.validation_has_objects:
            self.logs.appendPlainText('验证集没有台球标注，本次无法评估台球识别准确度。')
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.training_finished)
        self.process.errorOccurred.connect(self.process_error)
        args = [str(ROOT/'scripts'/'train_billiards.py'), '--data', str(dataset/'data.yaml'),
                '--model', str(self.model), '--name', run_name, '--epochs', str(self.epochs),
                '--imgsz', str(self.imgsz), '--batch', str(self.batch),
                '--stop-file', str(self.run_dir/'stop.request'), '--exist-ok']
        self.completed_epochs = 0
        self.progress.setRange(0, self.epochs)
        self.progress.setFormat('%p%')
        self.progress.setValue(0)
        self.status.setText('正在加载模型并开始训练，首轮需要等待…')
        self.process.start(sys.executable, ['-u'] + args)
        self.timer.start()
        self.refresh()

    def read_output(self):
        if self.process:
            raw = bytes(self.process.readAllStandardOutput())
            if self.log_file:
                self.log_file.write(raw)
                self.log_file.flush()
            bar = self.logs.verticalScrollBar()
            old_position = bar.value()
            follow_output = old_position >= bar.maximum()-2
            cursor = self.logs.textCursor()
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(raw.decode('utf-8', errors='replace').replace('\r','\n'))
            bar.setValue(bar.maximum() if follow_output else old_position)

    def poll_progress(self):
        path = self.run_dir/'results.csv'
        if path.exists():
            try:
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                if rows:
                    row = {key.strip():value.strip() for key,value in rows[-1].items()}
                    epoch = int(float(row['epoch']))
                    self.completed_epochs = epoch
                    self.progress.setValue(epoch)
                    if self.stop_requested:
                        return
                    if self.shared_validation:
                        self.status.setText(f'单图试训已完成第 {epoch} / {self.epochs} 轮 · 训练与验证复用同图')
                    elif not self.validation_has_objects:
                        self.status.setText(f'已完成第 {epoch} / {self.epochs} 轮 · 验证集无台球标注')
                    else:
                        self.status.setText(f'已完成第 {epoch} / {self.epochs} 轮 · 验证 mAP50 {row.get("metrics/mAP50(B)","等待验证")}')
            except (OSError, csv.Error, ValueError, KeyError, AttributeError):
                pass

    def stop_training(self):
        if self.stop_requested:
            return
        if self.preparing_training:
            self.task.cancelled.set()
            self.status.setText('正在取消准备…')
        elif self.process:
            try:
                (self.run_dir/'stop.request').touch()
            except OSError as exc:
                self.fail(f'无法请求停止训练：{exc}')
                return
            self.status.setText('已请求停止，当前轮结束后保存模型。请保持窗口打开。')
        else:
            return
        self.stop_requested = True
        self.refresh()

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.training_finished(-1, QProcess.CrashExit)

    def training_finished(self, code, exit_status):
        completed_model = None
        if self.process is None:
            return
        self.read_output()
        self.poll_progress()
        self.process.deleteLater()
        self.process = None
        self.timer.stop()
        self.stop_requested = False
        if self.log_file:
            self.log_file.close()
            self.log_file = None
        model = self.run_dir/'weights'/'best.pt'
        if code == 0 and exit_status == QProcess.NormalExit and model.is_file():
            try:
                (self.run_dir/INCOMPLETE_RUN).unlink(missing_ok=True)
            except OSError as exc:
                self.refresh()
                self.fail(f'训练权重已保存，但无法完成发布：{exc}')
                return
            stopped = (self.run_dir/'stop.request').exists()
            target = self.epochs
            completed = self.completed_epochs
            if stopped:
                message = f'训练已停止并保存模型（已完成 {completed}/{target} 轮）'
            elif completed < target:
                message = f'训练已提前完成（{completed}/{target} 轮），连续多轮验证指标未提升，最佳模型已保存'
            else:
                message = f'训练完成（{completed}/{target} 轮），best.pt 已保存'
            if self.shared_validation:
                message += ' · 单图流程试训，训练与验证复用同图'
            elif not self.validation_has_objects:
                message += ' · 验证集无台球标注，无法评估识别准确度'
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            self.progress.setFormat(f'任务已结束 · 实际完成 {completed}/{target} 轮 · %p%')
            self.status.setText(message + ' · 可加载最新模型回到标注')
            self.reload_button.setText('加载最新模型并返回标注')
            self.reload_button.setObjectName('primary')
            self.reload_button.style().unpolish(self.reload_button)
            self.reload_button.style().polish(self.reload_button)
            completed_model = model
        else:
            self.status.setText('训练未完成，详细原因见下方日志和结果目录中的 training.log')
        self.refresh()
        if completed_model is not None:
            self.show_training_complete(completed_model)

    def show_training_complete(self, model):
        dialog = QMessageBox(self)
        dialog.setWindowTitle('训练完成')
        dialog.setIcon(QMessageBox.Information)
        dialog.setText('训练已完成，模型已保存。')
        dialog.setInformativeText('点击确定，加载本次模型并返回图片标注页面重新识别。原人工标注会保留。')
        confirm = dialog.addButton('确定，加载模型并返回标注', QMessageBox.AcceptRole)
        dialog.setDefaultButton(confirm)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.buttonClicked.connect(lambda button: self.reload_requested.emit(str(model)) if button is confirm else None)
        self.completion_dialog = dialog
        dialog.open()

    def reload_latest_model(self):
        models = available_models()
        if self.task or self.process or len(models) < 2:
            return
        self.reload_requested.emit(str(models[1]))

    def open_output(self):
        if self.run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    def fail(self, message):
        self.status.setText(message)
        self.log_toggle.setChecked(True)
        QMessageBox.warning(self, '模型训练', message)

    def can_close(self):
        if self.process:
            self.stop_training()
            return False
        if self.preparing_training:
            self.stop_training()
            return False
        if self.task:
            self.status.setText('正在整理数据，请完成后再关闭')
            return False
        return True

    def closeEvent(self, event):
        if self.can_close():
            event.accept()
        else:
            event.ignore()
