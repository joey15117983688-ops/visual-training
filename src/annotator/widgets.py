"""Consistent desktop dropdowns with pointer hover and keyboard selection."""
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import QComboBox, QListView, QStyleFactory, QStyledItemDelegate


class HoverComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Use a Qt item view on macOS too, so native menus cannot hide hover styles.
        self.popup_style = QStyleFactory.create('Fusion')
        self.setStyle(self.popup_style)
        view = QListView(self)
        view.setStyle(self.popup_style)
        view.setStyleSheet("""
            QListView { background: #18293d; color: #e5edf8;
                        border: 1px solid #506b82; outline: 0; }
            QListView::item { height: 34px; padding: 0 12px; border: none; }
            QListView::item:selected, QListView::item:hover {
                background: #176b64; color: white;
            }
        """)
        view.setMouseTracking(True)
        view.viewport().setAttribute(Qt.WA_Hover, True)
        view.entered.connect(view.setCurrentIndex)
        self.setView(view)
        # Use the same row geometry for text and highlight on macOS.
        view.setItemDelegate(QStyledItemDelegate(view))
        self.setStyleSheet("QComboBox { combobox-popup: 0; }")
        self.setMaxVisibleItems(10)

    def showPopup(self):
        # Long legacy 'unclassified' labels should fit without truncation.
        width = max((self.fontMetrics().horizontalAdvance(self.itemText(i))
                     for i in range(self.count())), default=0) + 52
        self.view().setMinimumWidth(min(max(width,self.width()),self.screen().availableGeometry().width()-32))
        for row in range(self.count()):
            self.setItemData(row, QSize(width, 34), Qt.SizeHintRole)
        super().showPopup()


from PyQt5.QtCore import QEvent, QRect, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QPen
from PyQt5.QtWidgets import QStyleOptionViewItem, QStyle, QToolTip


def close_rect(rect):
    return QRect(rect.right()-37, rect.center().y()-17, 34, 34)


class QueueDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item,index)
        title, _, status = item.text.partition('\n')
        item.text = ''
        item.widget.style().drawControl(QStyle.CE_ItemViewItem,item,painter,item.widget)
        rect = close_rect(item.rect)
        text_left = item.rect.left() + 14
        text_width = max(0, rect.left() - text_left - 6)
        line_height = item.fontMetrics.height()
        top = item.rect.center().y() - line_height
        painter.save()
        painter.setFont(item.font)
        for line,text in enumerate((title,status)):
            painter.setPen(QColor('#e5edf8' if line == 0 else '#b6c8df'))
            text_rect = QRect(text_left, top + line*line_height, text_width, line_height)
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter,
                             item.fontMetrics.elidedText(text, Qt.ElideRight, text_width))
        painter.restore()
        hovered = rect.contains(item.widget.viewport().mapFromGlobal(QCursor.pos()))
        painter.save()
        painter.setRenderHint(painter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor('#613b44' if hovered else '#263c54'))
        painter.drawRoundedRect(rect.adjusted(3,3,-3,-3),5,5)
        painter.setPen(QPen(QColor('#fda4af' if hovered else '#b6c8df'),1.5))
        if index.data(Qt.UserRole+2):
            painter.drawText(rect,Qt.AlignCenter,'↶')
        else:
            center = rect.center()
            painter.drawLine(center.x()-4,center.y()-4,center.x()+4,center.y()+4)
            painter.drawLine(center.x()-4,center.y()+4,center.x()+4,center.y()-4)
        painter.restore()


class ImageQueueView(QListView):
    exclusion_requested = pyqtSignal(int)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setItemDelegate(QueueDelegate(self))
        self.close_press = None

    def mousePressEvent(self,event):
        index = self.indexAt(event.pos())
        if event.button()==Qt.LeftButton and index.isValid() and close_rect(self.visualRect(index)).contains(event.pos()):
            self.close_press = index.data(Qt.UserRole)
            event.accept()
            return
        self.close_press = None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self,event):
        if self.close_press is not None and event.button()==Qt.LeftButton:
            identity = self.close_press
            self.close_press = None
            index = self.indexAt(event.pos())
            if index.isValid() and index.data(Qt.UserRole)==identity and close_rect(self.visualRect(index)).contains(event.pos()):
                self.exclusion_requested.emit(identity)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self,event):
        super().mouseMoveEvent(event)
        self.viewport().update()

    def viewportEvent(self,event):
        if event.type()==QEvent.ToolTip:
            index = self.indexAt(event.pos())
            if index.isValid() and close_rect(self.visualRect(index)).contains(event.pos()):
                text = '恢复图片' if index.data(Qt.UserRole+2) else '排除此图片（Delete）'
                QToolTip.showText(event.globalPos(),text,self)
                return True
        return super().viewportEvent(event)

    def keyPressEvent(self,event):
        if event.key()==Qt.Key_Delete and self.currentIndex().isValid():
            self.exclusion_requested.emit(self.currentIndex().data(Qt.UserRole))
            event.accept()
            return
        super().keyPressEvent(event)
