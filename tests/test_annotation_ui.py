"""Real Qt mouse/keyboard actions for the standalone circle-only editor."""
from copy import deepcopy
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent, QNativeGestureEvent, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from src.annotator.canvas import CircleCanvas
from src.annotator.store import Project
from src.annotator.window import AnnotationWindow


@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])


@pytest.fixture
def project(tmp_path):
    frame=np.full((360,640,3),(35,145,35),np.uint8)
    cv2.circle(frame,(250,170),12,(240,240,240),-1)
    cv2.imwrite(str(tmp_path/'image.png'),frame)
    with zipfile.ZipFile(tmp_path/'source.zip','w') as zf:
        zf.write(tmp_path/'image.png','nested/source.png')
        cv2.circle(frame,(330,180),12,(10,10,10),-1)
        ok,b=cv2.imencode('.png',frame);assert ok;zf.writestr('nested/other.png',b.tobytes())
    p=Project.create(tmp_path/'project','snooker');p.import_zips([tmp_path/'source.zip']);return p


def shown_window(app,project):
    window=AnnotationWindow(project.root);errors=[];window.error=errors.append
    window.show();app.processEvents();return window,errors


def drag(app,canvas,start,end):
    a=canvas.mapFromScene(QPointF(*start));b=canvas.mapFromScene(QPointF(*end))
    QTest.mousePress(canvas.viewport(),Qt.LeftButton,pos=a)
    QApplication.sendEvent(canvas.viewport(),QMouseEvent(QEvent.MouseMove,QPointF(b),Qt.NoButton,Qt.LeftButton,Qt.NoModifier))
    app.processEvents()
    QTest.mouseRelease(canvas.viewport(),Qt.LeftButton,pos=b)
    app.processEvents()


def wait_until(app,predicate,timeout=5000):
    for _ in range(timeout//10):
        app.processEvents()
        if predicate():return
        QTest.qWait(10)
    assert predicate(),'Qt task did not finish in time'


def test_default_mode_is_snooker_and_no_rectangle_tool(app):
    w=AnnotationWindow()
    try:
        assert w.tabs.count()==2
        assert w.tabs.tabText(1)=='模型训练'
        assert w.category.count()==9
        assert not w.export_button.isEnabled()
        assert {w.select_button.text(),w.draw_button.text()}=={'选择 / 拖动  V','画圆  D'}
    finally:w.close()


def test_draw_move_resize_delete_undo_redo_and_save(app,project):
    w,errors=shown_window(app,project)
    try:
        w.set_tool('draw');drag(app,w.canvas,(250,170),(270,170))
        assert len(w.canvas.circles)==1
        assert project.image(w.current)['status']=='edited'
        first=deepcopy(w.canvas.circles[0]);assert first['r']==pytest.approx(20,abs=2)
        w.set_tool('select');drag(app,w.canvas,(first['x'],first['y']),(first['x']+40,first['y']+20))
        moved=deepcopy(w.canvas.circles[0]);assert moved['x']==pytest.approx(first['x']+40,abs=2)
        drag(app,w.canvas,(moved['x']+moved['r'],moved['y']),(moved['x']+moved['r']+10,moved['y']))
        assert w.canvas.circles[0]['r']>moved['r']+7
        w.category.setCurrentIndex(2);assert project.image(w.current)['circles'][0]['class_id']==2
        w.canvas.delete_selected();assert not w.canvas.circles
        w.canvas.undo();assert len(w.canvas.circles)==1
        w.canvas.redo();assert not project.image(w.current)['circles']
        w.canvas.undo();identity=w.current;circles=deepcopy(w.canvas.circles)
        w.navigate(1);w.navigate(-1)
        assert project.image(identity)['circles']==circles
        assert w.canvas.circles==circles
        assert not errors
    finally:w.close()


def test_selecting_reviewed_circle_does_not_revoke_review(app,project):
    row=project.rows()[0];project.save_manual(row['id'],[{'x':250,'y':170,'r':12,'class_id':1}]);project.review(row['id'])
    w,errors=shown_window(app,project)
    try:
        point=w.canvas.mapFromScene(QPointF(250,170));QTest.mouseClick(w.canvas.viewport(),Qt.LeftButton,pos=point)
        assert w.canvas.selection==0 and project.image(w.current)['status']=='reviewed'
        assert not w.dirty and not w.canvas.history
        assert not errors
    finally:w.close()


def test_keyboard_mode_and_navigation_do_not_steal_search_typing(app,project):
    w,errors=shown_window(app,project)
    try:
        w.canvas.setFocus();QTest.keyClick(w.canvas,Qt.Key_D)
        assert w.draw_button.isChecked() and w.canvas.mode=='draw'
        QTest.keyClick(w.canvas,Qt.Key_V);assert w.select_button.isChecked()
        w.search.setFocus();QTest.keyClicks(w.search,'ae')
        assert w.search.text()=='ae'
        w.search.clear();assert not errors
    finally:w.close()


def test_pending_filter_review_advances_without_skipping(app,project):
    w,errors=shown_window(app,project)
    try:
        w.filter.setCurrentIndex(1);app.processEvents()
        first=w.current;w.review_next();app.processEvents()
        assert project.image(first)['status']=='reviewed'
        assert w.current!=first and w.proxy.rowCount()==1
        second=w.current;w.review_next();assert project.image(second)['status']=='reviewed'
        assert w.proxy.rowCount()==0
        assert not errors
    finally:w.close()


def test_switching_projects_clears_old_image_and_circles(app,project,tmp_path):
    w,errors=shown_window(app,project)
    try:
        w.set_tool('draw');drag(app,w.canvas,(200,100),(220,100))
        empty=Project.create(tmp_path/'empty','three');w.load_project(empty.root)
        assert w.current is None and w.canvas.image_size==(0,0) and not w.canvas.circles
        assert not errors
    finally:w.close()


def test_async_import_auto_start_and_reopen(app,tmp_path,project):
    w=AnnotationWindow();errors=[];starts=[];w.error=errors.append;w.toggle_auto=lambda:starts.append(True)
    w.show();app.processEvents()
    try:
        # Use an explicit empty project to keep all test data inside tmp_path.
        target=Project.create(tmp_path/'target','three');w.load_project(target.root)
        w.import_paths([tmp_path/'source.zip'])
        wait_until(app,lambda:w.task is None and bool(starts))
        assert len(w.project.rows())==2 and w.current is not None
        assert starts==[True] and not errors
        assert not w.progress.maximum()==0
    finally:w.close()


def test_model_result_cannot_replace_manual_circles_in_view(app,project):
    w,errors=shown_window(app,project)
    try:
        row=project.image(w.current);w.set_tool('draw');drag(app,w.canvas,(250,170),(270,170))
        manual=deepcopy(w.canvas.circles)
        assert not project.apply_auto(row['id'],row['revision'],[])
        assert project.image(w.current)['circles']==manual and not errors
    finally:w.close()


def test_missing_image_never_saves_old_circles_onto_new_row(app,project):
    w,errors=shown_window(app,project)
    try:
        first=w.current;second=project.rows()[1]['id'];row=project.image(second)
        (project.root/'images'/row['file']).unlink();w.navigate(1)
        assert errors and w.current==first
        assert w.list.currentIndex().data(Qt.UserRole)==first
        assert not project.image(second)['circles']
    finally:w.close()


def test_property_panel_fits_narrow_window_without_horizontal_clipping(app,project):
    from PyQt5.QtWidgets import QScrollArea
    w,errors=shown_window(app,project)
    try:
        w.resize(1000,700);app.processEvents()
        panel=w.findChild(QScrollArea,'annotation_properties')
        assert panel.widget().width()<=panel.viewport().width()
        assert not panel.horizontalScrollBar().isVisible()
        assert w.category.height()>=38
        assert not errors
    finally:w.close()


def test_non_ball_choice_updates_current_circle_and_survives_navigation(app,project):
    identity=project.rows()[0]['id'];project.save_manual(identity,[{'x':250,'y':170,'r':12,'class_id':1}])
    w,errors=shown_window(app,project)
    try:
        w.canvas.select(0);w.category.setCurrentIndex(w.category.findData(-1))
        assert project.image(identity)['circles'][0]['class_id']==-1
        w.navigate(1);w.navigate(-1);w.canvas.select(0)
        assert w.category.currentData()==-1
        w.canvas.undo()  # Freshly loaded image has no undo history.
        w.category.setCurrentIndex(w.category.findData(1))
        assert project.image(identity)['circles'][0]['class_id']==1
        assert not errors
    finally:w.close()


def test_image_import_entry_uses_background_task(app,project,tmp_path):
    from PyQt5.QtWidgets import QFileDialog
    from unittest.mock import patch
    image=tmp_path/'new.png';frame=np.full((100,180,3),(25,140,25),np.uint8)
    cv2.circle(frame,(90,50),15,(230,230,230),-1);cv2.imwrite(str(image),frame)
    w,errors=shown_window(app,project)
    w.toggle_auto=lambda:None
    try:
        with patch.object(QFileDialog,'getOpenFileNames',return_value=([str(image)],'')):
            w.image_import_button.click()
        wait_until(app,lambda:w.task is None)
        assert len(w.project.rows())==3 and not errors
        assert w.image_import_button.isEnabled() and w.video_import_button.isEnabled()
    finally:w.close()


def test_video_import_route_preserves_reviewed_annotations(app,project,tmp_path):
    w,errors=shown_window(app,project);w.toggle_auto=lambda:None
    identity=project.rows()[0]['id'];project.review(identity)
    path=tmp_path/'test.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(320,180))
    assert writer.isOpened()
    frame=np.full((180,320,3),(30,140,30),np.uint8);cv2.circle(frame,(70,80),15,(250,250,250),-1)
    for _ in range(20):writer.write(frame)
    writer.release()
    try:
        w.import_paths([str(path)],kind='video',max_frames=5,interval=.2)
        wait_until(app,lambda:w.task is None)
        assert len(project.rows())==3 and project.image(identity)['status']=='reviewed' and not errors
    finally:w.close()


def test_canvas_pinch_and_wheel_zoom_keep_annotation_aligned(app, project):
    window, errors = shown_window(app, project)
    try:
        canvas = window.canvas
        row = project.image(project.rows()[0]['id'])
        circles = [{'x': 250., 'y': 170., 'r': 12., 'class_id': 1}]
        canvas.load(project.root/'images'/row['file'], circles)
        viewport = canvas.viewport()
        point = canvas.mapFromScene(QPointF(250., 170.))
        local = QPointF(point)
        screen = QPointF(viewport.mapToGlobal(point))
        initial = canvas.transform().m11()

        def pinch(value):
            event = QNativeGestureEvent(Qt.ZoomNativeGesture, local, local, screen, value, 0, 0)
            app.sendEvent(viewport, event)

        def wheel(vertical=0, horizontal=0):
            event = QWheelEvent(local, screen, QPoint(), QPoint(horizontal, vertical),
                                Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            app.sendEvent(viewport, event)

        pinch(.75)
        assert canvas.transform().m11() == pytest.approx(initial * 1.75)
        wheel(120)
        assert canvas.transform().m11() == pytest.approx(initial * 2.1)
        # Horizontal and phase-only events must not change magnification.
        wheel(horizontal=120)
        wheel()
        assert canvas.transform().m11() == pytest.approx(initial * 2.1)
        assert (canvas.mapFromScene(QPointF(250., 170.)) - point).manhattanLength() <= 2
        wheel(-120)
        pinch(-.2)
        assert canvas.transform().m11() == pytest.approx(initial * 1.4)
        assert canvas.circles == circles and not canvas.history and not errors
        canvas.fit_image()
        assert canvas.transform().m11() == pytest.approx(initial)
    finally:
        window.close()


def test_left_drag_pans_zoomed_image_without_editing_reviewed_circles(app, project):
    window, errors = shown_window(app, project)
    try:
        canvas = window.canvas
        identity = window.current
        project.review(identity)
        original = deepcopy(canvas.circles)
        canvas.zoom_at(canvas.viewport().rect().center(), 3.)
        start = canvas.viewport().rect().center()
        before = canvas.mapToScene(start)
        revision = project.image(identity)['revision']
        QTest.mousePress(canvas.viewport(), Qt.LeftButton, pos=start)
        end = start + QPoint(35, 25)
        app.sendEvent(canvas.viewport(), QMouseEvent(QEvent.MouseMove, QPointF(end),
                                                   Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        QTest.mouseRelease(canvas.viewport(), Qt.LeftButton, pos=end)
        assert (canvas.mapToScene(start) - before).manhattanLength() > 5
        assert (canvas.mapFromScene(before) - end).manhattanLength() <= 2
        assert canvas.pan is None and canvas.drag is None
        assert canvas.circles == original and not canvas.history
        assert project.image(identity)['revision'] == revision
        assert project.image(identity)['status'] == 'reviewed' and not errors
    finally:
        window.close()


@pytest.mark.parametrize('pixels,angles,phase', [
    (QPoint(24, 18), QPoint(0, 120), Qt.ScrollUpdate),
    (QPoint(-24, -18), QPoint(), Qt.NoScrollPhase),
    (QPoint(), QPoint(80, 120), Qt.ScrollUpdate),
    (QPoint(12, 20), QPoint(), Qt.ScrollMomentum),
])
def test_trackpad_scroll_pans_both_axes_without_zoom(app, project, pixels, angles, phase):
    window, errors = shown_window(app, project)
    try:
        canvas = window.canvas
        canvas.zoom_at(canvas.viewport().rect().center(), 4.)
        scale = canvas.transform().m11()
        x = canvas.horizontalScrollBar().value()
        y = canvas.verticalScrollBar().value()
        point = QPointF(canvas.viewport().rect().center())
        event = QWheelEvent(point, point, pixels, angles, Qt.NoButton, Qt.NoModifier, phase, False)
        app.sendEvent(canvas.viewport(), event)
        delta = pixels if not pixels.isNull() else angles / 8
        assert canvas.horizontalScrollBar().value() == x - delta.x()
        assert canvas.verticalScrollBar().value() == y - delta.y()
        assert canvas.transform().m11() == scale
        assert not canvas.history and not errors
    finally:
        window.close()


@pytest.mark.parametrize('choice,expected_count,reviewed', [
    ('确认当前图片并导出', 1, True),
    ('导出全部图片（含待复核）', 2, False),
    ('返回检查', 0, False),
])
def test_export_pending_images_offers_actionable_choices(app, project, tmp_path, monkeypatch,
                                                        choice, expected_count, reviewed):
    from PyQt5.QtWidgets import QFileDialog, QMessageBox
    import json
    window, errors = shown_window(app, project)
    destination = tmp_path/'result.zip'
    identity = window.current
    # Use the real modal entry point but choose its button automatically.
    def choose_prompt(prompt):
        for button in prompt.buttons():
            if button.text() == choice:
                button.click()
                return 0
        raise AssertionError('Missing export action')
    monkeypatch.setattr(QMessageBox, 'exec_', choose_prompt)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(destination), ''))
    try:
        window.export_button.click()
        wait_until(app, lambda: window.task is None)
        assert not errors
        assert (project.image(identity)['status'] == 'reviewed') == reviewed
        if expected_count:
            with zipfile.ZipFile(destination) as archive:
                names = archive.namelist()
                assert len(names) == expected_count * 3
                assert len([n for n in names if n.endswith('.txt')]) == expected_count
                assert all('/' not in n for n in names)
        else:
            assert not destination.exists()
    finally:
        window.close()


def test_training_is_embedded_and_placeholder_export_is_disabled(app, project):
    from unittest.mock import patch
    window, errors = shown_window(app, project)
    identity = window.current
    try:
        with patch('src.annotator.window.QProcess.startDetached') as detached:
            window.open_training()
            app.processEvents()
            panel = window.training_panel
            assert panel is not None and not panel.isWindow()
            assert window.tabs.currentWidget() is panel
            assert not panel.export_data_button.isEnabled()
            window.tabs.setCurrentIndex(0)
            assert window.current == identity
            window.open_training()
            assert window.training_panel is panel and window.tabs.count() == 2
            detached.assert_not_called()
        assert not errors
    finally:
        window.close()


def test_explicit_reload_selects_latest_model_and_refreshes_annotation_copy(app, project, tmp_path, monkeypatch):
    from src.annotator import model_selection
    from src.annotator import window as annotation_module
    from src.trainer import window as training_module
    monkeypatch.setattr(model_selection,'SETTINGS',tmp_path/'active.json')
    monkeypatch.setattr(annotation_module,'ROOT',tmp_path)
    identity=project.rows()[0]['id']
    circles=[{'x':40,'y':40,'r':8,'class_id':2}]
    project.save_manual(identity,circles);project.review(identity)
    window, errors=shown_window(app,project)
    path=tmp_path/'weights'/'best.pt';path.parent.mkdir();path.write_bytes(b'test model')
    monkeypatch.setattr(training_module,'available_models',lambda:[model_selection.DEFAULT,path])
    started=[]
    window.toggle_auto=lambda:started.append(window.project.root)
    try:
        window.open_training()
        window.training_panel.reload_button.click()
        wait_until(app,lambda:window.task is None and bool(started))
        assert window.active_model==path
        assert model_selection.selected_model()==path
        assert window.tabs.currentIndex()==0
        assert window.project.root!=project.root
        assert window.project.image(identity)['status']=='pending'
        assert window.canvas.circles==[]
        assert project.image(identity)['status']=='reviewed'
        assert project.image(identity)['circles']==circles
        assert not errors
    finally:
        window.close()


def test_export_current_edits_even_when_other_reviewed_images_exist(app, project, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog, QMessageBox
    identity=project.rows()[0]['id']
    project.save_manual(identity,[{'x':40,'y':40,'r':8,'class_id':2}])
    project.review(project.rows()[1]['id'])
    window, errors=shown_window(app,project)
    destination=tmp_path/'corrected.zip'
    def confirm(prompt):
        next(b for b in prompt.buttons() if b.text()=='确认当前图片并导出').click()
        return 0
    monkeypatch.setattr(QMessageBox,'exec_',confirm)
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**k:(str(destination),''))
    try:
        window.export_button.click()
        wait_until(app,lambda:window.task is None)
        with zipfile.ZipFile(destination) as archive:
            labels=[archive.read(name).decode() for name in archive.namelist() if name.endswith('.txt')]
            assert len(labels)==2 and any(text.startswith('2 ') for text in labels)
        assert not errors
    finally:
        window.close()


def test_category_hover_highlights_without_changing_saved_class(app, project):
    window, errors=shown_window(app,project)
    try:
        combo=window.category
        initial=combo.currentIndex()
        combo.showPopup()
        app.processEvents()
        view=combo.view()
        index=combo.model().index(4,0)
        QTest.mouseMove(view.viewport(),view.visualRect(index).center())
        app.processEvents()
        assert view.currentIndex().row()==4
        assert combo.currentIndex()==initial
        assert not window.dirty and not errors
    finally:
        window.category.hidePopup()
        window.close()


def test_requested_layout_keeps_tabs_and_moves_compact_navigation_above_canvas(app, project):
    from PyQt5.QtCore import QPoint
    window,errors=shown_window(app,project)
    try:
        assert window.tabs.count()==2
        assert not hasattr(window,'training_button') and not hasattr(window,'annotation_model')
        assert not hasattr(window,'mode')
        assert window.prev.mapTo(window,QPoint()).y()<window.canvas.mapTo(window,QPoint()).y()
        assert window.confirm.property('compact') is True
        assert window.export_button.mapTo(window,QPoint()).y()==window.auto_button.mapTo(window,QPoint()).y()
        assert not errors
    finally:
        window.close()


def test_queue_close_and_restore(app,project):
    from src.annotator.widgets import close_rect
    w,errors=shown_window(app,project)
    try:
        first=w.current
        index=w.list.currentIndex()
        QTest.mouseClick(w.list.viewport(),Qt.LeftButton,pos=close_rect(w.list.visualRect(index)).center())
        app.processEvents()
        assert project.image(first)['excluded']
        assert w.current is not None and w.current!=first
        w.toggle_image_exclusion(w.current)
        assert w.current is None and w.proxy.rowCount()==0
        assert not w.export_button.isEnabled()
        w.filter.setCurrentIndex(w.filter.findData('excluded'))
        app.processEvents()
        assert w.proxy.rowCount()==2
        index=w.proxy.index(0,0)
        w.list.setCurrentIndex(index)
        app.processEvents()
        assert not w.confirm.isEnabled()
        w.toggle_image_exclusion(first)
        assert not project.image(first)['excluded']
        w.filter.setCurrentIndex(w.filter.findData('all'))
        app.processEvents()
        assert w.proxy.rowCount()==1
        assert not errors
    finally:w.close()


def test_import_restores_queue_from_excluded_filter(app,project):
    w,errors=shown_window(app,project)
    try:
        ids=[row['id'] for row in project.rows()]
        for identity in ids:w.toggle_image_exclusion(identity)
        w.filter.setCurrentIndex(w.filter.findData('excluded'))
        w.search.setText('no-match')
        row=project.image(ids[0])
        source=project.root/'images'/row['file']
        w.toggle_auto=lambda:None
        w.start_task(lambda progress,cancel:project.import_images([source],progress,cancel),'import')
        wait_until(app,lambda:w.task is None)
        # Avoid starting the real detector in this UI regression test.
        w.pause_auto()
        app.processEvents()
        assert w.filter.currentData()=='all' and w.search.text()==''
        assert w.proxy.rowCount()==1 and w.current==ids[0]
        assert w.import_button.isEnabled()
        assert not errors
    finally:w.close()


def test_empty_filter_clears_canvas_and_last_review(app,project):
    w,errors=shown_window(app,project)
    try:
        w.search.setText('no-such-picture');app.processEvents()
        assert w.current is None and w.canvas.image_size==(0,0)
        assert not w.confirm.isEnabled()
        w.search.clear();app.processEvents()
        assert w.current is not None
        ids=[row['id'] for row in project.rows()]
        project.review(ids[1]);w.refresh_row(ids[1])
        w.filter.setCurrentIndex(w.filter.findData('review'));app.processEvents()
        w.review_next();app.processEvents()
        assert w.proxy.rowCount()==0 and w.current is None
        assert w.canvas.image_size==(0,0) and not w.confirm.isEnabled()
        assert not errors
    finally:w.close()


def test_switch_project_resets_previous_search_and_exclusion_filter(app,project,tmp_path):
    other=Project.create(tmp_path/'other','snooker')
    source=project.image(project.rows()[0]['id'])
    other.import_images([project.root/'images'/source['file']])
    w,errors=shown_window(app,project)
    try:
        w.filter.setCurrentIndex(w.filter.findData('excluded'))
        w.search.setText('missing')
        w.load_project(other.root);app.processEvents()
        assert w.proxy.rowCount()==1 and w.current is not None
        assert w.filter.currentData()=='all' and w.search.text()==''
        assert not errors
    finally:w.close()


def test_filter_keeps_canvas_and_navigation_in_sync(app,project):
    first,second=[row['id'] for row in project.rows()]
    project.review(second)
    window,errors=shown_window(app,project)
    try:
        assert window.current==first and not window.prev.isEnabled() and window.next.isEnabled()
        window.filter.setCurrentIndex(window.filter.findData('reviewed'))
        app.processEvents()
        assert window.list.currentIndex().data(Qt.UserRole)==window.current==second
        assert not window.prev.isEnabled() and not window.next.isEnabled()
        assert not window.empty_canvas.isVisible()
        window.search.setText('no-such-image')
        assert window.current is None and window.empty_canvas.isVisible()
        assert not window.confirm.isEnabled()
        window.search.clear()
        assert window.current==second and window.confirm.isEnabled()
        assert not errors
    finally:
        window.close()


def test_model_reload_waits_for_active_data_task(app,project,tmp_path,monkeypatch):
    import threading
    from src.annotator import model_selection
    from src.annotator import window as annotation_module
    monkeypatch.setattr(annotation_module,'ROOT',tmp_path)
    monkeypatch.setattr(model_selection,'SETTINGS',tmp_path/'active.json')
    model=tmp_path/'best.pt'
    model.write_bytes(b'test model')
    started=[]
    release=threading.Event()
    window,errors=shown_window(app,project)
    window.toggle_auto=lambda:started.append(window.active_model)
    try:
        def export(_progress,_cancelled):
            assert release.wait(3)
            return {'images':1}
        window.start_task(export,'export')
        window.reload_latest_model(model)
        assert window.pending_model_reload==model
        release.set()
        wait_until(app,lambda: bool(started))
        assert started==[model]
        assert window.project.root!=project.root
        assert not errors
    finally:
        release.set()
        window.close()
