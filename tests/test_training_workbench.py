"""Training data synchronization, schema validation, splitting and UI subprocess lifecycle."""
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from src.annotator.store import Project
from src.trainer.data import TrainingPool, validate_labels


def picture(position):
    frame = np.full((128,192,3), (30,130,30), np.uint8)
    cv2.circle(frame,(position,64),9,(245,245,245),-1)
    return cv2.imencode('.png',frame)[1].tobytes()


def test_sync_only_reviewed_and_refresh_edits(tmp_path):
    root = tmp_path/'projects'
    project = Project.create(root/'one','snooker')
    (tmp_path/'a.png').write_bytes(picture(40))
    (tmp_path/'b.png').write_bytes(picture(90))
    project.import_images([tmp_path/'a.png',tmp_path/'b.png'])
    identity = project.rows()[0]['id']
    project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':1}])
    project.review(identity)
    pool = TrainingPool(tmp_path/'pool')
    assert pool.sync(root)['added'] == 1
    assert len(pool.rows()) == 1 and pool.rows()[0]['objects'] == 1
    project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':2}])
    assert pool.sync(root)['removed'] == 1
    assert pool.rows() == []
    project.review(identity)
    pool.sync(root)
    assert (pool.root/pool.rows()[0]['id']/'label.txt').read_text().startswith('2 ')


@pytest.mark.parametrize('labels', ['8 .5 .5 .1 .1','1 nan .5 .1 .1','1 .1 .5 .8 .1','0 .5 .5 0 .1'])
def test_reject_bad_labels(labels):
    with pytest.raises(ValueError):
        validate_labels(labels)


def test_package_validation_is_atomic_and_deduplicates(tmp_path):
    source = tmp_path/'data.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('a.png',picture(40))
        archive.writestr('a.txt','1 .2083333333 .5 .09375 .140625\n')
        archive.writestr('b.png',picture(90))
    pool = TrainingPool(tmp_path/'pool')
    with pytest.raises(ValueError,match='缺少'):
        pool.import_zip(source)
    assert pool.rows() == []
    with zipfile.ZipFile(source,'a') as archive:
        archive.writestr('b.txt','0 .46875 .5 .09375 .140625\n')
    assert pool.import_zip(source)['added'] == 2
    assert pool.import_zip(source)['duplicates'] == 2
    report = pool.prepare(tmp_path/'dataset')
    assert report['train'] == report['val'] == 1 and not report['grouped']
    assert len(list((tmp_path/'dataset').glob('images/*/*.png'))) == 2


def test_source_groups_are_disjoint_and_snapshot_is_immutable(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    for n in range(4):
        pool.add(picture(30+n*25),'0 .5 .5 .1 .1\n','a' if n<2 else 'b')
    report = pool.prepare(tmp_path/'dataset')
    assert report['grouped'] and report['train'] == report['val'] == 2
    train = {path.stem for path in (tmp_path/'dataset'/'images'/'train').glob('*.png')}
    assert len({row['group'] for row in pool.rows() if row['id'] in train}) == 1
    row = pool.rows()[0]
    pool.add((pool.root/row['id']/'image.png').read_bytes(),'2 .5 .5 .1 .1\n',row['group'],replace=True)
    assert all(path.read_text().startswith('0 ') for path in (tmp_path/'dataset'/'labels').glob('*/*.txt'))


def test_empty_or_one_image_cannot_train(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    with pytest.raises(ValueError):
        pool.prepare(tmp_path/'dataset')
    pool.add(picture(40),'1 .5 .5 .1 .1\n','a')
    with pytest.raises(ValueError):
        pool.prepare(tmp_path/'dataset')


@pytest.mark.parametrize('image_count', [1, 2])
def test_training_button_subprocess_results_and_stop(tmp_path, monkeypatch, image_count):
    from src.trainer import window as module
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'WORKSPACE',tmp_path/'workspace')
    scripts = tmp_path/'scripts'
    scripts.mkdir()
    # Stub the engine only. Exercise the actual Start button, QProcess, stop
    # request, CSV polling and completion UI without an expensive training run.
    (scripts/'train_billiards.py').write_text('''import sys,time
from pathlib import Path
args=sys.argv
name=args[args.index('--name')+1]
root=Path(__file__).resolve().parents[1]/'runs'/'train'/name
(root/'results.csv').write_text('epoch,metrics/mAP50(B)\\n1,0.2\\n')
while not (root/'stop.request').exists():time.sleep(.01)
(root/'weights').mkdir()
(root/'weights'/'best.pt').write_bytes(b'test')
print('completed test epoch')
''')
    (tmp_path/'models').mkdir()
    (tmp_path/'models'/'billiards_v1.pt').write_bytes(b'test')
    window = module.TrainingPanel()
    errors = []
    window.fail = errors.append
    window.pool.add(picture(40),'1 .5 .5 .1 .1\n','a')
    if image_count == 2:
        window.pool.add(picture(90),'0 .5 .5 .1 .1\n','a')
    window.refresh()
    try:
        window.start_button.click()
        assert window.task is not None and window.process is None
        for _ in range(300):
            app.processEvents()
            if window.process is not None:
                break
            QTest.qWait(10)
        assert window.process is not None
        from src.annotator.model_selection import INCOMPLETE_RUN
        assert (window.run_dir/INCOMPLETE_RUN).is_file()
        window.stop_button.click()
        window.poll_progress()
        assert '已请求停止' in window.status.text()
        assert not window.stop_button.isEnabled()
        for _ in range(500):
            app.processEvents()
            if window.process is None:
                break
            QTest.qWait(10)
        assert window.process is None and not errors
        assert '已停止并保存' in window.status.text()
        assert 'completed test epoch' in window.logs.toPlainText()
        assert window.start_button.isEnabled()
        assert (window.run_dir/'training.log').exists()
        assert not (window.run_dir/INCOMPLETE_RUN).exists()
    finally:
        window.close()


def test_sync_duplicate_reviewed_labels_use_recent_project(tmp_path):
    import os
    image = tmp_path/'a.png'
    image.write_bytes(picture(40))
    for index in range(2):
        project = Project.create(tmp_path/'projects'/str(index),'snooker')
        project.import_images([image])
        identity = project.rows()[0]['id']
        project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':index}])
        project.review(identity)
        os.utime(project.db, (100+index,100+index))
    pool = TrainingPool(tmp_path/'pool')
    report = pool.sync(tmp_path/'projects')
    assert report['conflicts'] == 1 and len(pool.rows()) == 1
    assert (pool.root/pool.rows()[0]['id']/'label.txt').read_text().startswith('1 ')


def test_single_image_trial_requires_opt_in_and_records_shared_validation(tmp_path):
    import yaml
    pool = TrainingPool(tmp_path/'pool')
    pool.add(picture(40),'1 .5 .5 .1 .1\n','a')
    with pytest.raises(ValueError):
        pool.prepare(tmp_path/'normal')
    report = pool.prepare(tmp_path/'trial', allow_single=True)
    config = yaml.safe_load((tmp_path/'trial'/'data.yaml').read_text())
    assert report['shared_validation'] and report['train'] == report['val'] == 1
    assert config['train'] == config['val'] == 'images/train'
    assert len(list((tmp_path/'trial').glob('images/*/*.png'))) == 1


def test_new_zip_updates_existing_labels_and_counts_without_duplicating_image(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    pool.add(picture(40),'0 .5 .5 .1 .1\n','original_source')
    source = tmp_path/'corrected.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('corrected.png',picture(40))
        archive.writestr('corrected.txt','2 .5 .5 .1 .1\n1 .3 .3 .1 .1\n')
    result = pool.import_zip(source)
    assert result['updated'] == 1 and result['added'] == result['duplicates'] == 0
    rows = pool.rows()
    assert len(rows) == 1 and rows[0]['objects'] == 2 and rows[0]['group'] == 'original_source'
    assert (pool.root/rows[0]['id']/'label.txt').read_text().startswith('2 ')
    assert pool.import_zip(source)['duplicates'] == 1
    dataset = tmp_path/'dataset'
    pool.prepare(dataset,allow_single=True)
    assert next(dataset.glob('labels/train/*.txt')).read_text().startswith('2 ')


def test_invalid_new_package_keeps_existing_labels(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    pool.add(picture(40),'0 .5 .5 .1 .1\n','a')
    row = pool.rows()[0]
    original = (pool.root/row['id']/'label.txt').read_text()
    source = tmp_path/'invalid.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('corrected.png',picture(40))
        archive.writestr('corrected.txt','2 .5 .5 .1 .1\n')
        archive.writestr('missing_label.png',picture(90))
    with pytest.raises(ValueError):
        pool.import_zip(source)
    assert (pool.root/row['id']/'label.txt').read_text() == original
    assert pool.rows() == [row]


def test_zip_update_through_training_import_button(tmp_path, monkeypatch):
    from src.trainer import window as module
    from PyQt5.QtWidgets import QFileDialog
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(module,'WORKSPACE',tmp_path/'workspace')
    window = module.TrainingPanel()
    window.pool.add(picture(40),'0 .5 .5 .1 .1\n','a')
    source = tmp_path/'update.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('a.png',picture(40))
        archive.writestr('a.txt','2 .5 .5 .1 .1\n')
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(source),''))
    errors=[];window.fail=errors.append
    try:
        window.import_button.click()
        for _ in range(300):
            app.processEvents()
            if window.task is None:
                break
            QTest.qWait(10)
        assert window.task is None and not errors
        assert '更新 1 张' in window.status.text()
        assert len(window.pool.rows()) == 1
    finally:
        window.close()


def test_early_stopping_finishes_at_100_percent_with_actual_epoch_count(tmp_path, monkeypatch):
    from src.trainer import window as module
    from PyQt5.QtCore import QProcess
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(module,'WORKSPACE',tmp_path/'workspace')
    window=module.TrainingPanel()
    run=tmp_path/'run';(run/'weights').mkdir(parents=True)
    (run/'weights'/'best.pt').write_bytes(b'test')
    (run/'results.csv').write_text('epoch,metrics/mAP50(B)\n16,0.3\n')
    window.run_dir=run
    window.epochs=20
    window.process=QProcess(window)
    window.read_output=lambda:None
    try:
        window.training_finished(0,QProcess.NormalExit)
        assert window.progress.value()==window.progress.maximum()==100
        assert '16/20' in window.progress.format()
        assert '提前完成' in window.status.text() and '最佳模型已保存' in window.status.text()
        assert window.sync_button.isEnabled()
        assert window.reload_button.text()=='加载最新模型并返回标注'
        assert window.timer.isActive() is False
    finally:
        window.close()


def test_classifier_outputs_remap_semantic_names_without_changing_box_head():
    import torch
    from types import SimpleNamespace
    from src.trainer.model_init import align_class_outputs
    output=torch.nn.Conv2d(2,3,1)
    with torch.no_grad():
        for index in range(3):
            output.weight[index].fill_(index)
            output.bias[index]=index+10
    model=SimpleNamespace(names={0:'billiards_table',1:'billiard_ball',2:'white_ball'},
                          model=SimpleNamespace(model=[SimpleNamespace(cv3=[torch.nn.Sequential(output)])]))
    assert align_class_outputs(model,['ball','white_ball','black_ball'])
    assert output.weight[:,0,0,0].tolist()==[1,2,1]
    assert output.bias.tolist()==[11,12,11]


def test_detail_tiles_preserve_small_object_scale_and_source_split(tmp_path):
    from src.vision_tiles import tile_windows, crop_labels
    pool=TrainingPool(tmp_path/'pool')
    frame=np.full((900,1200,3),(30,140,30),np.uint8)
    cv2.circle(frame,(534,296),12,(10,10,10),-1)
    labels='2 .445 .3288888889 .02 .0266666667\n'
    pool.add(cv2.imencode('.png',frame)[1].tobytes(),labels,'a')
    result=pool.prepare(tmp_path/'dataset',allow_single=True)
    assert result['detail_tiles']==len(tile_windows(1200,900))
    paths=list((tmp_path/'dataset'/'labels'/'train').glob('*.txt'))
    widths=[float(line.split()[3]) for path in paths if '_' in path.stem
            for line in path.read_text().splitlines()]
    assert widths and max(widths)>.03
    assert list((tmp_path/'dataset'/'images'/'val').glob('*.png'))==[]
    assert crop_labels(labels,1200,900,(900,500,1200,900))==''


def test_local_ball_samples_distinguish_black_highlight_from_white(tmp_path):
    from src.annotator.ball_refiner import BallRefiner, learn
    pool=TrainingPool(tmp_path/'pool')
    frame=np.full((128,192,3),(25,140,25),np.uint8)
    cv2.circle(frame,(50,64),14,(15,15,15),-1)
    cv2.circle(frame,(50,64),5,(245,245,245),-1)
    cv2.circle(frame,(130,64),14,(240,240,240),-1)
    pool.add(cv2.imencode('.png',frame)[1].tobytes(),
             '2 .2604166667 .5 .1458333333 .21875\n1 .6770833333 .5 .1458333333 .21875\n','a')
    pool.prepare(tmp_path/'dataset',allow_single=True)
    learn(tmp_path/'dataset'/'data.yaml',tmp_path/'samples.json')
    refiner=BallRefiner(tmp_path/'samples.json')
    assert refiner.classify(frame,[36,50,64,78])[0]==2
    assert refiner.classify(frame,[116,50,144,78])[0]==1
    assert refiner.classify(frame,[2,2,30,30]) is None
    items=[{'name':'white_ball','confidence':.8,'box':[36,50,64,78]}]
    assert refiner.refine(frame,items)[0]['name']=='black_ball'
    assert refiner.refine(frame,[],[{'name':'billiard_ball','confidence':.8,'box':[36,50,64,78]}])[0]['name']=='black_ball'


def test_training_popup_requires_confirmation_before_reloading_model(tmp_path, monkeypatch):
    from src.trainer import window as module
    from PyQt5.QtCore import QProcess, Qt
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(module,'WORKSPACE',tmp_path/'workspace')
    window=module.TrainingPanel()
    run=tmp_path/'run';(run/'weights').mkdir(parents=True)
    model=run/'weights'/'best.pt';model.write_bytes(b'test')
    (run/'results.csv').write_text('epoch,metrics/mAP50(B)\n1,0.3\n')
    window.run_dir=run;window.epochs=1;window.process=QProcess(window)
    window.read_output=lambda:None
    reloaded=[];window.reload_requested.connect(reloaded.append)
    try:
        window.training_finished(0,QProcess.NormalExit)
        app.processEvents()
        assert window.completion_dialog.isVisible() and not reloaded
        button=window.completion_dialog.buttons()[0]
        QTest.mouseClick(button,Qt.LeftButton)
        app.processEvents()
        assert reloaded==[str(model)]
    finally:
        if window.completion_dialog:
            window.completion_dialog.close()
        window.close()


def test_latest_manual_edit_wins_even_when_old_project_database_was_touched(tmp_path):
    import os
    image=tmp_path/'a.png';image.write_bytes(picture(40))
    projects=[]
    for n in range(2):
        project=Project.create(tmp_path/'projects'/str(n),'snooker')
        project.import_images([image])
        project.save_manual(project.rows()[0]['id'],[{'x':40,'y':64,'r':9,'class_id':n}])
        project.review(project.rows()[0]['id'])
        projects.append(project)
    os.utime(projects[0].db,ns=(999999999999999999,999999999999999999))
    os.utime(projects[1].db,ns=(100,100))
    pool=TrainingPool(tmp_path/'pool');pool.sync(tmp_path/'projects')
    assert next(pool.root.glob('*/label.txt')).read_text().startswith('1 ')


def test_eight_color_export_import_sync_and_training_schema(tmp_path):
    import yaml
    from src.ball_classes import SNOOKER_CLASSES
    project=Project.create(tmp_path/'projects'/'eight','snooker')
    image=tmp_path/'eight.png';image.write_bytes(picture(40));project.import_images([image])
    identity=project.rows()[0]['id']
    project.save_manual(identity,[{'x':12+20*i,'y':64,'r':6,'class_id':i} for i in range(8)])
    project.review(identity)
    direct=TrainingPool(tmp_path/'direct');direct.sync(tmp_path/'projects')
    project.export(tmp_path/'data.zip')
    imported=TrainingPool(tmp_path/'imported');imported.import_zip(tmp_path/'data.zip')
    assert next(direct.root.glob('*/label.txt')).read_text()==next(imported.root.glob('*/label.txt')).read_text()
    imported.prepare(tmp_path/'dataset',allow_single=True)
    config=yaml.safe_load((tmp_path/'dataset'/'data.yaml').read_text())
    assert list(config['names'].values())==list(SNOOKER_CLASSES)


def test_training_page_has_no_parameter_fields_and_handles_empty_data(tmp_path,monkeypatch):
    from src.trainer import window as module
    from PyQt5.QtWidgets import QSpinBox,QCheckBox
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(module,'WORKSPACE',tmp_path/'workspace')
    window=module.TrainingPanel()
    window.show();app.processEvents()
    try:
        assert not window.findChildren(QSpinBox) and not window.findChildren(QCheckBox)
        assert not hasattr(window,'model_button')
        assert not window.start_button.isEnabled() and window.sync_button.isEnabled()
        assert not window.logs.isVisible()
        window.log_toggle.click();app.processEvents()
        assert window.logs.isVisible()
        window.log_toggle.click();app.processEvents()
        assert not window.logs.isVisible()
    finally:
        window.close()


def test_non_ball_regions_survive_export_import_sync_and_training(tmp_path):
    from src.annotator.ball_refiner import BallRefiner,learn
    from src.trainer.data import read_rejections
    root=tmp_path/'projects';project=Project.create(root/'sample','snooker')
    frame=np.full((160,280,3),(30,140,30),np.uint8)
    cv2.circle(frame,(60,80),12,(245,245,245),-1)
    cv2.rectangle(frame,(175,55),(225,105),(10,10,10),-1)
    cv2.circle(frame,(200,80),12,(245,245,245),-1)
    image=tmp_path/'image.png';cv2.imwrite(str(image),frame);project.import_images([image])
    identity=project.rows()[0]['id']
    project.save_manual(identity,[{'x':60,'y':80,'r':12,'class_id':1},
                                  {'x':200,'y':80,'r':12,'class_id':-1}])
    project.review(identity);project.export(tmp_path/'export.zip')
    with zipfile.ZipFile(tmp_path/'export.zip') as archive:
        document=json.loads(archive.read('image.json'))
        assert len(document['shapes'])==1 and len(document['rejectedShapes'])==1
        assert archive.read('image.txt').decode().startswith('1 ')
        assert len(archive.read('image.txt').splitlines())==1
        assert len(archive.namelist())==3
    direct=TrainingPool(tmp_path/'direct');direct.sync(root)
    imported=TrainingPool(tmp_path/'imported');imported.import_zip(tmp_path/'export.zip')
    assert read_rejections(direct.root/direct.rows()[0]['id'])==read_rejections(imported.root/imported.rows()[0]['id'])
    assert imported.rows()[0]['rejections']==1
    imported.prepare(tmp_path/'dataset',allow_single=True)
    learn(tmp_path/'dataset'/'data.yaml',tmp_path/'refiner.json')
    refiner=BallRefiner(tmp_path/'refiner.json')
    ball={'name':'white_ball','confidence':.9,'box':[48,68,72,92]}
    non_ball={'name':'white_ball','confidence':.95,'box':[188,68,212,92]}
    assert refiner.rejected(frame,non_ball['box']) and not refiner.rejected(frame,ball['box'])
    refined=refiner.refine(frame,[ball,non_ball],[non_ball])
    assert len(refined)==1 and refined[0]['name']=='white_ball' and refined[0]['box']==ball['box']


def test_import_without_rejection_metadata_keeps_existing_rejections(tmp_path):
    from src.trainer.data import read_rejections
    pool=TrainingPool(tmp_path/'pool')
    pool.add(picture(40),'1 .5 .5 .1 .1\n','a',rejections=[[.8,.8,.1,.1]])
    source=tmp_path/'old.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('image.png',picture(40))
        archive.writestr('image.txt','1 .5 .5 .1 .1\n')
    assert pool.import_zip(source)['duplicates']==1
    assert read_rejections(pool.root/pool.rows()[0]['id'])==[[.8,.8,.1,.1]]


def test_explicit_empty_rejections_clear_previous_exclusions(tmp_path):
    from src.trainer.data import read_rejections
    pool=TrainingPool(tmp_path/'pool')
    pool.add(picture(40),'1 .5 .5 .1 .1\n','a',rejections=[[.8,.8,.1,.1]])
    source=tmp_path/'clear.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('image.png',picture(40))
        archive.writestr('image.txt','1 .5 .5 .1 .1\n')
        archive.writestr('image.json',json.dumps({'shapes':[{'label':'white_ball'}],'rejectedShapes':[]}))
    assert pool.import_zip(source)['updated']==1
    assert read_rejections(pool.root/pool.rows()[0]['id'])==[]


def test_exclusion_removes_training_even_with_old_copy(tmp_path):
    root=tmp_path/'projects'
    project=Project.create(root/'one','snooker')
    image=tmp_path/'a.png';image.write_bytes(picture(40))
    project.import_images([image]);identity=project.rows()[0]['id']
    project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':1}])
    project.review(identity)
    project.recognition_copy(root/'copy')
    pool=TrainingPool(tmp_path/'pool');pool.sync(root)
    assert len(pool.rows())==1
    project.set_excluded(identity,True);pool.sync(root)
    assert pool.rows()==[]
    reopened=Project(project.root)
    assert reopened.rows()==[] and reopened.image(identity)['excluded']
    project.set_excluded(identity,False);pool.sync(root)
    assert len(pool.rows())==1


def test_sync_includes_current_project_outside_default_folder(tmp_path):
    project=Project.create(tmp_path/'external','snooker')
    image=tmp_path/'a.png';image.write_bytes(picture(40))
    project.import_images([image]);identity=project.rows()[0]['id']
    project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':1}])
    project.review(identity)
    pool=TrainingPool(tmp_path/'pool')
    assert pool.sync(tmp_path/'default',extra_projects=[project.root])['added']==1
    project.set_excluded(identity,True)
    pool.sync(tmp_path/'default',extra_projects=[project.root])
    assert not pool.rows()


def test_training_sync_passes_open_external_project(tmp_path,monkeypatch):
    from src.trainer.window import TrainingPanel
    app=QApplication.instance() or QApplication([])
    panel=TrainingPanel(current_project=lambda:tmp_path/'external',before_sync=lambda:True)
    received=[]
    monkeypatch.setattr(panel.pool,'sync',lambda root,progress,extra_projects:received.extend(extra_projects))
    monkeypatch.setattr(panel,'data_task',lambda function:function(lambda *args:None,lambda:False))
    try:
        panel.sync()
        assert received==[tmp_path/'external']
    finally:panel.close()

def test_split_keeps_only_positive_source_in_training(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    pool.add(picture(40), '', 'a')
    pool.add(picture(90), '1 .5 .5 .1 .1', 'b')
    dataset = tmp_path/'data'
    report = pool.prepare(dataset)
    assert report['train'] == report['val'] == 1
    assert report['validation_objects'] == 0
    assert next((dataset/'labels'/'train').glob('*.txt')).read_text().startswith('1 ')
    assert next((dataset/'labels'/'val').glob('*.txt')).read_text() == ''


def test_cancel_preparation_keeps_workbench_responsive(tmp_path, monkeypatch):
    from threading import Event, current_thread
    from src.trainer import window as module
    from src.annotator.store import Cancelled

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(module, 'WORKSPACE', tmp_path/'workspace')
    window = module.TrainingPanel()
    window.model = tmp_path/'model.pt'
    window.model.touch()
    window.pool.add(picture(40), '1 .5 .5 .1 .1', 'source')
    entered = Event()
    ui_thread = current_thread()

    def slow_prepare(destination, allow_single, progress, cancelled):
        assert current_thread() is not ui_thread
        entered.set()
        assert window.task.cancelled.wait(3)
        assert cancelled()
        raise Cancelled('已取消准备训练数据')

    monkeypatch.setattr(window.pool, 'prepare', slow_prepare)
    window.refresh()
    try:
        window.start_button.click()
        assert entered.wait(1)
        assert window.task is not None and window.process is None
        assert window.stop_button.isEnabled()
        window.stop_button.click()
        assert not window.stop_button.isEnabled()
        for _ in range(300):
            app.processEvents()
            if window.task is None:
                break
            QTest.qWait(10)
        assert window.task is None and window.process is None
        assert window.status.text() == '已取消准备训练数据'
        assert window.start_button.isEnabled()
    finally:
        window.close()


def test_model_discovery_skips_unfinished_run_but_keeps_legacy_weights(tmp_path, monkeypatch):
    from src.annotator import model_selection
    monkeypatch.setattr(model_selection, 'ROOT', tmp_path)
    legacy_run = tmp_path/'runs'/'train'/'workbench_legacy'
    new_run = tmp_path/'runs'/'train'/'workbench_latest'
    legacy_model = legacy_run/'weights'/'best.pt'
    incomplete_model = new_run/'weights'/'best.pt'
    for model in (legacy_model, incomplete_model):
        model.parent.mkdir(parents=True)
        model.write_bytes(b'test')
    marker = new_run/model_selection.INCOMPLETE_RUN
    marker.touch()
    assert model_selection.available_models()[1:] == [legacy_model]
    marker.unlink()
    assert set(model_selection.available_models()[1:]) == {legacy_model, incomplete_model}


@pytest.mark.parametrize('defect', ['coordinates', 'dimensions', 'pixels', 'class_map', 'shared_txt'])
def test_import_rejects_inconsistent_triplet_and_keeps_pool(tmp_path, defect):
    import base64

    project = Project.create(tmp_path/'project','snooker')
    image = tmp_path/'frame.png'
    image.write_bytes(picture(40))
    project.import_images([image])
    identity = project.rows()[0]['id']
    project.save_manual(identity,[{'x':40,'y':64,'r':9,'class_id':1}])
    project.review(identity)
    original = tmp_path/'valid.zip'
    project.export(original)
    pool = TrainingPool(tmp_path/'pool')
    assert pool.import_zip(original)['added'] == 1
    before = pool.rows()
    saved_labels = pool.root/before[0]['id']/'label.txt'
    before_labels = saved_labels.read_bytes()
    with zipfile.ZipFile(original) as archive:
        entries = {name:archive.read(name) for name in archive.namelist()}
    document = json.loads(entries['frame.json'])
    if defect == 'coordinates':
        document['shapes'][0]['points'] = [[60,55],[78,73]]
    elif defect == 'dimensions':
        document['imageWidth'] += 1
    elif defect == 'pixels':
        document['imageData'] = base64.b64encode(picture(80)).decode('ascii')
    elif defect == 'class_map':
        document['billiards']['classNames'][0] = 'ball'
    else:
        entries['frame.jpg'] = picture(60)
    entries['frame.json'] = json.dumps(document)
    invalid = tmp_path/'invalid.zip'
    with zipfile.ZipFile(invalid,'w') as archive:
        for name,data in entries.items():
            archive.writestr(name,data)
    with pytest.raises(ValueError,match=r'frame\.(png|jpg)'):
        pool.import_zip(invalid)
    assert pool.rows() == before
    assert saved_labels.read_bytes() == before_labels


def test_training_empty_images_need_explicit_review_for_zip_and_sync(tmp_path):
    project = Project.create(tmp_path/'projects'/'project','snooker')
    image = tmp_path/'frame.png'
    image.write_bytes(picture(40))
    project.import_images([image])
    identity = project.rows()[0]['id']
    archive = tmp_path/'data.zip'
    pool = TrainingPool(tmp_path/'pool')
    for state in ('pending','edited'):
        if state == 'edited':
            project.save_manual(identity,[])
        project.export(archive,reviewed_only=False,overwrite=True)
        with pytest.raises(ValueError,match='复核'):
            pool.import_zip(archive)
        assert pool.sync(tmp_path/'projects')['pending'] == 1
        assert pool.rows() == []
    project.review(identity)
    project.export(archive,overwrite=True)
    assert pool.import_zip(archive)['added'] == 1
    assert pool.rows()[0]['objects'] == 0


def test_training_skips_a_tile_that_would_treat_partial_ball_as_background(tmp_path):
    pool = TrainingPool(tmp_path/'pool')
    frame = np.zeros((320,1300,3),np.uint8)
    frame[151:169,625:665] = 255
    pool.add(cv2.imencode('.png',frame)[1].tobytes(), '0 .4961538462 .5 .0307692308 .05625\n','source')
    destination = tmp_path/'dataset'
    report = pool.prepare(destination,allow_single=True)
    assert 0 < report['detail_tiles'] < 3
    assert not list((destination/'images'/'train').glob('*_0_0.png'))
    assert len(list((destination/'images'/'train').glob('*.png'))) == report['detail_tiles']+1


def test_sync_never_falls_back_to_old_review_after_a_new_edit(tmp_path):
    root = tmp_path/'projects'
    image = tmp_path/'frame.png'
    image.write_bytes(picture(40))
    source = Project.create(root/'source','snooker')
    source.import_images([image])
    identity = source.rows()[0]['id']
    source.save_manual(identity,[dict(x=40,y=64,r=9,class_id=1)])
    source.review(identity)
    refreshed = Project(source.recognition_copy(root/'refresh'))
    pool = TrainingPool(tmp_path/'pool')
    assert pool.sync(root)['added'] == 1  # an untouched inference copy does not supersede the review
    pool.add(picture(90),'0 .5 .5 .1 .1','unrelated-zip')
    refreshed.save_manual(identity,[dict(x=40,y=64,r=9,class_id=2)])
    assert pool.sync(root)['removed'] == 1
    assert [row['group'] for row in pool.rows()] == ['unrelated-zip']
    refreshed.review(identity)
    assert pool.sync(root)['added'] == 1
    assert (pool.root/source.image(identity)['digest']/'label.txt').read_text().startswith('2 ')


def test_sync_bad_cached_image_leaves_previous_pool_intact(tmp_path):
    root = tmp_path/'projects'
    project = Project.create(root/'source','snooker')
    for name,x in [('a.png',40),('b.png',90)]:
        path = tmp_path/name
        path.write_bytes(picture(x))
        project.import_images([path])
    a,b = [row['id'] for row in project.rows()]
    project.save_manual(a,[dict(x=40,y=64,r=9,class_id=1)])
    project.review(a)
    pool = TrainingPool(tmp_path/'pool')
    pool.sync(root)
    saved = pool.root/project.image(a)['digest']/'label.txt'
    previous = saved.read_bytes()
    project.save_manual(a,[dict(x=40,y=64,r=9,class_id=2)])
    project.review(a)
    project.review(b)
    (project.root/'images'/project.image(b)['file']).write_bytes(picture(110))
    with pytest.raises(ValueError,match='b.png 无法同步'):
        pool.sync(root)
    assert len(pool.rows()) == 1 and saved.read_bytes() == previous
