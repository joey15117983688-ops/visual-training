"""Independent annotation workflow: safety, persistence, races and YOLO pairing."""
import base64
import json
from pathlib import Path
import stat
import zipfile

import cv2
import numpy as np
import pytest

from src.annotator.auto import proposals
from src.annotator.store import Cancelled, Project, validate_circles, yolo_lines


def image_bytes(seed=1, shape=(180,320,3)):
    frame=np.full(shape,(35,150,35),np.uint8)
    cv2.circle(frame,(60+seed*10,70),12,(240,240,240),-1)
    cv2.circle(frame,(180,100),14,(10,10,10),-1)
    ok,encoded=cv2.imencode('.png',frame);assert ok
    return encoded.tobytes()


def archive(tmp_path,name='images.zip',entries=None):
    path=tmp_path/name
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as zf:
        for key,value in (entries or {'a/frame.png':image_bytes(1),'b/frame.png':image_bytes(2)}).items():zf.writestr(key,value)
    return path


@pytest.fixture
def project(tmp_path):
    p=Project.create(tmp_path/'project','three');p.import_zips([archive(tmp_path)]);return p


def test_import_many_zips_duplicate_names_and_pixels(tmp_path):
    a=archive(tmp_path,'a.zip');b=archive(tmp_path,'b.zip',{'same.png':image_bytes(1),'three.JPG':image_bytes(3),'ignore.txt':b'hello'})
    p=Project.create(tmp_path/'project')
    report=p.import_zips([a,b])
    assert report['added']==3 and report['duplicates']==1 and report['skipped']==1
    rows=p.rows();assert len(rows)==3 and len({p.image(r['id'])['file'] for r in rows})==3
    assert rows[0]['name']==rows[1]['name']=='frame.png'
    assert len(list((p.root/'images').glob('*.png')))==3
    reopened=Project(p.root);assert reopened.rows()==rows and reopened.mode=='three'


@pytest.mark.parametrize('bad_name',['../escape.png','/escape.png','..\\escape.png','C:/escape.png'])
def test_zip_traversal_rejected_without_extracting(tmp_path,bad_name):
    p=Project.create(tmp_path/'p');source=archive(tmp_path,entries={bad_name:image_bytes()})
    with pytest.raises(ValueError,match='不安全'):p.import_zips([source])
    assert not p.rows() and not (tmp_path/'escape.png').exists()


def test_zip_symlink_rejected(tmp_path):
    path=tmp_path/'link.zip'
    with zipfile.ZipFile(path,'w') as zf:
        info=zipfile.ZipInfo('target.png');info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
        zf.writestr(info,'/private/image.png')
    with pytest.raises(ValueError,match='符号链接'):Project.create(tmp_path/'p').import_zips([path])


def test_zip_with_late_invalid_member_leaves_project_unchanged(tmp_path):
    project = Project.create(tmp_path/'project')
    path = archive(tmp_path, entries={'valid.png': image_bytes(), '../invalid.png': image_bytes(2)})
    with pytest.raises(ValueError, match='不安全'):
        project.import_zips([path])
    assert not project.rows()
    assert not list((project.root/'images').iterdir())


def test_corrupt_nonimage_and_macos_sidecars_skip(tmp_path):
    source=archive(tmp_path,entries={'__MACOSX/file.png':image_bytes(),'._file.png':image_bytes(),'bad.png':b'not a picture','ok.png':image_bytes()})
    p=Project.create(tmp_path/'p');r=p.import_zips([source]);assert r['added']==1 and r['skipped']==3 and len(r['errors'])==1


def test_cancelled_import_keeps_completed_images_and_can_resume(tmp_path):
    p=Project.create(tmp_path/'p');source=archive(tmp_path);calls=[]
    with pytest.raises(Cancelled):p.import_zips([source],lambda *_:calls.append(1),lambda:bool(calls))
    assert len(p.rows())==1
    report=p.import_zips([source]);assert report['added']==1 and report['duplicates']==1


def test_model_cannot_overwrite_edit_or_review_even_if_prediction_started_first(project):
    row=project.image(project.rows()[0]['id']);identity=row['id']
    circle={'x':90.,'y':80.,'r':10.,'class_id':2,'origin':'manual'}
    project.begin_edit(identity);project.save_manual(identity,[circle])
    assert not project.apply_auto(identity,row['revision'],[])
    assert project.image(identity)['circles']==[circle]
    project.review(identity)
    assert not project.apply_auto(identity,project.image(identity)['revision'],[])
    assert project.image(identity)['status']=='reviewed'


def test_auto_results_persist_resume_and_error_retry(project):
    first=project.next_pending();assert project.apply_auto(first['id'],first['revision'],[])
    assert project.image(first['id'])['status']=='auto'
    second=project.next_pending();assert second['id']!=first['id']
    assert project.apply_auto(second['id'],second['revision'],error='decode failure')
    retried=Project(project.root).next_pending();assert retried['id']==second['id']
    assert project.apply_auto(second['id'],retried['revision'],[])
    assert project.next_pending() is None


@pytest.mark.parametrize('circle',[
    {'x':float('nan'),'y':20,'r':4,'class_id':0},
    {'x':20,'y':20,'r':-4,'class_id':0},
    {'x':-1,'y':20,'r':4,'class_id':0},
    {'x':20,'y':20,'r':4,'class_id':3},
    {'x':20,'y':20,'r':4,'class_id':True},
])
def test_invalid_circle_rejected(circle):
    with pytest.raises(ValueError):validate_circles([circle],320,180,('ball','white_ball','black_ball'))


def test_circle_to_yolo_normalized_bounds():
    data=[{'x':2,'y':3,'r':10,'class_id':2}]
    line=yolo_lines(data,100,50,('ball','white_ball','black_ball')).strip().split()
    assert int(line[0])==2
    assert list(map(float,line[1:]))==pytest.approx([.06,.13,.12,.26])


def test_export_one_to_one_with_explicit_negative_and_class_mapping(project,tmp_path):
    rows=project.rows()
    circle={'x':70.,'y':70.,'r':12.,'class_id':1}
    project.save_manual(rows[0]['id'],[circle]);project.review(rows[0]['id']);project.review(rows[1]['id'])
    output=tmp_path/'export.zip';result=project.export(output)
    assert result == {'images': 2}
    with zipfile.ZipFile(output) as zf:
        assert set(zf.namelist()) == {f'{stem}.{ext}' for stem in ('frame','frame_2') for ext in ('png','json','txt')}
        assert zf.read('frame_2.txt') == b''
        assert zf.read('frame.txt').decode().startswith('1 ')
        for stem, row_meta in zip(('frame', 'frame_2'), rows):
            row = project.image(row_meta['id'])
            image = zf.read(f'{stem}.png')
            assert image == (project.root/'images'/row['file']).read_bytes()
            annotation = json.loads(zf.read(f'{stem}.json'))
            assert annotation['imagePath'] == f'{stem}.png'
            assert base64.b64decode(annotation['imageData']) == image
            assert (annotation['imageWidth'], annotation['imageHeight']) == (320, 180)
            assert str(project.root) not in json.dumps(annotation)
        shape = json.loads(zf.read('frame.json'))['shapes'][0]
        assert shape['label'] == 'white_ball' and shape['shape_type'] == 'rectangle'
        assert shape['points'] == [[58.,58.],[82.,82.]]
        assert json.loads(zf.read('frame_2.json'))['shapes'] == []


def test_reviewed_only_does_not_silently_export_pending_as_negatives(project,tmp_path):
    with pytest.raises(ValueError,match='没有可导出'):project.export(tmp_path/'none.zip')
    result=project.export(tmp_path/'all.zip',reviewed_only=False);assert result['images']==2


def test_export_cancellation_leaves_existing_file_and_no_partial_zip(project,tmp_path):
    destination=tmp_path/'existing.zip';destination.write_bytes(b'keep');calls=[]
    with pytest.raises(Cancelled):
        project.export(destination,False,lambda *_:calls.append(1),lambda:bool(calls),overwrite=True)
    assert destination.read_bytes()==b'keep' and not list(tmp_path.glob('.annotation-export-*'))
    with pytest.raises(FileExistsError):project.export(destination,False)
    with pytest.raises(ValueError,match='目录之外'):project.export(project.root/'export.zip',False)


def test_export_one_image_contains_only_same_name_triplet(project,tmp_path):
    project.review(project.rows()[0]['id']);target=tmp_path/'one.zip';project.export(target)
    with zipfile.ZipFile(target) as zf:
        assert set(zf.namelist()) == {'frame.png','frame.json','frame.txt'}


def test_export_unicode_filenames_extract_without_overwriting(tmp_path):
    source = archive(tmp_path, entries={
        'a/é.png': image_bytes(1),
        'b/e\u0301.png': image_bytes(2),
        ('台球' * 60) + '.png': image_bytes(3),
    })
    project = Project.create(tmp_path/'p')
    project.import_zips([source])
    target = tmp_path/'labels.zip'
    project.export(target, reviewed_only=False)
    output = tmp_path/'extracted'
    with zipfile.ZipFile(target) as zf:
        zf.extractall(output)
    assert (output/'é.png').is_file()
    assert (output/'é_2.png').is_file()
    assert len(list(output.glob('*.png'))) == 3
    assert len(list(output.iterdir())) == 9


def test_predictions_only_balls_deduplicate_and_use_three_classes():
    frame=np.full((200,300,3),200,np.uint8);frame[90:110,140:160]=10
    predictions=[{'name':'billiards_table','box':[1,1,290,190],'confidence':.99},
        {'name':'billiard_ball','box':[140,90,160,110],'confidence':.9},
        {'name':'white_ball','box':[40,40,60,60],'confidence':.95},
        {'name':'billiard_ball','box':[40,40,60,60],'confidence':.8},
        {'name':'person','box':[80,80,120,120],'confidence':.99}]
    circles=proposals(frame,predictions,'three');assert len(circles)==2
    assert {c['class_id'] for c in circles}=={1,2}
    assert {c['class_id'] for c in proposals(frame,predictions,'single')}=={0}


def test_import_exif_orientation_is_baked_into_export_pixels(tmp_path):
    from io import BytesIO
    from PIL import Image
    frame=np.zeros((40,80,3),np.uint8);frame[:20,:40]=(200,50,40)
    image=Image.fromarray(frame);exif=Image.Exif();exif[274]=6;exif[315]='private-author'
    buf=BytesIO();image.save(buf,format='JPEG',exif=exif)
    source=archive(tmp_path,entries={'rotated.jpg':buf.getvalue()});p=Project.create(tmp_path/'p')
    p.import_zips([source]);row=p.image(p.rows()[0]['id'])
    assert (row['width'],row['height'])==(40,80)
    canonical=Image.open(p.root/'images'/row['file'])
    assert not canonical.getexif() and b'private-author' not in (p.root/'images'/row['file']).read_bytes()


def test_import_pixel_limit_checked_before_decode(tmp_path,monkeypatch):
    import src.annotator.store as store
    source=archive(tmp_path,entries={'large.png':image_bytes()});p=Project.create(tmp_path/'p')
    monkeypatch.setattr(store,'MAX_PIXELS',100)
    def fail(*args):raise AssertionError('Should reject header before decoding pixels')
    monkeypatch.setattr(store.cv2,'imdecode',fail)
    report=p.import_zips([source]);assert report['added']==0 and report['skipped']==1


def test_export_failure_does_not_replace_existing_zip(project,tmp_path):
    target=tmp_path/'out.zip';target.write_bytes(b'previous-export')
    row=project.image(project.rows()[0]['id']);(project.root/'images'/row['file']).unlink()
    with pytest.raises(ValueError,match="重新导入原图"):project.export(target,False,overwrite=True)
    assert target.read_bytes()==b'previous-export' and not list(tmp_path.glob('.annotation-export-*'))


@pytest.mark.parametrize('replacement', [None, b'not a PNG', image_bytes(3)])
def test_reimport_repairs_cached_image_without_losing_review(project, tmp_path, replacement):
    row = project.image(project.rows()[0]['id'])
    path = project.root/'images'/row['file']
    circle = {'x': 70., 'y': 70., 'r': 12., 'class_id': 1}
    project.save_manual(row['id'], [circle])
    project.review(row['id'])
    if replacement is None:
        path.unlink()
    else:
        path.write_bytes(replacement)

    original = tmp_path/'original.png'
    original.write_bytes(image_bytes())
    report = project.import_images([original])
    assert report['restored'] == 1 and report['added'] == 0
    saved = project.image(row['id'])
    assert saved['status'] == 'reviewed' and saved['circles'] == [circle]
    assert saved['file'] == row['file']
    assert np.array_equal(cv2.imread(str(path)), cv2.imread(str(original)))
    assert project.export(tmp_path/'repaired.zip')['images'] == 1
    assert project.import_images([original])['duplicates'] == 1


def test_special_pixel_rules_never_add_unsupported_table_or_pocket_as_ball():
    from src.annotator.auto import merge_specials
    predictions=[{'name':'billiards_table','box':[0,0,300,200],'confidence':.99},
                 {'name':'billiard_ball','box':[140,90,160,110],'confidence':.8}]
    specials=[{'name':'black_ball','box':[141,91,159,109],'confidence':.85,'yolo_supported':True},
              {'name':'white_ball','box':[5,5,15,15],'confidence':.9,'yolo_supported':False}]
    merged=merge_specials(predictions,specials)
    assert len(merged)==2 and merged[0]['name']=='billiards_table' and merged[1]['name']=='black_ball'
    assert predictions[1]['name']=='billiard_ball'


def test_desktop_launcher_is_separate_and_cannot_replace_another_app(tmp_path):
    import importlib.util
    script=Path(__file__).resolve().parents[1]/'scripts/install_annotation_app.py'
    spec=importlib.util.spec_from_file_location('install_annotation_app',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    target=tmp_path/'Annotation.app';module.install(target)
    text=(target/'Contents/MacOS/AnnotationLauncher').read_text()
    assert 'scripts/annotate_billiards.py' in text and 'main.py' not in text
    module.install(target)  # Own launcher is safely regenerable.
    foreign=tmp_path/'Other.app';foreign.mkdir();(foreign/'private.txt').write_text('keep')
    with pytest.raises(ValueError,match='其它应用'):module.install(foreign)
    assert (foreign/'private.txt').read_text()=='keep'


def test_non_ball_rejection_persists_but_is_not_a_yolo_class(project,tmp_path):
    identity=project.rows()[0]['id']
    circles=[{'x':30,'y':30,'r':8,'class_id':-1},{'x':90,'y':60,'r':10,'class_id':2}]
    project.save_manual(identity,circles);project.review(identity)
    assert Project(project.root).image(identity)['circles']==circles
    output=tmp_path/'rejected.zip';project.export(output)
    with zipfile.ZipFile(output) as z:
        txt=z.read('frame.txt').decode().splitlines()
        assert len(txt)==1 and txt[0].startswith('2 ')
        shapes=json.loads(z.read('frame.json'))['shapes']
        assert len(shapes)==1 and shapes[0]['label']=='black_ball'
    assert yolo_lines([circles[0]],320,180,project.classes)==''


def test_reidentify_never_requeues_manual_or_reviewed_annotations(project):
    identity=project.rows()[0]['id']
    assert project.requeue_auto(identity)
    row=project.image(identity)
    assert project.apply_auto(identity,row['revision'],[])
    assert project.requeue_auto(identity)
    project.save_manual(identity,[{'x':40,'y':40,'r':8,'class_id':2}])
    assert not project.requeue_auto(identity)
    project.review(identity)
    assert not project.requeue_auto(identity)


def test_trained_three_class_predictions_do_not_use_legacy_color_override():
    frame=np.zeros((100,100,3),np.uint8)
    prediction=[{'name':'ball','confidence':.8,'box':[30,30,50,50]}]
    assert proposals(frame,prediction,'three',color_fallback=False)[0]['class_id']==0
    prediction[0]['name']='black_ball'
    assert proposals(frame,prediction,'three',color_fallback=False)[0]['class_id']==2


def test_recognition_copy_cancellation_preserves_source_and_cleans_partial(project, tmp_path):
    identity=project.rows()[0]['id']
    project.review(identity)
    target=tmp_path/'reload'
    with pytest.raises(Cancelled):
        project.recognition_copy(target,cancelled=lambda:True)
    assert not target.exists()
    assert project.image(identity)['status']=='reviewed'


def test_legacy_upgrade_preserves_white_black_and_requires_color_for_generic(project):
    identity=project.rows()[0]['id']
    circles=[{'x':40+i*40,'y':40,'r':8,'class_id':i} for i in range(3)]
    project.save_manual(identity,circles);project.review(identity)
    project.upgrade_snooker()
    assert project.mode=='snooker' and len(project.classes)==8
    assert [c['class_id'] for c in project.image(identity)['circles']]==[-2,1,2]
    assert project.image(identity)['status']=='edited'
    with pytest.raises(ValueError,match='待分类'):
        project.export(project.root.parent/'invalid.zip',reviewed_only=False)
    assert Project(project.root).mode=='snooker'


def test_eight_colors_export_with_identical_json_and_txt_mapping(tmp_path):
    from src.ball_classes import SNOOKER_CLASSES
    project=Project.create(tmp_path/'eight','snooker')
    source=archive(tmp_path);project.import_zips([source])
    identity=project.rows()[0]['id']
    circles=[{'x':20+i*35,'y':60,'r':8,'class_id':i} for i in range(8)]
    project.save_manual(identity,circles);project.review(identity)
    destination=tmp_path/'eight.zip';project.export(destination)
    with zipfile.ZipFile(destination) as z:
        annotation=json.loads(z.read('frame.json'))
        assert [s['label'] for s in annotation['shapes']]==list(SNOOKER_CLASSES)
        assert [int(line.split()[0]) for line in z.read('frame.txt').decode().splitlines()]==list(range(8))
    assert [c['class_id'] for c in proposals(np.zeros((100,400,3),np.uint8),
        [{'name':name,'confidence':.9,'box':[i*45+2,10,i*45+20,28]} for i,name in enumerate(SNOOKER_CLASSES)],
        mode='snooker',color_fallback=False)]==list(range(8))


def test_touching_rack_balls_survive_while_duplicate_and_between_ball_circles_are_removed():
    import math
    frame=np.zeros((200,250,3),np.uint8)
    detections=[]
    centers=[]
    for row in range(5):
        for column in range(5-row):
            x,y=50+row*10+column*20,50+row*math.sqrt(3)*10
            centers.append((x,y))
            detections.append({'name':'red_ball','confidence':.95,'box':[x-10,y-10,x+10,y+10]})
            detections.append({'name':'red_ball','confidence':.6,'box':[x-7,y-6,x+13,y+14]})
            detections.append({'name':'red_ball','confidence':.4,'box':[x-7,y-12,x+27,y+22]})
    detections.append({'name':'white_ball','confidence':.95,'box':[20,40,40,60]})
    detections.append({'name':'black_ball','confidence':.7,'box':[41,41,61,61]})
    circles=proposals(frame,detections,'snooker',color_fallback=False)
    assert len(circles)==16 and sum(c['class_id']==0 for c in circles)==15
    assert sum(c['class_id']==1 for c in circles)==1
    for x,y in centers:
        assert any(math.hypot(c['x']-x,c['y']-y)<.01 for c in circles)


def test_excluded_image_not_exported_or_processed(tmp_path):
    import cv2
    import numpy as np
    from src.annotator.store import Project
    image=tmp_path/'image.png'
    cv2.imwrite(str(image),np.zeros((40,60,3),np.uint8))
    p=Project.create(tmp_path/'p','snooker');p.import_images([image])
    identity=p.rows()[0]['id'];revision=p.image(identity)['revision']
    p.set_excluded(identity,True)
    assert p.next_pending() is None
    assert not p.apply_auto(identity,revision,[])
    assert p.counts()=={}
    copy=Project(p.recognition_copy(tmp_path/'copy'))
    assert copy.image(identity)['excluded']
    import pytest
    with pytest.raises(ValueError):p.export(tmp_path/'out.zip',reviewed_only=False)


def test_export_rejects_same_size_image_replaced_after_review(project,tmp_path):
    row=project.image(project.rows()[0]['id'])
    project.review(row['id'])
    path=project.root/'images'/row['file']
    assert cv2.imwrite(str(path),np.zeros((row['height'],row['width'],3),np.uint8))
    with pytest.raises(ValueError,match='重新导入原图'):
        project.export(tmp_path/'out.zip')
    assert not (tmp_path/'out.zip').exists()
