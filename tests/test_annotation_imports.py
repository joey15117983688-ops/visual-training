"""Image/video entry routes, representative selection and bounded import behavior."""
import zipfile

import cv2
import numpy as np
import pytest

from src.annotator.store import Cancelled, Project
from src.annotator.sampling import representative_frames


def layout(x):
    frame=np.full((180,320,3),(30,140,30),np.uint8)
    cv2.rectangle(frame,(8,8),(311,171),(100,200,100),3)
    cv2.circle(frame,(x,90),12,(245,245,245),-1)
    return frame


def video(tmp_path, frames):
    path=tmp_path/'source.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(320,180))
    assert writer.isOpened()
    for frame in frames:writer.write(frame)
    writer.release()
    return path


def test_single_image_shares_zip_dedup_and_original_pixels(tmp_path):
    path=tmp_path/'球.png';assert cv2.imwrite(str(path),layout(80))
    p=Project.create(tmp_path/'project')
    result=p.import_images([path]);assert result['added']==1
    with zipfile.ZipFile(tmp_path/'images.zip','w') as zf:zf.write(path,'same.png')
    assert p.import_zips([tmp_path/'images.zip'])['duplicates']==1
    row=p.image(p.rows()[0]['id'])
    assert row['status']=='pending' and row['name']=='球.png'
    assert np.array_equal(cv2.imread(str(p.root/'images'/row['file'])),layout(80))


def test_bad_image_does_not_block_following_image(tmp_path):
    bad=tmp_path/'bad.jpg';bad.write_bytes(b'broken')
    good=tmp_path/'good.png';cv2.imwrite(str(good),layout(90))
    p=Project.create(tmp_path/'project')
    result=p.import_images([bad,good]);assert result['added']==1 and result['skipped']==1
    with pytest.raises(Cancelled):p.import_images([good],cancelled=lambda:True)


def test_repeated_video_layouts_not_imported_over_and_over(tmp_path):
    path=video(tmp_path,[layout(60)]*20+[layout(240)]*20+[layout(60)]*20)
    p=Project.create(tmp_path/'project')
    result=p.import_video(path,max_frames=12,interval=.2)
    assert result['added']==2
    assert all('_t' in row['name'] for row in p.rows())
    assert p.import_video(path,max_frames=12,interval=.2)['duplicates']==2


def test_limit_temporal_coverage_and_full_resolution(tmp_path):
    path=video(tmp_path,[layout(30+i*4) for i in range(60)])
    selected=list(representative_frames(path,max_frames=3,interval=.2))
    assert len(selected)==3
    assert [int(t//2) for t,_ in selected]==[0,1,2]
    assert all(frame.shape==(180,320,3) for _,frame in selected)


def test_clear_candidate_wins_over_blur(tmp_path):
    sharp=layout(100);blur=cv2.GaussianBlur(sharp,(31,31),8)
    path=video(tmp_path,[blur]*10+[sharp]*10)
    selected=list(representative_frames(path,max_frames=1,interval=.5))
    assert len(selected)==1 and selected[0][0]>=1.


def test_blank_video_and_invalid_source(tmp_path):
    path=video(tmp_path,[np.zeros((180,320,3),np.uint8)]*20)
    assert list(representative_frames(path))==[]
    with pytest.raises(ValueError,match='无法打开'):list(representative_frames(tmp_path/'missing.mp4'))


@pytest.mark.parametrize('limit,interval',[(0,1),(501,1),(True,1),(10,0),(10,float('nan'))])
def test_invalid_sampling_options(tmp_path,limit,interval):
    with pytest.raises(ValueError):list(representative_frames(tmp_path/'missing',limit,interval))


def test_cancel_keeps_saved_frames_and_releases_decoder(tmp_path,monkeypatch):
    from src.annotator import sampling
    real=sampling.cv2.VideoCapture
    captures=[]
    class Capture:
        def __init__(self,path):self.inner=real(path);self.released=False;captures.append(self)
        def __getattr__(self,name):return getattr(self.inner,name)
        def release(self):self.released=True;self.inner.release()
    monkeypatch.setattr(sampling.cv2,'VideoCapture',Capture)
    path=video(tmp_path,[layout(50)]*20+[layout(240)]*20)
    p=Project.create(tmp_path/'project')
    with pytest.raises(Cancelled):
        p.import_video(path,max_frames=4,interval=.2,cancelled=lambda:len(p.rows())>0)
    assert len(p.rows())==1 and captures[0].released


def test_reimport_excluded_image_restores_labels_and_new_images(tmp_path):
    import cv2
    import numpy as np
    import zipfile
    from src.annotator.store import Project
    p=Project.create(tmp_path/'project','snooker')
    first=tmp_path/'first.png';second=tmp_path/'second.png'
    cv2.imwrite(str(first),np.full((40,60,3),80,np.uint8))
    cv2.imwrite(str(second),np.full((40,60,3),120,np.uint8))
    p.import_images([first]);identity=p.rows()[0]['id']
    circles=[{'x':20,'y':20,'r':5,'class_id':2}]
    p.save_manual(identity,circles);p.review(identity)
    p.set_excluded(identity,True)
    report=p.import_images([first,second])
    assert report['restored']==1 and report['added']==1
    assert len(p.rows())==2 and p.image(identity)['circles']==circles
    assert p.image(identity)['status']=='reviewed'
    assert p.import_images([first])['duplicates']==1
    p.set_excluded(identity,True)
    with zipfile.ZipFile(tmp_path/'images.zip','w') as archive:archive.write(first,'renamed.png')
    assert p.import_zips([tmp_path/'images.zip'])['restored']==1
    assert len(p.rows())==2
