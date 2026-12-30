#!/usr/bin/env python3
"""Real YOLO preannotation in a separate process; stdout is JSON lines only."""
# 只读取本地现有权重，按图片串行推理；stdout 是 JSON 行协议，模型日志转 stderr。
# 取消时不把尚未完成的图片保存为空标注；恢复任务仅处理待标注/失败记录。

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import signal
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=ROOT/'models/billiards_v1.pt')
    parser.add_argument('--confidence',type=float,default=.25)
    args=parser.parse_args()
    if not .01<=args.confidence<=1:raise ValueError('置信度必须在 0.01–1 之间')
    if not args.model.is_file():raise ValueError('本地台球权重不存在，仍可手动画圈标注')
    config=ROOT/'logs'/'annotation_model';config.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(config)
    stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    from src.annotator.store import Project
    from src.annotator.auto import merge_specials, proposals
    from src.target_balls import target_balls
    from src.vision_tiles import tile_windows
    import cv2
    def emit(**payload):print(json.dumps(payload,ensure_ascii=False),flush=True)
    with redirect_stdout(sys.stderr):
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        model=YOLO(str(args.model))
    refiner = None
    geometry_model = None
    exemplar_file = args.model.parent/'ball_refiner.json'
    if exemplar_file.exists():
        from src.annotator.ball_refiner import BallRefiner
        refiner = BallRefiner(exemplar_file)
        with redirect_stdout(sys.stderr):
            geometry_model = YOLO(str(ROOT/'models'/'billiards_v1.pt'))
    learned_ball_classes = {'white_ball', 'black_ball'}.issubset(set(model.names.values()))
    project=Project(args.project); cursor=0; completed=0
    total=sum(project.counts().get(s,0) for s in ('pending','error'))
    emit(kind='ready',total=total,model=args.model.name,learned_ball_classes=learned_ball_classes)
    while not stop[0]:
        row=project.next_pending(cursor)
        if row is None:break
        cursor=row['id']; error=''; circles=[]
        try:
            frame=cv2.imread(str(project.root/'images'/row['file']))
            if frame is None:raise ValueError('项目图片无法读取，请重新导入原 ZIP')
            regions = [(0,0,frame)]
            if learned_ball_classes:
                height,width = frame.shape[:2]
                regions.extend((left,top,frame[top:bottom,left:right])
                               for left,top,right,bottom in tile_windows(width,height))
            items = []
            for left,top,region in regions:
                if stop[0]:
                    break
                with redirect_stdout(sys.stderr):
                    size = int(model.overrides.get('imgsz',640)) if learned_ball_classes else 960
                    prediction=model.predict(region,device='cpu',imgsz=size,conf=args.confidence,verbose=False)[0]
                for box in prediction.boxes:
                    x1,y1,x2,y2 = box.xyxy[0].cpu().tolist()
                    items.append({'name':prediction.names[int(box.cls[0])],
                                  'confidence':float(box.conf[0]),
                                  'box':[x1+left,y1+top,x2+left,y2+top]})
            if stop[0]:
                break
            if refiner is not None:
                with redirect_stdout(sys.stderr):
                    fallback = geometry_model.predict(frame,device='cpu',imgsz=960,conf=args.confidence,verbose=False)[0]
                geometry = [{'name':fallback.names[int(box.cls[0])],'confidence':float(box.conf[0]),
                             'box':box.xyxy[0].cpu().tolist()} for box in fallback.boxes]
                items = refiner.refine(frame, items, geometry)
            if not learned_ball_classes:
                try:
                    items=merge_specials(items,target_balls(frame,items))
                except (ValueError,cv2.error):
                    pass  # Retain model observations if legacy pixel evidence is unavailable.
            circles=proposals(frame,items,project.mode,args.confidence,color_fallback=not learned_ball_classes)
        except Exception as exc:
            error=str(exc)
        if stop[0]:break  # Do not turn a killed/cancelled in-flight image into an empty annotation.
        applied=project.apply_auto(row['id'],row['revision'],circles,error)
        completed+=1
        emit(kind='image',id=row['id'],completed=completed,total=total,applied=applied,error=error)
    emit(kind='done',completed=completed,paused=bool(stop[0]))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'kind':'error','error':str(exc)},ensure_ascii=False),flush=True)
        sys.exit(1)
