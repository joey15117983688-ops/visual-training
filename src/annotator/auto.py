"""Convert existing-model ball predictions to editable circle proposals."""
# 这里只生成待复核候选，不是人工真值；复用已有权重和黑白球像素规则，不训练模型。
# 八色类别依据项目模式映射，旧模型含球桌的编号不能直接用于训练标注。

import math
import cv2
import numpy as np

from src.ball_classes import BALL_NAMES, canonical_name
from .store import MODES


def proposals(frame, predictions, mode='single', confidence=.25, color_fallback=True):
    """Exclude table/person classes and deduplicate overlapping ball proposals.

    These are proposals, never reviewed truth. Black labeling in three-class mode
    uses a conservative central-pixel heuristic because the current model does not
    have a learned black-ball class; users must verify it under unusual lighting.
    """
    h,w = frame.shape[:2]; result = []
    for item in sorted(predictions, key=lambda p:float(p['confidence']), reverse=True):
        name = canonical_name(item['name'])
        if name not in BALL_NAMES or float(item['confidence']) < confidence:
            continue
        a,b,c,d = map(float,item['box'])
        if not all(math.isfinite(v) for v in (a,b,c,d)):continue
        a,c = max(0.,a),min(float(w),c); b,d = max(0.,b),min(float(h),d)
        if min(c-a,d-b)<2 or max(c-a,d-b)/min(c-a,d-b)>2:continue
        x,y,r = (a+c)/2,(b+d)/2,max(c-a,d-b)/2
        # Class-independent disk suppression across full-frame, tile and fallback
        # candidates. The margin tolerates localization error for touching balls.
        if any(math.hypot(x-p['x'],y-p['y']) < .8*(r+p['r']) for p in result):
            continue
        cls = 0
        if mode == 'snooker':
            cls = MODES[mode].index(name) if name in MODES[mode] else -2
        elif mode == 'three':
            if item['name']=='white_ball':cls=1
            elif item['name']=='black_ball':cls=2
            elif color_fallback:
                crop=frame[max(0,int(y-r*.35)):min(h,int(y+r*.35+1)),max(0,int(x-r*.35)):min(w,int(x+r*.35+1))]
                if crop.size and np.median(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)[:,:,2])<65:cls=2
        result.append({'x':x,'y':y,'r':r,'class_id':cls,'origin':'auto'})
    return result


def merge_specials(predictions, specials):
    """Reuse the player's existing black/white pixel observations as proposals.

    A detected black/white pixel component can refine a generic ball's class or
    refine a supported missing proposal. Never rename a table/person box into a giant ball.
    """
    result=[dict(item) for item in predictions]
    for special in specials:
        a,b,c,d=special['box'];sx,sy=(a+c)/2,(b+d)/2;size=max(c-a,d-b)
        matched=False
        for item in result:
            if item['name'] not in BALL_NAMES:continue
            u,v,x,y=item['box'];other=max(x-u,y-v)
            if .4<=other/max(size,1)<=2.5 and math.hypot((u+x)/2-sx,(v+y)/2-sy)<.6*max(size,other):
                item['name']=special['name'];item['confidence']=max(float(item['confidence']),float(special['confidence']))
                matched=True
        if not matched and special.get('yolo_supported'):result.append(dict(special))
    return result
