"""Conservative local ball-color prototypes learned from the training annotations."""
import json
from pathlib import Path

import cv2
import numpy as np

from src.ball_classes import BALL_NAMES, SNOOKER_CLASSES

NAMES = ('ball','white_ball','black_ball')


def feature(frame, box):
    height,width = frame.shape[:2]
    left,top,right,bottom = box
    crop = frame[max(0,int(top)):min(height,int(bottom+.5)),
                 max(0,int(left)):min(width,int(right+.5))]
    if min(crop.shape[:2], default=0) < 4:
        return None
    crop = cv2.resize(crop,(48,48),interpolation=cv2.INTER_AREA)
    y,x = np.mgrid[:48,:48]
    radius = np.sqrt(((x-23.5)/24)**2+((y-23.5)/24)**2)
    values = []
    # Separate bright center reflections from the outer ball surface.
    for low,high in ((0,.4),(.4,.75),(.75,.92)):
        pixels = crop[(radius>=low)&(radius<high)]
        values.extend(np.percentile(pixels,[20,50,80],axis=0).ravel()/255.)
    return np.asarray(values,dtype=np.float32)


def context_feature(frame, box):
    """Surrounding pixels distinguish bright hardware from a ball on cloth."""
    left,top,right,bottom = box
    width,height = right-left,bottom-top
    crop = frame[max(0,int(top-height/2)):min(frame.shape[0],int(bottom+height/2)),
                 max(0,int(left-width/2)):min(frame.shape[1],int(right+width/2))]
    if not crop.size:
        return None
    return cv2.resize(crop,(8,8),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()/255.


def learn(data_yaml, destination):
    """Learn positive colors and explicit non-ball contexts from the same snapshot."""
    import yaml
    config = yaml.safe_load(Path(data_yaml).read_text())
    names = config['names']
    names = [names[index] for index in range(len(names))] if isinstance(names,dict) else names
    if tuple(names) not in (NAMES,SNOOKER_CLASSES):
        return
    root = Path(config.get('path',Path(data_yaml).parent))
    folder = root/config['train']
    if not folder.is_dir():
        return
    examples = []
    seen = set()
    per_class = {category:0 for category in [-1]+list(range(len(names)))}
    for path in sorted(folder.glob('*.png')):
        frame = cv2.imread(str(path))
        height,width = frame.shape[:2]
        label = root/'labels'/folder.name/(path.stem+'.txt')
        samples = [tuple(map(float,line.split())) for line in label.read_text().splitlines()]
        rejected_path = root/'rejections'/folder.name/(path.stem+'.json')
        if rejected_path.exists():
            samples.extend((-1,*box) for box in json.loads(rejected_path.read_text()))
        for category,x,y,w,h in samples:
            category = int(category)
            box = [(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]
            vector = feature(frame,box)
            context = context_feature(frame,box)
            if vector is None or context is None:
                continue
            key = (category,tuple(np.round(vector,3)),tuple(np.round(context,2)))
            if key not in seen and per_class[category]<200:
                examples.append({'class_id':category,'feature':vector.tolist(),'context':context.tolist()})
                per_class[category] += 1
                seen.add(key)
    destination = Path(destination)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps({'version':3,'classes':names,'examples':examples}))
    temporary.replace(destination)


class BallRefiner:
    def __init__(self, path):
        document = json.loads(Path(path).read_text())
        all_examples = document['examples']
        self.examples = [item for item in all_examples if item['class_id'] >= 0]
        self.names = document.get('classes',NAMES)
        self.features = np.asarray([item['feature'] for item in self.examples],dtype=np.float32)
        self.categories = np.asarray([item['class_id'] for item in self.examples])
        self.negative_contexts = np.asarray([item['context'] for item in all_examples
                                            if item['class_id']==-1 and 'context' in item],dtype=np.float32)
        self.positive_contexts = np.asarray([item['context'] for item in self.examples
                                            if 'context' in item],dtype=np.float32)

    def classify(self, frame, box):
        vector = feature(frame,box)
        if vector is None or not self.examples:
            return None
        distances = {}
        differences = np.mean(np.abs(self.features-vector),axis=1)
        for category in np.unique(self.categories):
            distances[int(category)] = float(differences[self.categories==category].min())
        ranked = sorted(distances.items(),key=lambda item:item[1])
        category,distance = ranked[0]
        alternative = ranked[1][1] if len(ranked)>1 else 1.
        # Leave ambiguous colors to the detector/manual review.
        if distance>.10 or alternative-distance<.025 or distance>alternative*.7:
            return None
        return category, max(.5,1-distance/.15)

    def rejected(self, frame, box):
        if not self.negative_contexts.size:
            return False
        context = context_feature(frame,box)
        if context is None:
            return False
        negative = float(np.mean(np.abs(self.negative_contexts-context),axis=1).min())
        positive = float(np.mean(np.abs(self.positive_contexts-context),axis=1).min()) if self.positive_contexts.size else 1.
        return negative < .07 and negative < positive*.8 and positive-negative > .015

    def refine(self, frame, predictions, geometry=()):
        result = []
        for item, is_detection in [(value,True) for value in predictions] + [(value,False) for value in geometry]:
            if item['name'] not in BALL_NAMES:
                continue
            if self.rejected(frame,item['box']):
                continue
            classified = self.classify(frame,item['box'])
            if classified:
                category,confidence = classified
                item = dict(item, name=self.names[category], confidence=max(float(item['confidence']),confidence))
                result.append(item)
            elif is_detection:
                result.append(item)
        return result
