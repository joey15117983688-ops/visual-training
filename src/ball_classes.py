"""Shared snooker class IDs for annotation, training, export and inference."""
SNOOKER_CLASSES = ('red_ball','white_ball','black_ball','pink_ball','green_ball',
                   'blue_ball','brown_ball','yellow_ball')
CLASS_LABELS = {'ball':'普通球','red_ball':'红球','white_ball':'白球','black_ball':'黑球',
                'pink_ball':'粉球','green_ball':'绿球','blue_ball':'蓝球',
                'brown_ball':'棕球','yellow_ball':'黄球'}
CLASS_COLORS = {'ball':'#FBBF24','red_ball':'#EF4444','white_ball':'#F8FAFC',
                'black_ball':'#A78BFA','pink_ball':'#F472B6','green_ball':'#4ADE80',
                'blue_ball':'#60A5FA','brown_ball':'#D49A6A','yellow_ball':'#FDE047'}
BALL_NAMES = set(CLASS_LABELS) | {'billiard_ball'}


def canonical_name(name):
    if name in ('billiard_ball','billiards_ball'):
        return 'ball'
    if name+'_ball' in CLASS_LABELS:
        return name+'_ball'
    return name
