"""Deterministic overlapping windows shared by training and inference."""


def tile_windows(width, height, size=640):
    if max(width,height) <= size:
        return []
    def positions(length):
        last = max(0,length-size)
        return sorted(set(range(0,last+1,max(1,size*3//4))) | {last})
    return [(x,y,min(width,x+size),min(height,y+size))
            for y in positions(height) for x in positions(width)]


def crop_labels(labels, width, height, window, *, skip_partial=False):
    """Clip YOLO boxes; optionally reject a tile with visible but unlabelled targets."""
    left,top,right,bottom = window
    lines = []
    for line in labels.splitlines():
        category,x,y,w,h = line.split()
        x,y,w,h = float(x)*width,float(y)*height,float(w)*width,float(h)*height
        x1,y1 = max(left,x-w/2),max(top,y-h/2)
        x2,y2 = min(right,x+w/2),min(bottom,y+h/2)
        if x2<=x1 or y2<=y1:
            continue
        if (x2-x1)*(y2-y1)<.5*w*h:
            if skip_partial:
                return None
            continue
        values = (((x1+x2)/2-left)/(right-left),((y1+y2)/2-top)/(bottom-top),
                  (x2-x1)/(right-left),(y2-y1)/(bottom-top))
        lines.append(category+' '+' '.join(f'{value:.10f}' for value in values))
    return '\n'.join(lines)+('\n' if lines else '')
