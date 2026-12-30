"""Validated local training pool and immutable datasets for each training run."""
import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import uuid
import zipfile

import cv2

from src.vision_tiles import tile_windows, crop_labels
from src.annotator.store import (Cancelled, IMAGE_TYPES, MAX_IMAGE_BYTES, MAX_PIXELS,
                                 Project, normalized_box, yolo_lines, rejection_boxes)

from src.ball_classes import SNOOKER_CLASSES, canonical_name

CLASSES = SNOOKER_CLASSES


def validate_labels(text):
    """Reject incompatible class IDs, corrupt coordinates and out-of-image boxes."""
    lines = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] not in tuple(str(index) for index in range(len(CLASSES))):
            raise ValueError(f'标签第 {number} 行无效，只支持斯诺克八色球编号 0～7')
        values = [float(value) for value in fields[1:]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('标签坐标必须为有限数值')
        x, y, width, height = values
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError('标签坐标必须是 YOLO 归一化坐标')
        if x-width/2 < -1e-6 or x+width/2 > 1+1e-6 or y-height/2 < -1e-6 or y+height/2 > 1+1e-6:
            raise ValueError('标签框超出图片范围')
        coordinates = [f'{value:.10f}' for value in values]
        if not all(float(value) > 0 for value in coordinates[2:]):
            raise ValueError(f'标签第 {number} 行的框在归一化后过小')
        lines.append(fields[0] + ' ' + ' '.join(coordinates))
    return '\n'.join(lines) + ('\n' if lines else '')


def validate_rejections(boxes):
    if not isinstance(boxes,list) or len(boxes)>2000:
        raise ValueError('非台球标注格式错误')
    result = []
    for box in boxes:
        if not isinstance(box,list) or len(box)!=4:
            raise ValueError('非台球区域需要四个归一化坐标')
        normalized = validate_labels('0 '+' '.join(str(value) for value in box))
        result.append([float(value) for value in normalized.split()[1:]])
    return result


def read_rejections(folder):
    path = Path(folder)/'rejections.json'
    return validate_rejections(json.loads(path.read_text())) if path.exists() else []


def labelme_box(shape, width, height):
    try:
        points = shape['points']
        if not isinstance(points,list) or len(points)!=2:
            raise ValueError
        (x1,y1),(x2,y2) = points
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (x1,y1,x2,y2)):
            raise ValueError
        if shape.get('shape_type','rectangle') == 'circle':
            radius = math.hypot(x2-x1,y2-y1)
            x1,y1,x2,y2 = max(0.,x1-radius),max(0.,y1-radius),min(width,x1+radius),min(height,y1+radius)
        elif shape.get('shape_type','rectangle') == 'rectangle':
            x1,x2 = sorted((x1,x2))
            y1,y2 = sorted((y1,y2))
        else:
            raise ValueError
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError('JSON 标注框格式无效或超出图片范围') from exc
    return normalized_box((x1,y1,x2,y2),width,height)


def check_labelme(document, labels, image_bytes):
    """Cross-check optional LabelMe data before any update reaches the pool."""
    if not isinstance(document,dict):
        raise ValueError('JSON 标注必须是对象')
    metadata = document.get('billiards')
    if metadata is not None:
        if not isinstance(metadata,dict) or metadata.get('classNames') != list(CLASSES):
            raise ValueError('类别方案与斯诺克八色球训练不一致')
        if metadata.get('reviewStatus') not in ('reviewed','edited'):
            raise ValueError('存在未经人工确认或修改的预标注，请先复核再导出')
        if not labels and metadata['reviewStatus'] != 'reviewed':
            raise ValueError('无台球标注的图片须确认复核后才能作为训练负样本')

    frame = Project._decode_image(image_bytes)
    height,width = frame.shape[:2]
    for key,actual in (('imageWidth',width),('imageHeight',height)):
        value = document.get(key)
        if value is not None and (type(value) is not int or value != actual):
            raise ValueError('JSON 记录的图片尺寸与实际图片不一致')
    if document.get('imageData') is not None:
        try:
            embedded = base64.b64decode(document['imageData'], validate=True)
            if embedded != image_bytes and Project._pixel_digest(Project._decode_image(embedded)) != Project._pixel_digest(frame):
                raise ValueError
        except (TypeError,ValueError,binascii.Error,cv2.error) as exc:
            raise ValueError('JSON 内嵌图片与同名图片不一致') from exc
    shapes = document.get('shapes',[])
    lines = [line.split() for line in labels.splitlines()]
    if not isinstance(shapes,list) or len(shapes)!=len(lines):
        raise ValueError('JSON 和 TXT 标注数量不一致')
    for number,(shape,line) in enumerate(zip(shapes,lines),1):
        name = shape.get('label') if isinstance(shape,dict) else None
        if not isinstance(name,str) or canonical_name(name) != CLASSES[int(line[0])]:
            raise ValueError(f'第 {number} 个标注的 JSON 类别与 TXT 不一致')
        # Older class-only JSON sidecars did not carry coordinates.
        if metadata is not None or 'points' in shape or 'shape_type' in shape:
            box = labelme_box(shape,width,height)
            if not all(abs(a-float(b)) <= 1e-6 for a,b in zip(box,line[1:])):
                raise ValueError(f'第 {number} 个标注的 JSON 坐标与 TXT 不一致')
    if 'rejectedShapes' not in document:
        return None
    shapes = document['rejectedShapes']
    if not isinstance(shapes,list) or any(not isinstance(shape,dict) for shape in shapes):
        raise ValueError('非台球排除区域格式错误')
    return [list(labelme_box(shape,width,height)) for shape in shapes]


class TrainingPool:
    """One directory per image hash. Atomic publication makes retries deduplicate."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def rows(self):
        return [json.loads(path.read_text()) for path in sorted(self.root.glob('*/meta.json'))]

    def add(self, image_bytes, labels, group, replace=False, rejections=None, expected_digest=None):
        frame = Project._decode_image(image_bytes)
        height, width = frame.shape[:2]
        if min(height, width) < 4 or height*width > MAX_PIXELS:
            raise ValueError('图片尺寸超出支持范围')
        labels = validate_labels(labels)
        digest = Project._pixel_digest(frame)
        if expected_digest is not None and digest != expected_digest:
            raise ValueError('项目缓存图片与标注记录不一致，请重新导入原图')
        destination = self.root/digest
        rejections_supplied = rejections is not None
        previous_rejections = read_rejections(destination) if destination.exists() else []
        rejections = previous_rejections if rejections is None else validate_rejections(rejections)
        meta = {'id':digest,'group':group,'objects':len(labels.splitlines()),'rejections':len(rejections),'has_rejections':rejections_supplied}
        if destination.exists():
            if (destination/'label.txt').read_text() != labels or previous_rejections != rejections:
                if not replace:
                    raise ValueError('相同图片存在不同标注，请先统一标注后重新导入')
                for name,text in (('label.txt',labels),('rejections.json',json.dumps(rejections)),('meta.json',json.dumps(meta))):
                    temporary = destination/(name+'.tmp')
                    temporary.write_text(text)
                    temporary.replace(destination/name)
                return True
            current_meta = json.loads((destination/'meta.json').read_text())
            next_meta = dict(current_meta)
            if rejections_supplied:
                next_meta.update(has_rejections=True,rejections=len(rejections))
            if expected_digest is not None:
                next_meta['group'] = group
            if next_meta != current_meta:
                temporary = destination/'meta.json.tmp'
                temporary.write_text(json.dumps(next_meta))
                temporary.replace(destination/'meta.json')
            return False
        temporary = Path(tempfile.mkdtemp(prefix='.import-', dir=self.root))
        try:
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise ValueError('图片无法保存')
            (temporary/'image.png').write_bytes(encoded.tobytes())
            (temporary/'label.txt').write_text(labels)
            (temporary/'rejections.json').write_text(json.dumps(rejections))
            (temporary/'meta.json').write_text(json.dumps(meta))
            os.rename(temporary, destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return True

    def sync(self, project_root, progress=lambda *args: None, extra_projects=()):
        """Stage the latest reviewed versions before changing the training pool."""
        added = duplicates = pending = conflicts = updated = removed = 0
        databases = {p.resolve() for p in Path(project_root).glob('*/annotations.sqlite3')}
        databases.update((Path(root)/'annotations.sqlite3').resolve() for root in extra_projects)
        projects = sorted(p for p in databases if p.is_file())
        latest = {}
        selections = {}
        project_groups = set()
        for number, database in enumerate(projects, 1):
            project = Project(database.parent)
            group = hashlib.sha256(str(project.root).encode()).hexdigest()[:16]
            project_groups.add(group)
            if project.classes != CLASSES:
                pending += len(project.rows())
                continue
            with project.connect() as connection:
                rows = [dict(row) for row in connection.execute('SELECT * FROM images')]
            for row in rows:
                digest = row['digest']
                selection = (row['selection_updated_ns'], bool(row['excluded']))
                selections[digest] = max(selections.get(digest, (-1, False)), selection)
                if row['excluded']:
                    continue
                if row['status'] not in ('reviewed','edited'):
                    # Model refresh copies may carry an earlier human timestamp,
                    # but they have no new human decision to supersede the source.
                    pending += 1
                    continue
                previous = latest.get(digest)
                if previous:
                    old = previous[0]
                    duplicates += 1
                    conflicts += old['circles'] != row['circles']
                    old_rank = (old['human_updated_ns'], old['status'] != 'reviewed')
                    new_rank = (row['human_updated_ns'], row['status'] != 'reviewed')
                    if old_rank >= new_rank:
                        continue
                latest[digest] = (row, project.root/'images'/row['file'], group)
            progress(number, f'整理标注项目 {number}/{len(projects)}')
        excluded = {digest for digest, (_, hidden) in selections.items() if hidden}
        blocked = set(excluded)
        with tempfile.TemporaryDirectory(prefix='.sync-', dir=self.root) as folder:
            staged = TrainingPool(Path(folder)/'pool')
            for number,(digest,(row,path,group)) in enumerate(latest.items(),1):
                if digest in excluded:
                    continue
                circles = json.loads(row['circles'])
                if row['status'] != 'reviewed' or any(circle['class_id'] == -2 for circle in circles):
                    pending += 1
                    blocked.add(digest)
                    continue
                try:
                    labels = yolo_lines(circles,row['width'],row['height'],CLASSES)
                    rejections = rejection_boxes(circles,row['width'],row['height'])
                    staged.add(path.read_bytes(),labels,group,rejections=rejections,expected_digest=digest)
                except (OSError,ValueError,cv2.error) as exc:
                    raise ValueError(f'{row["name"]} 无法同步：{exc}') from exc
                progress(number, f'校验已复核标注 {number}/{len(latest)}')
            valid = {row['id']:row for row in staged.rows()}
            for digest, row in valid.items():
                path = staged.root/digest
                destination = self.root/digest
                if not destination.exists():
                    path.rename(destination)
                    added += 1
                elif self.add((path/'image.png').read_bytes(),(path/'label.txt').read_text(),row['group'],
                              replace=True,rejections=read_rejections(path),expected_digest=digest):
                    updated += 1
                else:
                    duplicates += 1
            for row in self.rows():
                digest = row['id']
                if digest in blocked or (row['group'] in project_groups and digest not in valid):
                    shutil.rmtree(self.root/digest)
                    removed += 1
        return {'added':added,'updated':updated,'duplicates':duplicates,'pending':pending,
                'conflicts':conflicts,'removed':removed,'projects':len(projects)}

    def import_zip(self, path, progress=lambda *args: None):
        """Import flat triplets or images/labels YOLO packages, never extract paths."""
        added = duplicates = updated = 0
        group = uuid.uuid4().hex
        with zipfile.ZipFile(path) as archive:
            entries = {}
            for info in archive.infolist():
                name = info.filename.replace('\\','/')
                parts = PurePosixPath(name)
                if name.startswith('/') or '..' in parts.parts or ':' in name or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError('压缩包包含不安全路径')
                if info.is_dir() or '__MACOSX' in parts.parts or parts.name.startswith('.'):
                    continue
                if name in entries:
                    raise ValueError('压缩包有重名文件')
                entries[name] = info
            images = [name for name in entries if PurePosixPath(name).suffix.lower() in IMAGE_TYPES]
            if not images:
                raise ValueError('压缩包中没有图片')
            if len(entries) > 100_000:
                raise ValueError('压缩包文件超过 100000 个，请拆分导入')
            # Validate the entire package in staging before publishing any sample.
            with tempfile.TemporaryDirectory(prefix='.package-', dir=self.root) as folder:
                staged = TrainingPool(Path(folder)/'pool')
                paired_labels = set()
                for number, name in enumerate(images, 1):
                    image_path = PurePosixPath(name)
                    label_name = str(image_path.with_suffix('.txt'))
                    if label_name not in entries and 'images' in image_path.parts:
                        parts = list(image_path.with_suffix('.txt').parts)
                        parts[parts.index('images')] = 'labels'
                        label_name = '/'.join(parts)
                    if label_name not in entries:
                        raise ValueError(f'{image_path.name} 缺少同名 TXT，空图片也需空 TXT')
                    def read(member, limit):
                        info = entries[member]
                        if info.file_size > limit or info.flag_bits & 1:
                            raise ValueError('文件过大或已加密')
                        with archive.open(info) as stream:
                            raw = stream.read(limit+1)
                        if len(raw) > limit:
                            raise ValueError('文件超过大小限制')
                        return raw
                    if label_name in paired_labels:
                        raise ValueError(f'{image_path.name} 与另一张图片共用同一份 TXT，请使用不同文件名')
                    paired_labels.add(label_name)
                    try:
                        labels = validate_labels(read(label_name, 2*1024**2).decode('utf-8-sig'))
                        json_name = str(image_path.with_suffix('.json'))
                        image_bytes = read(name, MAX_IMAGE_BYTES)
                        rejections = None
                        if json_name in entries:
                            document = json.loads(read(json_name, 160*1024**2))
                            rejections = check_labelme(document, labels, image_bytes)
                        staged.add(image_bytes, labels, group, rejections=rejections)
                    except (ValueError,cv2.error) as exc:
                        raise ValueError(f'{image_path.name}：{exc}') from exc
                    progress(number, f'校验训练数据 {number}/{len(images)}')
                for row in staged.rows():
                    source = staged.root/row['id']
                    destination = self.root/row['id']
                    labels = (source/'label.txt').read_text()
                    existing = destination.exists()
                    previous_group = group
                    if existing:
                        previous_group = json.loads((destination/'meta.json').read_text())['group']
                    changed = self.add((source/'image.png').read_bytes(), labels, previous_group, replace=True, rejections=read_rejections(source) if row.get('has_rejections',False) else None)
                    if not changed:
                        duplicates += 1
                    elif existing:
                        updated += 1
                    else:
                        added += 1
        return {'added':added,'updated':updated,'duplicates':duplicates,'pending':0}

    def prepare(self, destination, allow_single=False, progress=lambda *args: None,
                cancelled=lambda: False):
        rows = self.rows()
        if not rows or not any(row['objects'] for row in rows):
            raise ValueError('请先同步或导入至少一张包含台球标注的图片')
        shared_validation = len(rows) == 1
        if shared_validation and not allow_single:
            raise ValueError('只有 1 张不同图片，请勾选允许小样本试训，或增加图片')
        destination = Path(destination)
        if destination.exists():
            raise ValueError('训练目录已存在，请创建新任务')
        groups = sorted({row['group'] for row in rows})
        # Keep an entire source project/package on one side whenever possible.
        grouped = len(groups) > 1
        units = groups if grouped else [row['id'] for row in rows]
        split_key = 'group' if grouped else 'id'
        positive_units = {row[split_key] for row in rows if row['objects']}
        if shared_validation:
            validation = {rows[0]['id']}
        else:
            # Keep one labelled unit in train. When independently possible, put a
            # second labelled unit in validation instead of reporting empty-label metrics.
            train_unit = next(unit for unit in units if unit in positive_units)
            val_candidates = [unit for unit in reversed(units) if unit != train_unit]
            val_candidates.sort(key=lambda unit: unit not in positive_units)
            val_units = set(val_candidates[:max(1,round(len(units)*.2))])
            validation = {row['id'] for row in rows if row[split_key] in val_units}
        train_rows = rows if shared_validation else [row for row in rows if row['id'] not in validation]
        validation_objects = sum(row['objects'] for row in rows if row['id'] in validation)
        destination.mkdir(parents=True)
        try:
            for split in ('train','val'):
                (destination/'images'/split).mkdir(parents=True)
                (destination/'labels'/split).mkdir(parents=True)
                (destination/'rejections'/split).mkdir(parents=True)
            tile_count = 0
            for number, row in enumerate(rows, 1):
                if cancelled():
                    raise Cancelled('已取消准备训练数据')
                progress(number, f'正在准备训练数据 {number}/{len(rows)}')
                split = 'val' if row['id'] in validation and not shared_validation else 'train'
                source = self.root/row['id']
                image_bytes = (source/'image.png').read_bytes()
                frame = Project._decode_image(image_bytes)
                labels = validate_labels((source/'label.txt').read_text())
                rejections = read_rejections(source)
                if (Project._pixel_digest(frame) != row['id'] or len(labels.splitlines()) != row['objects']
                        or len(rejections) != row.get('rejections',0)):
                    raise ValueError(f'第 {number} 张训练图片的内容与数据池记录不符，请重新同步或导入数据')
                height,width = frame.shape[:2]
                (destination/'images'/split/(row['id']+'.png')).write_bytes(image_bytes)
                (destination/'labels'/split/(row['id']+'.txt')).write_text(labels)
                (destination/'rejections'/split/(row['id']+'.json')).write_text(json.dumps(rejections))
                rejected_lines = ''.join('0 '+' '.join(str(value) for value in box)+'\n' for box in rejections)
                for window in tile_windows(width,height):
                    if cancelled():
                        raise Cancelled('已取消准备训练数据')
                    tile_labels = crop_labels(labels,width,height,window,skip_partial=True)
                    if tile_labels is None:
                        continue
                    left,top,right,bottom = window
                    stem = f'{row["id"]}_{left}_{top}'
                    image_path = destination/'images'/split/(stem+'.png')
                    if not cv2.imwrite(str(image_path),frame[top:bottom,left:right]):
                        raise ValueError('无法保存小球训练切片')
                    (destination/'labels'/split/(stem+'.txt')).write_text(tile_labels)
                    clipped = crop_labels(rejected_lines,width,height,window)
                    rejected_boxes = [[float(value) for value in line.split()[1:]] for line in clipped.splitlines()]
                    (destination/'rejections'/split/(stem+'.json')).write_text(json.dumps(rejected_boxes))
                    tile_count += 1
            # Generated local-only YAML is resolved by YOLO independently of cwd.
            import yaml
            (destination/'data.yaml').write_text(yaml.safe_dump({'path':str(destination.resolve()),
                'train':'images/train','val':'images/train' if shared_validation else 'images/val','names':dict(enumerate(CLASSES))},allow_unicode=True))
            report = {'images':len(rows),'train':len(train_rows),'val':len(validation),'grouped':grouped,'shared_validation':shared_validation,'detail_tiles':tile_count,
                      'validation_objects':validation_objects}
            (destination/'dataset_info.json').write_text(json.dumps(report,indent=2))
            if cancelled():
                raise Cancelled('已取消准备训练数据')
            return report
        except BaseException:
            shutil.rmtree(destination)
            raise
