"""Local annotation project and YOLO export. No model imports or network IO; Qt only reads image headers during import."""
# 项目以 SQLite 保存每张图片的圆圈、类别、复核状态和修订号；图片本身单独落盘。
# 自动进程提交时必须匹配旧修订号，手工编辑/复核后旧预测不得覆盖。
# ZIP 只读取成员字节，不按压缩包提供的路径解压；规范化 PNG 统一方向并去除 EXIF。
# 导出才将圆转换为 YOLO 检测外接框，界面没有矩形标注工具。

from contextlib import contextmanager
import base64
import re
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
import tempfile
import time
import unicodedata
import uuid
import zipfile

import cv2
import numpy as np

from src.ball_classes import SNOOKER_CLASSES

MODES = {'single': ('ball',), 'three': ('ball', 'white_ball', 'black_ball'), 'snooker': SNOOKER_CLASSES}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
MAX_IMAGE_BYTES = 96 * 1024**2
MAX_PIXELS = 60_000_000
STATUSES = {'pending': '待预标注', 'auto': '待复核', 'edited': '已修改·待确认',
            'reviewed': '已复核', 'error': '预标注失败'}


class Cancelled(Exception):
    """Cooperative cancellation keeps imported rows but discards partial exports."""


def validate_circles(circles, width, height, classes):
    """All saved geometry is original-image pixels, never screen/zoom coordinates."""
    if not isinstance(circles, list) or len(circles) > 2000:
        raise ValueError('圆圈数据格式错误或数量超过 2000')
    result = []
    for c in circles:
        x, y, r = (float(c[k]) for k in ('x', 'y', 'r'))
        cls = c['class_id']
        if isinstance(cls, bool) or not isinstance(cls, int) or not (cls in (-1,-2) or 0 <= cls < len(classes)):
            raise ValueError('圆圈类别无效')
        if not all(math.isfinite(v) for v in (x, y, r)):
            raise ValueError('圆圈坐标必须为有限数值')
        if not 0 <= x <= width or not 0 <= y <= height or not 0 < r <= math.hypot(width, height):
            raise ValueError('圆心必须在图内，半径必须大于零且不超过图像对角线')
        item = {'x': x, 'y': y, 'r': r, 'class_id': cls}
        if c.get('origin') in ('auto', 'manual'):
            item['origin'] = c['origin']
        result.append(item)
    return result


def circle_bounds(circle, width, height):
    """Clip a circle's bounding box in original-image pixels."""
    x, y, radius = (circle[key] for key in ('x', 'y', 'r'))
    return max(0., x-radius), max(0., y-radius), min(float(width), x+radius), min(float(height), y+radius)


def normalized_box(bounds, width, height):
    left, top, right, bottom = bounds
    return ((left+right)/2/width, (top+bottom)/2/height,
            (right-left)/width, (bottom-top)/height)


def yolo_lines(circles, width, height, classes):
    """YOLO detect needs normalized boxes; only export converts circles to boxes.

    Edge circles are clipped to image bounds. The UI never exposes rectangle tools.
    Even an explicitly reviewed negative image gets its own empty TXT companion.
    """
    lines = []
    for c in validate_circles(circles, width, height, classes):
        # -1 is a rejected proposal, not an additional training class.
        if c['class_id'] == -2:
            raise ValueError('图片含待分类的旧普通球，请先选择具体颜色再导出或训练')
        if c['class_id'] == -1:
            continue
        values = normalized_box(circle_bounds(c, width, height), width, height)
        coordinates = [f'{value:.10f}' for value in values]
        if not all(float(value) > 0 for value in coordinates[2:]):
            raise ValueError('标注框太小，请检查圆圈半径')
        lines.append(str(c['class_id'])+' '+' '.join(coordinates))
    return '\n'.join(lines) + ('\n' if lines else '')


def rejection_boxes(circles, width, height):
    """Keep rejected regions separately from YOLO's positive class labels."""
    boxes = []
    for circle in circles:
        if circle['class_id'] != -1:
            continue
        boxes.append(list(normalized_box(circle_bounds(circle, width, height), width, height)))
    return boxes


class Project:
    """SQLite WAL gives the UI and model process atomic, revision-checked updates."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.db = self.root/'annotations.sqlite3'
        if not self.db.is_file():
            raise ValueError('这不是标注项目，请选择含 annotations.sqlite3 的项目目录')
        legacy_time = self.db.stat().st_mtime_ns
        with self.connect() as db:
            meta = dict(db.execute('SELECT key,value FROM meta'))
            columns = {row['name'] for row in db.execute('PRAGMA table_info(images)')}
            if 'human_updated_ns' not in columns:
                db.execute('ALTER TABLE images ADD COLUMN human_updated_ns INTEGER NOT NULL DEFAULT 0')
                db.execute("UPDATE images SET human_updated_ns=? WHERE status IN ('edited','reviewed')", (legacy_time,))
            for name in ('excluded','selection_updated_ns'):
                if name not in columns:
                    db.execute(f'ALTER TABLE images ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0')
        if meta.get('version') != '1' or meta.get('mode') not in MODES:
            raise ValueError('不支持的标注项目版本或类别配置')
        self.mode = meta['mode']; self.classes = MODES[self.mode]

    @classmethod
    def create(cls, root, mode='three'):
        root = Path(root)
        if mode not in MODES:
            raise ValueError('不支持的类别模式')
        if root.exists() and any(root.iterdir()):
            raise ValueError('请选择新的空目录，避免覆盖已有项目')
        root.mkdir(parents=True, exist_ok=True); (root/'images').mkdir()
        with sqlite3.connect(root/'annotations.sqlite3') as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                    file TEXT NOT NULL UNIQUE, width INTEGER NOT NULL, height INTEGER NOT NULL,
                    digest TEXT NOT NULL UNIQUE, circles TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending', revision INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '', human_updated_ns INTEGER NOT NULL DEFAULT 0,
                    excluded INTEGER NOT NULL DEFAULT 0, selection_updated_ns INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX image_status ON images(status,id);
            ''')
            db.executemany('INSERT INTO meta VALUES (?,?)', [('version','1'),('mode',mode)])
        return cls(root)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, include_excluded=False):
        query = 'SELECT id,name,status,excluded FROM images'
        if not include_excluded:
            query += ' WHERE excluded=0'
        with self.connect() as db:
            return [dict(r) for r in db.execute(query+' ORDER BY id')]

    def image(self, identity):
        with self.connect() as db:
            row = db.execute('SELECT * FROM images WHERE id=?', (identity,)).fetchone()
        if row is None:
            raise ValueError('图片不存在')
        result = dict(row); result['circles'] = json.loads(result['circles'])
        return result

    def counts(self):
        with self.connect() as db:
            return dict(db.execute('SELECT status,count(*) FROM images WHERE excluded=0 GROUP BY status'))

    def set_excluded(self, identity, excluded):
        with self.connect() as db:
            db.execute('UPDATE images SET excluded=?,selection_updated_ns=?,revision=revision+1 WHERE id=?',
                       (int(excluded),time.time_ns(),identity))

    def begin_edit(self, identity):
        # Mark the row before a drag begins: an in-flight model result cannot win.
        with self.connect() as db:
            db.execute("UPDATE images SET status='edited',revision=revision+1,error='' WHERE id=?", (identity,))

    def save_manual(self, identity, circles):
        row = self.image(identity)
        circles = validate_circles(circles, row['width'], row['height'], self.classes)
        with self.connect() as db:
            db.execute("UPDATE images SET circles=?,status='edited',revision=revision+1,error='',human_updated_ns=? WHERE id=?",
                       (json.dumps(circles, allow_nan=False), time.time_ns(), identity))

    def review(self, identity):
        if self.image(identity)["excluded"]:
            raise ValueError("请先恢复图片，再确认复核")
        if any(circle['class_id'] == -2 for circle in self.image(identity)['circles']):
            raise ValueError('还有待分类的球，请选择具体颜色后确认')
        with self.connect() as db:
            db.execute("UPDATE images SET status='reviewed',revision=revision+1,error='',human_updated_ns=? WHERE id=?", (time.time_ns(), identity))

    def apply_auto(self, identity, revision, circles=None, error=''):
        row = self.image(identity)
        circles = validate_circles(circles or [], row['width'], row['height'], self.classes)
        with self.connect() as db:
            changed = db.execute("""UPDATE images SET circles=?,status=?,error=?,revision=revision+1
                WHERE id=? AND revision=? AND excluded=0 AND status IN ('pending','error')""",
                (json.dumps(circles, allow_nan=False), 'error' if error else 'auto', error[:500], identity, revision)).rowcount
        return bool(changed)

    def upgrade_snooker(self):
        """Preserve old white/black labels and require explicit colors for generic balls."""
        if self.mode == 'snooker':
            return
        with self.connect() as db:
            rows = db.execute('SELECT id,circles,status FROM images').fetchall()
            for row in rows:
                circles = json.loads(row['circles'])
                for circle in circles:
                    if circle['class_id'] >= 0 and (self.mode == 'single' or circle['class_id'] == 0):
                        circle['class_id'] = -2
                status = 'edited' if row['status'] == 'reviewed' and any(c['class_id'] == -2 for c in circles) else row['status']
                db.execute('UPDATE images SET circles=?,status=?,revision=revision+1 WHERE id=?',
                           (json.dumps(circles),status,row['id']))
            db.execute("UPDATE meta SET value='snooker' WHERE key='mode'")
        self.mode = 'snooker'
        self.classes = MODES['snooker']

    def recognition_copy(self, destination, progress=lambda *args: None, cancelled=lambda: False):
        """Snapshot annotations before re-inference so human corrections remain recoverable."""
        destination = Path(destination)
        if destination.exists():
            raise ValueError('重新识别目录已存在')
        destination.mkdir(parents=True)
        try:
            (destination/'images').mkdir()
            with self.connect() as source, sqlite3.connect(destination/'annotations.sqlite3') as target:
                source.backup(target)
                target.execute("UPDATE images SET status='pending',circles='[]',error='',revision=revision+1 WHERE excluded=0")
                rows = target.execute('SELECT file FROM images ORDER BY id').fetchall()
            for number, (filename,) in enumerate(rows, 1):
                if cancelled():
                    raise Cancelled('已取消重新加载')
                shutil.copyfile(self.root/'images'/filename, destination/'images'/filename)
                progress(number, f'正在刷新标注图片 {number}/{len(rows)}')
            return str(destination)
        except BaseException:
            shutil.rmtree(destination)
            raise

    def requeue_auto(self, identity):
        """Explicit re-inference only for automatic proposals, guarded against manual edits."""
        with self.connect() as db:
            return bool(db.execute("UPDATE images SET status='pending',revision=revision+1,error='' WHERE id=? AND excluded=0 AND status IN ('auto','error','pending')",
                                   (identity,)).rowcount)

    def next_pending(self, after=0):
        with self.connect() as db:
            row = db.execute("SELECT id FROM images WHERE id>? AND excluded=0 AND status IN ('pending','error') ORDER BY id LIMIT 1", (after,)).fetchone()
        return self.image(row[0]) if row else None

    @staticmethod
    def _decode_image(raw):
        # Header check precedes allocating a potentially enormous pixel buffer.
        from PyQt5.QtGui import QImageReader
        from PyQt5.QtCore import QBuffer, QByteArray, QIODevice
        buffer = QBuffer(); buffer.setData(QByteArray(raw)); buffer.open(QIODevice.ReadOnly)
        reader = QImageReader(buffer); size = reader.size()
        if size.isValid() and size.width()*size.height() > MAX_PIXELS:
            raise ValueError('单图超过 6000 万像素，请先缩小图片')
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('图片无法解码')
        return frame

    @staticmethod
    def _pixel_digest(frame):
        height, width = frame.shape[:2]
        digest = hashlib.sha256(np.asarray([height, width], np.int64).tobytes())
        digest.update(memoryview(np.ascontiguousarray(frame)))
        return digest.hexdigest()

    def _cached_image_matches(self, path, digest):
        try:
            # Imported images are already validated, but a cached file may have
            # been deleted, truncated, or replaced outside the workbench.
            return self._pixel_digest(self._decode_image(path.read_bytes())) == digest
        except (OSError, ValueError, cv2.error):
            return False

    @staticmethod
    def _write_png(path, frame):
        ok, encoded = cv2.imencode('.png', frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError('无法规范化图片')
        fd, filename = tempfile.mkstemp(dir=path.parent, prefix='.import-')
        temporary = Path(filename)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(encoded)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _store_frame(self, frame, name):
        """All import routes share pixel deduplication and canonical PNG storage."""
        h, w = frame.shape[:2]
        if h*w > MAX_PIXELS or min(h,w) < 4:
            raise ValueError('图片分辨率不在支持范围')
        digest = self._pixel_digest(frame)
        with self.connect() as db:
            existing = db.execute('SELECT id,file,excluded FROM images WHERE digest=?', (digest,)).fetchone()
            if existing:
                path = self.root/'images'/existing['file']
                repaired = not self._cached_image_matches(path, digest)
                if repaired:
                    self._write_png(path, frame)
                if existing['excluded']:
                    # Reimport is an explicit selection: restore the existing row
                    # and its human annotations instead of silently deduplicating it.
                    db.execute('UPDATE images SET excluded=0,selection_updated_ns=?,revision=revision+1 WHERE id=?',
                               (time.time_ns(),existing['id']))
                    return 'restored'
                if repaired:
                    # Discard any in-flight prediction that read the damaged file.
                    db.execute('UPDATE images SET revision=revision+1 WHERE id=?', (existing['id'],))
                    return 'restored'
                return False
            filename = uuid.uuid4().hex + '.png'
            path = self.root/'images'/filename
            try:
                self._write_png(path, frame)
                db.execute('INSERT INTO images(name,file,width,height,digest) VALUES (?,?,?,?,?)',
                           (Path(name).name,filename,w,h,digest))
            except BaseException:
                path.unlink(missing_ok=True); raise
        return True

    def import_images(self, paths, progress=lambda *args: None, cancelled=lambda: False):
        """Import one or many ordinary image files without modifying originals."""
        report = {'added': 0, 'restored': 0, 'duplicates': 0, 'skipped': 0, 'errors': []}
        for number, source in enumerate(paths, 1):
            if cancelled():
                raise Cancelled('已停止导入，已完成的图片已保存')
            source = Path(source)
            try:
                if source.suffix.lower() not in IMAGE_TYPES or source.stat().st_size > MAX_IMAGE_BYTES:
                    raise ValueError('图片类型不支持或超过 96 MiB')
                with source.open('rb') as stream:
                    raw = stream.read(MAX_IMAGE_BYTES + 1)
                if len(raw) > MAX_IMAGE_BYTES:
                    raise ValueError('图片超过大小限制')
                added = self._store_frame(self._decode_image(raw), source.name)
                report['restored' if added == 'restored' else 'added' if added else 'duplicates'] += 1
            except (ValueError, RuntimeError, cv2.error, OSError) as exc:
                report['skipped'] += 1
                if len(report['errors']) < 30:
                    report['errors'].append(f'{source.name}: {exc}')
            progress(number, f'图片导入 {number}/{len(paths)} · 新增 {report["added"]} 张')
        return report

    def import_video(self, path, max_frames=100, interval=1., progress=lambda *args: None,
                     cancelled=lambda: False):
        """Keep clear, visually distinct samples; this is a heuristic, not event recognition."""
        from .sampling import representative_frames
        report = {'added': 0, 'restored': 0, 'duplicates': 0, 'skipped': 0, 'errors': []}
        for seconds, frame in representative_frames(path, max_frames, interval, progress, cancelled):
            if cancelled():
                raise Cancelled('已停止抽帧，已完成的图片已保存')
            name = f'{Path(path).stem}_t{seconds:010.3f}s.png'
            added = self._store_frame(frame, name)
            report['restored' if added == 'restored' else 'added' if added else 'duplicates'] += 1
        return report

    def import_zips(self, paths, progress=lambda *args: None, cancelled=lambda: False):
        """Read members individually; never extract paths supplied by a ZIP.

        Canonical PNGs fix orientation and strip EXIF/private metadata. Identical
        decoded pixels are deduplicated across ZIPs; original ZIPs remain untouched.
        Interrupted imports retain completed rows and may safely be imported again.
        """
        report = {'added': 0, 'restored': 0, 'duplicates': 0, 'skipped': 0, 'errors': []}
        processed = 0
        for archive in paths:
            with zipfile.ZipFile(archive) as zf:
                members = zf.infolist()
                if len(members) > 100_000:
                    raise ValueError('单个 ZIP 项目超过 100000 个，请拆分导入')
                # Validate the archive before it can change any project rows.
                for info in members:
                    name = info.filename.replace('\\', '/')
                    parts = PurePosixPath(name)
                    if name.startswith('/') or '..' in parts.parts or ':' in name or stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError('ZIP 含不安全路径或符号链接，已拒绝导入')
                for info in members:
                    if cancelled():
                        raise Cancelled('已停止导入，已完成的图片已保存')
                    name = info.filename.replace('\\', '/')
                    parts = PurePosixPath(name)
                    if info.is_dir() or '__MACOSX' in parts.parts or parts.name.startswith('.') or parts.suffix.lower() not in IMAGE_TYPES:
                        report['skipped'] += 1; continue
                    processed += 1
                    try:
                        if info.file_size > MAX_IMAGE_BYTES or info.flag_bits & 1:
                            raise ValueError('图片过大或 ZIP 文件已加密')
                        with zf.open(info) as stream:
                            raw = stream.read(MAX_IMAGE_BYTES + 1)
                        if len(raw) > MAX_IMAGE_BYTES:
                            raise ValueError('图片解压后超过大小限制')
                        added = self._store_frame(self._decode_image(raw), parts.name)
                        report['restored' if added == 'restored' else 'added' if added else 'duplicates'] += 1
                    except (ValueError, RuntimeError, cv2.error, OSError, zipfile.BadZipFile) as exc:
                        report['skipped'] += 1
                        if len(report['errors']) < 30:
                            report['errors'].append(f'{parts.name}: {exc}')
                    finally:
                        progress(processed, f'已导入 {report["added"]} 张 · 去重 {report["duplicates"]} 张 · 跳过 {report["skipped"]} 项')
        return report

    def export(self, destination, reviewed_only=True, progress=lambda *args: None,
               cancelled=lambda: False, overwrite=False):
        """Atomically export same-name PNG, LabelMe JSON and YOLO TXT triplets."""
        destination = Path(destination).resolve()
        if destination.is_relative_to(self.root):
            raise ValueError('请导出到项目目录之外，避免把导出包混入项目素材')
        if destination.exists() and not overwrite:
            raise FileExistsError('导出文件已存在，请换一个文件名')
        with self.connect() as db:
            query = "SELECT * FROM images WHERE excluded=0" + (" AND status='reviewed'" if reviewed_only else '') + ' ORDER BY id'
            rows = [dict(r) for r in db.execute(query)]
        if not rows:
            raise ValueError('没有可导出的图片；请先逐张确认复核，或取消“仅导出已复核”')
        used_names = set()
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.annotation-export-', suffix='.zip', dir=destination.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                for n, row in enumerate(rows, 1):
                    if cancelled(): raise Cancelled('已取消导出，原文件未改变')
                    # Leave room for extensions and collision suffixes under the
                    # 255-byte filename limit on common extraction filesystems.
                    original = unicodedata.normalize('NFC', Path(row['name']).stem)
                    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', original).strip(' .')[:120]
                    base = base.encode('utf-8')[:240].decode('utf-8', errors='ignore').rstrip(' .')
                    base = base or f'image_{row["id"]:08d}'
                    if base.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL',
                            *[f'COM{i}' for i in range(1, 10)], *[f'LPT{i}' for i in range(1, 10)]}:
                        base = '_' + base
                    stem = base
                    suffix = 2
                    # macOS also treats composed and decomposed names as equal.
                    while unicodedata.normalize('NFD', stem.casefold()) in used_names:
                        stem = f'{base}_{suffix}'
                        suffix += 1
                    used_names.add(unicodedata.normalize('NFD', stem.casefold()))
                    circles = validate_circles(json.loads(row['circles']), row['width'], row['height'], self.classes)
                    labels = yolo_lines(circles, row['width'], row['height'], self.classes)
                    image_name = f'{stem}.png'
                    try:
                        image_bytes = (self.root/'images'/row['file']).read_bytes()
                        frame = self._decode_image(image_bytes)
                        if (frame.shape[:2] != (row['height'], row['width'])
                                or self._pixel_digest(frame) != row['digest']):
                            raise ValueError('缓存图片与标注记录不一致')
                    except (OSError, ValueError, cv2.error) as exc:
                        raise ValueError(f'{row["name"]} 的项目图片已丢失或改变，请重新导入原图后再导出') from exc
                    del frame
                    shapes = []
                    rejected_shapes = []
                    for circle in circles:
                        left, top, right, bottom = circle_bounds(circle, row['width'], row['height'])
                        rejected = circle['class_id'] == -1
                        destination_shapes = rejected_shapes if rejected else shapes
                        destination_shapes.append({
                            'label': 'non_ball' if rejected else self.classes[circle['class_id']],
                            'points': [[left, top], [right, bottom]],
                            'group_id': None, 'shape_type': 'rectangle', 'flags': {'rejected':True} if rejected else {},
                        })
                    annotation = {
                        'version': '5.1.1', 'flags': {}, 'shapes': shapes, 'rejectedShapes': rejected_shapes,
                        'imagePath': image_name,
                        'billiards': {'reviewStatus': row['status'], 'classNames': list(self.classes)},
                        'imageData': base64.b64encode(image_bytes).decode('ascii'),
                        'imageHeight': row['height'], 'imageWidth': row['width'],
                    }
                    zf.writestr(image_name, image_bytes)
                    zf.writestr(f'{stem}.txt', labels)
                    zf.writestr(f'{stem}.json', json.dumps(annotation, ensure_ascii=False, indent=2))
                    progress(n, f'导出 {n}/{len(rows)} 组图片 + JSON + TXT')
            if cancelled(): raise Cancelled('已取消导出')
            os.replace(temp,destination)
        finally:
            Path(temp).unlink(missing_ok=True)
        return {'images': len(rows)}
