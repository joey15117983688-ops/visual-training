"""Persist the annotation model locally without replacing any model weights."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT/'data'/'annotation_models'/'active.json'
DEFAULT = ROOT/'models'/'billiards_v1.pt'
INCOMPLETE_RUN = '.workbench-incomplete'


def available_models():
    models = []
    for path in (ROOT/'runs'/'train').glob('workbench_*/weights/best.pt'):
        # Existing runs predate the marker, and remain usable. New runs keep it
        # until the training subprocess has exited successfully.
        if (path.parents[1]/INCOMPLETE_RUN).exists():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size and path.is_file():
            models.append((stat.st_mtime_ns, path))
    models.sort(reverse=True)
    return [DEFAULT] + [path for _, path in models]


def selected_model():
    try:
        path = Path(json.loads(SETTINGS.read_text())['model'])
        if not path.is_absolute():
            path = ROOT/path
        if path.is_file():
            return path.resolve()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT


def select_model(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError('模型文件不存在')
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS.with_suffix('.tmp')
    reference = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    temporary.write_text(json.dumps({'model':str(reference)}))
    temporary.replace(SETTINGS)
