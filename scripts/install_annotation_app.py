#!/usr/bin/env python3
"""Create a macOS launcher inside this independent project."""
from pathlib import Path
import plistlib
import shutil

ROOT=Path(__file__).resolve().parents[1]
IDENTIFIER='local.visualtraining.workbench'


def install(destination):
    """The bundle resolves its project relative to its own location."""
    destination=Path(destination);info_file=destination/'Contents'/'Info.plist'
    if destination.exists():
        if not info_file.exists() or plistlib.loads(info_file.read_bytes()).get('CFBundleIdentifier')!=IDENTIFIER:
            raise ValueError('目标位置已存在其它应用，已保留原文件')
    icon=ROOT/'assets'/'macos'/'Billiards.icns'
    contents=destination/'Contents';resources=contents/'Resources';binary=contents/'MacOS'
    resources.mkdir(parents=True,exist_ok=True);binary.mkdir(exist_ok=True)
    if icon.exists():shutil.copy2(icon,resources/'Billiards.icns')
    info={'CFBundleName':'视觉训练工作台','CFBundleDisplayName':'视觉训练工作台',
          'CFBundleIdentifier':IDENTIFIER,'CFBundleVersion':'1','CFBundleShortVersionString':'1.0',
          'CFBundlePackageType':'APPL','CFBundleExecutable':'AnnotationLauncher','NSHighResolutionCapable':True}
    if icon.exists():info['CFBundleIconFile']='Billiards.icns'
    info_file.write_bytes(plistlib.dumps(info))
    launcher=binary/'AnnotationLauncher'
    launcher.write_text('''#!/bin/bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
PROJECT_DIR="$(dirname -- "$APP_DIR")"
cd "$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs/annotation_model"
exec >>"$PROJECT_DIR/logs/annotation_model/desktop.log" 2>&1
unset PYTHONHOME PYTHONPATH
export QT_MAC_WANTS_LAYER=1
exec "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/annotate_billiards.py" "$@"
''')
    launcher.chmod(0o755);(contents/'PkgInfo').write_bytes(b'APPL????')
    return destination


if __name__=='__main__':
    import sys
    if sys.platform!='darwin':raise SystemExit('此启动器仅用于 macOS；其它平台请运行 scripts/annotate_billiards.py')
    install(ROOT/'视觉训练工作台.app')
    print('已在项目中创建启动应用：视觉训练工作台')
