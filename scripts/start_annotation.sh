#!/usr/bin/env bash
set -euo pipefail
# 相对脚本定位运行环境，绝不写死用户主目录。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "请先按 README.md 准备 Python 虚拟环境。" >&2
    exit 1
fi
cd "$PROJECT_DIR"
exec "$PYTHON" "$PROJECT_DIR/scripts/annotate_billiards.py" "$@"
