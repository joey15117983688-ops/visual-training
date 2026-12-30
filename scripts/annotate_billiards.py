#!/usr/bin/env python3
"""Launch the local ZIP-to-circles-to-YOLO annotation workstation."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,help='打开既有标注项目目录')
    args=parser.parse_args()
    from PyQt5.QtWidgets import QApplication
    from src.annotator.window import AnnotationWindow
    app=QApplication([sys.argv[0]]);app.setApplicationName('视觉训练工作台')
    window=AnnotationWindow(args.project);window.show()
    return app.exec_()


if __name__=='__main__':sys.exit(main())
