# 视觉训练工作台

独立的斯诺克图片标注、识别和 YOLO 模型训练项目。macOS 下双击此目录里的 **视觉训练工作台.app** 即可打开。标注数据库、训练池和模型保存在本项目中。播放器和工作台共用上一级目录的 `.billiards-python` 运行环境。

## 从 GitHub 安装

本仓库包含代码和测试。图片、录像、训练数据和权重需在本地自行准备。配置 Python 3.10 后，在仓库目录执行：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python scripts/install_annotation_app.py
```

依赖锁定文件对应 macOS ARM64。使用相同环境的本机用户可以沿用共享虚拟环境。启动前如需预标注和训练，把兼容的初始台球权重放到 `models/billiards_v1.pt`。

## 日常流程

1. 在「图片标注」页打开既有项目，或导入单张图片、ZIP 图片包或视频精选帧。已迁移的项目位于 `data/annotation_projects/`，选中包含 `annotations.sqlite3` 的项目文件夹即可恢复。
2. 使用自动预标注辅助识别，逐张检查类别和位置，点击「确认复核」。非台球目标可标记为「其他（非台球）」。
3. 切到「模型训练」，点击「同步已复核标注」即可把本地复核结果送入训练池，无需 ZIP。修改图片后要重新确认复核，再同步一次。
4. 点击「开始训练」。训练完成后点击「确定，加载模型并返回标注」，即可用新模型重新识别。原有人工标注保存在原标注项目。
5. 若需要交给外部工具，在「图片标注」点击「导出标注」，导出同名 PNG、JSON 和 YOLO TXT 的 ZIP。训练页也可导入外部训练 ZIP。

## 本地数据

- `data/annotation_projects/` 保存标注项目。
- `data/training_workbench/` 保存训练池和数据集快照。
- `runs/train/` 保存训练历史和权重。已迁移的当前识别模型也保留在此目录。
- `models/` 保存初始模型。本机共用环境时，`.venv` 是指向共享运行环境的链接，升级依赖会同时影响两个程序。

命令行也可运行 `./scripts/start_annotation.sh`。回归测试可运行 `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests -q`。
