"""Bounded-memory, deterministic representative video sampling for annotation."""
import math

import cv2
import numpy as np

from .store import Cancelled, MAX_PIXELS


def descriptor(frame):
    # Keep local changes (e.g. a single moving ball), not just a global histogram.
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, 108),
                      interpolation=cv2.INTER_AREA)


def distinct(a, b):
    delta = cv2.absdiff(a, b).astype(np.float32)
    # Global brightness/compression noise alone should not fill the image queue.
    delta = np.abs(delta - np.median(delta))
    return float(np.mean(delta)) > 2.5 or float(np.mean(np.partition(delta.ravel(), -104)[-104:])) > 18.


def representative_frames(path, max_frames=100, interval=1., progress=lambda *args: None,
                          cancelled=lambda: False):
    """Sample chronological windows and retain their clearest novel candidate.

    Each window yields at most one full-resolution image. Only one full frame and
    at most 500 small grayscale descriptors are retained. Sampling is sequential
    (grab/retrieve), avoiding inaccurate seeks in long-GOP videos. It still scans
    the video; interval limits analyzed frames, not decoder scan time.
    This cannot guarantee every collision or pot is included.
    """
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= 500:
        raise ValueError('抽帧上限必须为 1～500 张')
    if not math.isfinite(interval) or not .1 <= interval <= 60:
        raise ValueError('候选采样间隔必须为 0.1～60 秒')
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('视频无法打开，请检查文件或编码格式')
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count < 1:
            raise ValueError('无法读取视频时长或帧率，请转换为普通本地视频后重试')
        if cap.get(cv2.CAP_PROP_FRAME_WIDTH)*cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > MAX_PIXELS:
            raise ValueError('视频分辨率超过 6000 万像素')
        stride = max(1, round(fps*interval))
        window_frames = max(stride, math.ceil(count/max_frames))
        seen = []; best = None; bucket = 0; decoded = 0; accepted = 0; index = 0
        while True:
            if cancelled():
                raise Cancelled('已停止抽帧，已完成的图片已保存')
            if not cap.grab():
                break
            next_bucket = index // window_frames
            if next_bucket != bucket:
                if best is not None and accepted < max_frames:
                    score, seconds, frame, feature = best
                    seen.append(feature); accepted += 1
                    yield seconds, frame
                best = None; bucket = next_bucket
            if index % stride == 0 and accepted < max_frames:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    decoded += 1
                    feature = descriptor(frame)
                    quality = float(cv2.Laplacian(feature, cv2.CV_32F).var())
                    # Reject blank/very dark/featureless frames; compare to every
                    # retained sample so revisiting an old layout is deduplicated.
                    if feature.mean() > 8 and feature.std() > 3 and quality > 2:
                        novel = all(distinct(feature, old) for old in seen)
                        if novel and (best is None or quality > best[0]):
                            best = (quality, index/fps, frame, feature)
                progress(index, f'筛选视频 {min(100,index/count*100):.0f}% · 已选 {accepted} 张 · 上限 {max_frames} 张')
            index += 1
        if best is not None and accepted < max_frames:
            yield best[1], best[2]
        if decoded == 0:
            raise ValueError('视频没有可解码画面')
    finally:
        cap.release()
