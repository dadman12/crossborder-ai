"""
图像统计分析服务：包裹异常检测 + 注意力热区
- 基于真实像素统计（对比度 / 边缘密度 / 色调偏置 / 梯度峰值区域），无随机数
- 纯 OpenCV + numpy，不依赖深度学习框架
"""
import numpy as np
from PIL import Image


def _to_gray_edges(arr, W, H):
    """返回灰度矩阵与梯度能量矩阵"""
    if arr.ndim == 3:
        r, g, b = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        gray = arr.astype(np.float32)
    gy, gx = np.gradient(gray)
    edge = np.sqrt(gx * gx + gy * gy)
    return gray, edge


def _hotspots(edge, W, H, k=4):
    """基于梯度能量峰值做区域增长，返回热点（归一化坐标 + 强度）"""
    visited = np.zeros((H, W), dtype=bool)
    flat = edge.ravel()
    idx = np.argsort(-flat)
    pts = []
    for i in idx:
        if visited.flat[i]:
            continue
        v = flat[i]
        if v < 6 or len(pts) >= k:
            break
        px, py = int(i % W), int(i // W)
        stack = [(px, py)]
        visited[py, px] = True
        sx = sy = cnt = 0
        maxe = 0.0
        while stack:
            cx, cy = stack.pop()
            sx += cx
            sy += cy
            cnt += 1
            if edge[cy, cx] > maxe:
                maxe = float(edge[cy, cx])
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < W and 0 <= ny < H and not visited[ny, nx] and edge[ny, nx] > v * 0.4:
                    visited[ny, nx] = True
                    stack.append((nx, ny))
        pts.append({
            'x': round((sx / cnt) / W, 3),
            'y': round((sy / cnt) / H, 3),
            'r': round(min(0.3, max(0.08, (cnt ** 0.5) / W * 1.2)), 3),
            'intensity': round(min(1.0, 0.5 + maxe / 60), 3),
        })
    if not pts:
        pts = [{'x': 0.5, 'y': 0.5, 'r': 0.2, 'intensity': 0.4}]
    return pts


def anomaly_score(img: Image.Image):
    """包裹异常评分。返回 { score, types, hotspots, contrast, edge_ratio, blue_ratio }"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    W, H = 160, max(1, int(160 * img.height / img.width))
    small = img.resize((W, H))
    arr = np.asarray(small)
    gray, edge = _to_gray_edges(arr, W, H)

    # 对比度（灰度标准差）
    std = float(np.std(gray))
    contrast = min(1.0, std / 80.0)

    # 边缘密度
    norm_edge = min(1.0, float(np.sum(edge)) / (W * H * 120.0))

    # 蓝绿色调像素占比；仅作为颜色特征，不据此推断潮湿或低温。
    r_ = arr[..., 0].astype(np.int16)
    g_ = arr[..., 1].astype(np.int16)
    b_ = arr[..., 2].astype(np.int16)
    blue_ratio = float(np.sum((b_ > r_ + 25) & (b_ > g_ + 15)) / (W * H))

    score = int(round(min(100.0, max(0.0, norm_edge * 70 + contrast * 30))))
    types = [
        {'name': '局部边缘与纹理', 'strength': round(min(0.98, norm_edge), 3)},
        {'name': '边缘密度', 'strength': round(min(0.90, norm_edge), 3)},
        {'name': '灰度对比度', 'strength': round(min(0.85, contrast), 3)},
        {'name': '蓝绿色调像素', 'strength': round(min(0.80, blue_ratio), 3)},
    ]
    types = [t for t in types if t['strength'] > 0.05]
    hotspots = _hotspots(edge, W, H)
    return {
        'score': score,
        'types': types,
        'hotspots': hotspots,
        'contrast': round(contrast, 3),
        'edge_ratio': round(norm_edge, 3),
        'blue_ratio': round(blue_ratio, 3),
    }


def attention_heatmap(img: Image.Image):
    """注意力热区（Grad-CAM 替代可视化）：基于图像梯度峰值区域"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    W, H = 120, max(1, int(120 * img.height / img.width))
    small = img.resize((W, H))
    arr = np.asarray(small)
    gray, edge = _to_gray_edges(arr, W, H)
    return _hotspots(edge, W, H, k=4)
