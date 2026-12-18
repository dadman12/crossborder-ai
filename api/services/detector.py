"""
YOLO 目标检测服务（真实模型：ultralytics YOLOv8）
- 懒加载模型，N/S/M 三档对应不同 backbone
- ultralytics 未安装时自动降级为 OpenCV 图像内容分析（保证接口可用）
"""
import time
import numpy as np
from PIL import Image

# COCO 80 类 → 中文（与前端一致）
COCO_LABELS = {
    'person': '人', 'bicycle': '自行车', 'car': '汽车', 'motorcycle': '摩托车',
    'airplane': '飞机', 'bus': '公交车', 'train': '火车', 'truck': '卡车', 'boat': '船',
    'traffic light': '红绿灯', 'fire hydrant': '消防栓', 'stop sign': '停车标志',
    'parking meter': '停车计时器', 'bench': '长椅', 'bird': '鸟', 'cat': '猫', 'dog': '狗',
    'horse': '马', 'sheep': '羊', 'cow': '牛', 'elephant': '大象', 'bear': '熊', 'zebra': '斑马',
    'giraffe': '长颈鹿', 'backpack': '背包', 'umbrella': '雨伞', 'handbag': '手提包',
    'tie': '领带', 'suitcase': '行李箱', 'frisbee': '飞盘', 'skis': '滑雪板',
    'snowboard': '单板滑雪', 'sports ball': '球', 'kite': '风筝', 'baseball bat': '棒球棒',
    'baseball glove': '棒球手套', 'skateboard': '滑板', 'surfboard': '冲浪板',
    'tennis racket': '网球拍', 'bottle': '瓶子', 'wine glass': '酒杯', 'cup': '杯子',
    'fork': '叉子', 'knife': '刀', 'spoon': '勺子', 'bowl': '碗', 'banana': '香蕉',
    'apple': '苹果', 'sandwich': '三明治', 'orange': '橙子', 'broccoli': '西兰花',
    'carrot': '胡萝卜', 'hot dog': '热狗', 'pizza': '披萨', 'donut': '甜甜圈', 'cake': '蛋糕',
    'chair': '椅子', 'couch': '沙发', 'potted plant': '盆栽', 'bed': '床',
    'dining table': '餐桌', 'toilet': '马桶', 'tv': '电视', 'laptop': '笔记本电脑',
    'mouse': '鼠标', 'remote': '遥控器', 'keyboard': '键盘', 'cell phone': '手机',
    'microwave': '微波炉', 'oven': '烤箱', 'toaster': '烤面包机', 'sink': '水槽',
    'refrigerator': '冰箱', 'book': '书籍', 'clock': '时钟', 'vase': '花瓶',
    'scissors': '剪刀', 'teddy bear': '玩具熊', 'hair drier': '吹风机', 'toothbrush': '牙刷'
}

CATEGORY_COLORS = {
    '箱包': '#c9a96e', '电子': '#4a7fb5', '家具': '#8e6bbf', '餐具': '#3fa46a',
    '食物': '#d98b3a', '衣物': '#b84a6b', '其他': '#6c757d'
}


def get_category(label):
    if label in ('backpack', 'handbag', 'suitcase', 'umbrella'):
        return '箱包'
    if label in ('laptop', 'cell phone', 'mouse', 'keyboard', 'remote', 'tv'):
        return '电子'
    if label in ('chair', 'couch', 'bed', 'dining table', 'toilet'):
        return '家具'
    if label in ('bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl'):
        return '餐具'
    if label in ('banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
                 'hot dog', 'pizza', 'donut', 'cake'):
        return '食物'
    if label == 'tie':
        return '衣物'
    return '其他'


_MODEL = None
_MODEL_NAME = None


def load_model(model_key='n'):
    """按档位加载 YOLO 模型：n->yolov8n.pt, s->yolov8s.pt, m->yolov8m.pt"""
    global _MODEL, _MODEL_NAME
    mapping = {'n': 'yolov8n.pt', 's': 'yolov8s.pt', 'm': 'yolov8m.pt'}
    name = mapping.get(model_key, 'yolov8n.pt')
    if _MODEL is not None and _MODEL_NAME == name:
        return _MODEL
    try:
        from ultralytics import YOLO
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f'ultralytics 未安装，无法加载真实检测模型: {e}')
    _MODEL = YOLO(name)
    _MODEL_NAME = name
    return _MODEL


# 物体类别 -> 包裹大小（按物体本身的物理尺寸判断，而非画面占比）
_SIZE_SMALL = {
    'cell phone', 'mouse', 'remote', 'bottle', 'wine glass', 'cup', 'fork', 'knife',
    'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'book', 'clock', 'vase', 'scissors',
    'toothbrush', 'tie', 'teddy bear', 'hair drier',
    '信封文件', '易碎品',
}
_SIZE_LARGE = {
    'suitcase', 'truck', 'bus', 'train', 'airplane', 'boat', 'car', 'bed', 'couch',
    'dining table', 'refrigerator',
    '纸箱包裹', '冷链包裹', '木质包装',
}


def _size_of(name):
    """按识别出的物体类别判断包裹大小（小/中/大），未命中默认中。"""
    if name in _SIZE_SMALL:
        return '小'
    if name in _SIZE_LARGE:
        return '大'
    return '中'


def _normalize(img):
    """PIL 图像 -> RGB numpy 数组"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return np.asarray(img)


def detect_pillow(img: Image.Image, conf=0.25, iou=0.45, imgsz=640, model_key='n'):
    """真实 YOLO 推理。返回与前端一致的检测结构。"""
    t0 = time.time()
    model = load_model(model_key)
    # 按 imgsz 缩放输入，保持宽高比
    scale = min(imgsz / img.width, imgsz / img.height, 1)
    w = max(1, int(img.width * scale))
    h = max(1, int(img.height * scale))
    arr = _normalize(img.resize((w, h)))
    results = model.predict(arr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    boxes = getattr(results[0], 'boxes', None)
    scale_x = img.width / w
    scale_y = img.height / h
    dets = []
    if boxes is not None and len(boxes):
        names = results[0].names
        for box in boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            raw = names.get(cls_id, str(cls_id))
            if raw == 'person' or score < conf:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            dx, dy = x1 * scale_x, y1 * scale_y
            dw, dh = (x2 - x1) * scale_x, (y2 - y1) * scale_y
            cat = get_category(raw)
            area = dw * dh
            # 返回归一化坐标 (0-1)，前端按显示尺寸回乘，避免缩略图缩放错位
            dets.append({
                'cls': COCO_LABELS.get(raw, raw),
                'rawClass': raw,
                'category': cat,
                'color': CATEGORY_COLORS.get(cat, '#6c757d'),
                'x': round(dx / img.width, 4), 'y': round(dy / img.height, 4),
                'w': round(dw / img.width, 4), 'h': round(dh / img.height, 4),
                'conf': round(score, 3),
                'size': _size_of(raw),
                'area': int(area),
                'cx': round((dx + dw / 2) / img.width, 4),
                'cy': round((dy + dh / 2) / img.height, 4),
            })
    dets.sort(key=lambda d: -d['conf'])
    return {
        'boxes': dets,
        'infer_ms': round((time.time() - t0) * 1000, 1),
        'model': f'yolo:{model_key}'
    }


# ---------------- 降级方案：OpenCV 图像内容分析（模型不可用时的兜底） ----------------

def _infer_class(r, g, b):
    if r > 100 and r > g and g > b and (r - b) > 30:
        return {'name': '纸箱包裹', 'color': '#c9a96e'}
    if b > r and b > g and b > 100:
        return {'name': '冷链包裹', 'color': '#3fa46a'}
    if abs(r - g) < 25 and abs(g - b) < 25 and r < 130:
        return {'name': '快递袋', 'color': '#4a7fb5'}
    if r > 180 and g > 180 and b > 180:
        return {'name': '信封文件', 'color': '#d98b3a'}
    if g > r and g > b and g > 80:
        return {'name': '木质包装', 'color': '#8e6bbf'}
    return {'name': '易碎品', 'color': '#d9534f'}


def detect_fallback(img: Image.Image, conf=0.25):
    """基于颜色/边缘统计的区域分割降级检测。"""
    t0 = time.time()
    try:
        import cv2
        arr = _normalize(img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total = img.width * img.height
        dets = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            x, y, w, h = cv2.boundingRect(c)
            if w < 20 or h < 20:
                continue
            area = w * h
            # 区域平均色
            crop = arr[y:y + h, x:x + w]
            if crop.size:
                mr, mg, mb = int(crop[..., 0].mean()), int(crop[..., 1].mean()), int(crop[..., 2].mean())
            else:
                mr, mg, mb = 128, 128, 128
            cls = _infer_class(mr, mg, mb)
            dets.append({
                'cls': cls['name'], 'rawClass': 'opencv', 'category': '其他',
                'color': cls['color'],
                'x': round(x / img.width, 4), 'y': round(y / img.height, 4),
                'w': round(w / img.width, 4), 'h': round(h / img.height, 4),
                'conf': round(max(conf, 0.55), 3),
                'size': _classify_size(area, total),
                'area': int(area),
                'cx': round((x + w / 2) / img.width, 4),
                'cy': round((y + h / 2) / img.height, 4),
            })
        dets.sort(key=lambda d: -d['conf'])
        return {'boxes': dets, 'infer_ms': round((time.time() - t0) * 1000, 1),
                'model': 'opencv-fallback'}
    except Exception:
        return {'boxes': [], 'infer_ms': 0, 'model': 'opencv-fallback'}


# ---------------- 真 Grad-CAM：YOLO 梯度回传可视化 ----------------

def _letterbox_rgb(arr, new_shape=640):
    """等比缩放 + 灰边填充到 new_shape，返回 (canvas, ratio, pad_x, pad_y)"""
    import cv2
    h, w = arr.shape[:2]
    r = min(new_shape / w, new_shape / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = new_shape - nw
    dh = new_shape - nh
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def gradcam(img: Image.Image, model_key='n', target_layer='layer4'):
    """对选定 YOLO 特征层做梯度回传，返回热力图、热点和实际层路径。

    返回 {'image': dataURL, 'hotspots': [{x,y,r,intensity}], 'model': 'gradcam'}
    失败时抛出异常，由调用方降级到 image_analysis.attention_heatmap。
    """
    import cv2
    import base64
    import io
    import torch
    from ultralytics import YOLO
    from . import image_analysis

    model = load_model(model_key)
    inner = model.model
    inner.eval()
    # ultralytics 加载后参数 requires_grad=False，需显式开启以支持梯度回传
    for p in inner.parameters():
        p.requires_grad = True

    # 从 YOLO 特征层中选择目标层；不同模型规模采用相同的语义映射。
    named_modules = dict(inner.named_modules())
    c2f_layers = [(name, module) for name, module in named_modules.items() if module.__class__.__name__ == 'C2f']
    sppf_layers = [(name, module) for name, module in named_modules.items() if module.__class__.__name__ == 'SPPF']
    selected_layer = target_layer if target_layer in {'layer3', 'layer4', 'sppf', 'c2f'} else 'layer4'
    if selected_layer == 'sppf' and sppf_layers:
        target_name, target = sppf_layers[-1]
    elif selected_layer == 'layer3' and len(c2f_layers) > 1:
        target_name, target = c2f_layers[-2]
    elif c2f_layers:
        target_name, target = c2f_layers[-1]
    else:
        convs = [(name, module) for name, module in named_modules.items() if isinstance(module, torch.nn.Conv2d)]
        if not convs:
            raise RuntimeError('未找到可用于 Grad-CAM 的卷积特征层')
        target_name, target = convs[-1]

    arr = np.asarray(img.convert('RGB'))
    canvas, r, pad_x, pad_y = _letterbox_rgb(arr, 640)
    x = torch.from_numpy(canvas).float().div_(255.0).permute(2, 0, 1).unsqueeze(0)

    acts = {}
    grads = {}

    def _fwd(module, inp, out):
        acts['v'] = out

    def _bwd(module, gin, gout):
        grads['v'] = gout[0]

    h1 = target.register_forward_hook(_fwd)
    h2 = target.register_full_backward_hook(_bwd)
    try:
        out = inner(x)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        # pred: [1, 4+nc, N] -> 前 4 维为 box，之后为类别分数
        scores = pred[0, 4:, :]
        score = scores.max()
        inner.zero_grad()
        score.backward()
    finally:
        h1.remove()
        h2.remove()

    f = acts['v']
    g = grads['v']
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * f).sum(dim=1, keepdim=True))
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # 去掉填充并上采样回原图
    cam_crop = cv2.resize(cam, (canvas.shape[1], canvas.shape[0]))
    hh = int(round(arr.shape[0] * r))
    ww = int(round(arr.shape[1] * r))
    cam_crop = cam_crop[pad_y:pad_y + hh, pad_x:pad_x + ww]
    cam_full = cv2.resize(cam_crop, (arr.shape[1], arr.shape[0]))

    # 热力图叠加（供前端可选展示）
    heat = cv2.applyColorMap(np.uint8(255 * cam_full), cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.55, heat, 0.45, 0)
    ok, overlay_buf = cv2.imencode('.png', overlay)
    heat_ok, heat_buf = cv2.imencode('.png', heat)
    if not ok or not heat_ok:
        raise RuntimeError('热力图编码失败')

    # 热点：从真实 Grad-CAM 激活图提取峰值区域（复用 image_analysis 峰值增长）
    hotspots = image_analysis._hotspots(cam_full * 255.0, arr.shape[1], arr.shape[0], k=4)
    return {
        'image': f'data:image/png;base64,{base64.b64encode(overlay_buf.tobytes()).decode("ascii")}',
        'heatmap': f'data:image/png;base64,{base64.b64encode(heat_buf.tobytes()).decode("ascii")}',
        'hotspots': hotspots, 'model': 'gradcam', 'target_layer': target_name,
    }
