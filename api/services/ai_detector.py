"""AI vision based parcel image understanding using the OpenAI Responses API."""
import base64
import json
import os
import re
import time
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class AIDetectorError(Exception):
    """A safe, user-facing AI detection error."""


def _extract_output_text(payload):
    pieces = []
    for item in payload.get('output', []):
        for content in item.get('content', []):
            if content.get('type') == 'output_text' and content.get('text'):
                pieces.append(content['text'])
    return '\n'.join(pieces).strip()


def _parse_json(text):
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find('{'), text.rfind('}')
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        raise AIDetectorError('AI 返回内容无法解析，请重试。')


def _normalise_objects(raw_objects):
    categories = {'包裹', '箱包', '电子产品', '服装', '食品', '易碎品', '其他'}
    confidence_values = {'高': 0.9, '中': 0.65, '低': 0.4}
    colors = {
        '包裹': '#c9a96e', '箱包': '#8e6bbf', '电子产品': '#4a7fb5',
        '服装': '#b84a6b', '食品': '#d98b3a', '易碎品': '#d9534f', '其他': '#6c757d',
    }
    objects = []
    if not isinstance(raw_objects, list):
        return objects
    for item in raw_objects[:20]:
        if not isinstance(item, dict):
            continue
        label = str(item.get('label') or '').strip()[:80]
        if not label:
            continue
        category = str(item.get('category') or '其他')
        if category not in categories:
            category = '其他'
        level = str(item.get('confidence') or '中')
        if level not in confidence_values:
            level = '中'
        bbox = item.get('bbox')
        has_box = isinstance(bbox, list) and len(bbox) == 4
        if has_box:
            try:
                x, y, w, h = [float(v) for v in bbox]
                has_box = all(0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0
            except (TypeError, ValueError):
                has_box = False
        if not has_box:
            x = y = w = h = 0.0
        else:
            x, y = min(x, 1.0), min(y, 1.0)
            w, h = min(w, 1.0 - x), min(h, 1.0 - y)
            has_box = w > 0 and h > 0
        objects.append({
            'cls': label,
            'rawClass': label,
            'category': category,
            'color': colors[category],
            'x': round(x, 4), 'y': round(y, 4),
            'w': round(w, 4), 'h': round(h, 4),
            # This number exists for the legacy canvas component; the UI shows the
            # model's qualitative confidence level instead of presenting it as calibrated.
            'conf': confidence_values[level],
            'confidence_level': level,
            'description': str(item.get('description') or '').strip()[:240],
            'size': '未判断',
            'area': 0,
            'has_box': has_box,
        })
    return objects


def _normalise_assessment(raw_assessment):
    """Keep the model's logistics verdict within a small, display-safe schema."""
    if not isinstance(raw_assessment, dict):
        raw_assessment = {}
    parcel_status = str(raw_assessment.get('is_parcel') or '无法确认')
    if parcel_status not in {'是', '否', '疑似', '无法确认'}:
        parcel_status = '无法确认'
    size = str(raw_assessment.get('size_estimate') or '无法判断')
    if size not in {'小件', '中件', '大件', '无法判断'}:
        size = '无法判断'
    condition = str(raw_assessment.get('condition') or '无法判断')
    if condition not in {'外观正常', '疑似异常', '发现破损', '无法判断'}:
        condition = '无法判断'
    issues = raw_assessment.get('issues')
    if not isinstance(issues, list):
        issues = []
    return {
        'is_parcel': parcel_status,
        'package_type': str(raw_assessment.get('package_type') or '未能确认').strip()[:80],
        'size_estimate': size,
        'size_source': '视觉估计',
        'size_basis': str(raw_assessment.get('size_basis') or '').strip()[:200],
        'condition': condition,
        'issues': [str(issue).strip()[:160] for issue in issues[:5] if str(issue).strip()],
        'handling_advice': str(raw_assessment.get('handling_advice') or '').strip()[:240],
    }


def analyze(img):
    """Send the uploaded image for parcel-centric visual inspection."""
    api_key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not api_key:
        raise AIDetectorError('尚未配置 OPENAI_API_KEY。请在运行 Django 的环境中设置 API 密钥后重启服务。')

    started = time.monotonic()
    model = os.environ.get('OPENAI_VISION_MODEL', '').strip()
    base_url = os.environ.get('OPENAI_BASE_URL', '').strip().rstrip('/')
    if not model or not base_url:
        raise AIDetectorError('请先配置 OPENAI_BASE_URL 和 OPENAI_VISION_MODEL。')

    image_buffer = BytesIO()
    img.convert('RGB').save(image_buffer, format='JPEG', quality=88, optimize=True)
    image_data = base64.b64encode(image_buffer.getvalue()).decode('ascii')
    prompt = (
        '你是跨境物流的包裹验视助手。任务重点是给出可用于收件、分拣和人工复核的物流判断，'
        '不能只罗列图片中的物品。先判断画面主体是否像待寄包裹/运输物（纸箱、快递袋、行李箱、'
        '捆包或裸露待运输物品）；若只是商品展示图且看不出待运输包装，应如实标“疑似”或“否”。'
        '判断包裹大小时输出“小件/中件/大件/无法判断”，依据可见物体常识、包装比例和画面里的参照物做视觉估计；'
        '没有可靠尺度参照时降低把握或标“无法判断”。严禁编造厘米尺寸、重量、体积或运费。'
        '检查可见外观是否有破损、凹陷、开口、潮湿、挤压或包装松散，只报告图像能支持的现象；'
        '不确定时用“疑似”或“无法判断”，不要把阴影/反光当成破损。给出简短分拣/包装建议，不能替代人工验货。'
        '再识别清晰可见的包裹和主要物品，并尽可能给每个目标提供归一化边界框 [x,y,width,height]，'
        '相对于原图左上角和宽高，每个值范围 0 到 1；无法可靠定位则 bbox 为 null。'
        'confidence 只能是“高”“中”“低”，代表定性信心，不是统计概率。只返回 JSON，不要 Markdown，格式：'
        '{"summary":"一句中文物流验视摘要",'
        '"assessment":{"is_parcel":"是/否/疑似/无法确认","package_type":"包装或主体类型",'
        '"size_estimate":"小件/中件/大件/无法判断","size_basis":"大小估计依据；明确是视觉估计",'
        '"condition":"外观正常/疑似异常/发现破损/无法判断","issues":["可见问题"],'
        '"handling_advice":"简短的分拣或包装建议"},'
        '"objects":[{"label":"目标名称","category":"包裹/箱包/电子产品/服装/食品/易碎品/其他",'
        '"confidence":"高/中/低","bbox":[0.1,0.2,0.3,0.4],"description":"可见特征"}]}。'
        '没有可识别目标时 objects 返回空数组。'
    )
    body = {
        'model': model,
        'input': [{
            'role': 'user',
            'content': [
                {'type': 'input_text', 'text': prompt},
                {'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{image_data}', 'detail': 'high'},
            ],
        }],
        'max_output_tokens': 1800,
    }
    request = Request(
        f'{base_url}/responses',
        data=json.dumps(body).encode('utf-8'),
        headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            # Some relay/CDN edges reject urllib's default Python-urllib User-Agent
            # with a plain-text 403 (Cloudflare error 1010).
            'User-Agent': 'CrossborderParcelAI/1.0',
        },
        method='POST',
    )
    try:
        with urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode('utf-8'))
    except HTTPError as exc:
        raw_body = ''
        try:
            raw_body = exc.read().decode('utf-8', errors='replace').strip()
        except Exception:
            pass
        detail = ''
        try:
            error_payload = json.loads(raw_body)
            error_value = error_payload.get('error')
            if isinstance(error_value, dict):
                detail = error_value.get('message') or error_value.get('detail') or error_value.get('code') or ''
            elif isinstance(error_value, str):
                detail = error_value
            if not detail:
                detail = error_payload.get('message') or error_payload.get('detail') or ''
        except (json.JSONDecodeError, AttributeError):
            detail = raw_body
        # Never reflect the bearer token, even if a gateway includes it in an error body.
        if detail:
            detail = str(detail).replace(api_key, '[已隐藏]').strip()[:400]
        if exc.code == 403:
            lead = '中转服务拒绝了本次调用（HTTP 403）'
        else:
            lead = f'视觉模型请求失败（HTTP {exc.code}）'
        raise AIDetectorError(lead + (f'：{detail}' if detail else '。'))
    except (URLError, TimeoutError) as exc:
        raise AIDetectorError(f'无法连接视觉模型服务：{getattr(exc, "reason", str(exc))}')
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise AIDetectorError('视觉模型服务返回了无效响应。')

    output_text = _extract_output_text(payload)
    if not output_text:
        raise AIDetectorError('视觉模型没有返回识别内容，请重试。')
    result = _parse_json(output_text)
    if not isinstance(result, dict):
        raise AIDetectorError('视觉模型返回格式不正确，请重试。')
    return {
        'boxes': _normalise_objects(result.get('objects')),
        'summary': str(result.get('summary') or '模型未提供图片说明。')[:1000],
        'assessment': _normalise_assessment(result.get('assessment')),
        'infer_ms': round((time.monotonic() - started) * 1000, 1),
        'model': model,
    }
