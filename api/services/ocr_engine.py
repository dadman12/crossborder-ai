"""
OCR 面单识别服务（真实模型：PaddleOCR）
- 懒加载 PaddleOCR（需安装 paddlepaddle + paddleocr）
- 识别并解析运单号 / 电话 / 地址等关键字段
"""
import re
import numpy as np

_OCR = None


def load_ocr():
    global _OCR
    if _OCR is not None:
        return _OCR
    try:
        from paddleocr import PaddleOCR
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f'PaddleOCR 未安装，无法进行真实 OCR: {e}')
    _OCR = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)
    return _OCR


def recognize(img):
    """识别图片中的文字，返回 (整段文本, 平均置信度)"""
    ocr = load_ocr()
    arr = np.asarray(img.convert('RGB'))
    result = ocr.ocr(arr, cls=True)
    lines = []
    confs = []
    for page in (result or []):
        for line in (page or []):
            if isinstance(line, (list, tuple)) and len(line) >= 2:
                text = line[1][0] if isinstance(line[1], (list, tuple)) else line[1]
                conf = line[1][1] if isinstance(line[1], (list, tuple)) and len(line[1]) >= 2 else None
                if text:
                    lines.append(str(text).strip())
                    if conf is not None:
                        confs.append(float(conf))
    avg = round(sum(confs) / len(confs), 3) if confs else None
    return '\n'.join(lines), avg


def parse_fields(text):
    """从识别文本中解析关键字段"""
    res = {'trackingNo': None, 'orderNo': None, 'phone': None, 'address': None, 'recipient': None}
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    # OCR frequently wraps long order numbers onto the next line. Preserve the
    # original recognized fragments while only joining continuation lines that
    # look like alphanumeric code text; stop at the next labeled field or phone.
    order_pattern = r'订\s*单\s*(?:编\s*号|号)\s*[:：]?\s*([^\r\n]*)'
    order_line_index = next((index for index, line in enumerate(lines) if re.search(order_pattern, line, re.I)), None)
    if order_line_index is not None:
        order_match = re.search(order_pattern, lines[order_line_index], re.I)
        order_parts = [order_match.group(1).strip()] if order_match and order_match.group(1).strip() else []
        for continuation in lines[order_line_index + 1:order_line_index + 3]:
            if re.match(r'^(?:运单|快递单|物流单|电话|手机|收件人|收货地址|地址|品名|内容|签收|时间)\s*[:：]?', continuation, re.I):
                break
            if re.search(r'1[3-9]\d{9}', continuation):
                break
            if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 -]{2,40}', continuation) and re.search(r'\d', continuation):
                order_parts.append(continuation)
            else:
                break
        if order_parts:
            res['orderNo'] = ' '.join(order_parts)[:80]

    m = re.search(r'CB\s?\d{8,14}', text, re.I)
    if not m:
        m = re.search(r'\b\d{12,14}\b', text)
        if m and res['orderNo'] and m.group(0) in re.sub(r'\s+', '', res['orderNo']):
            m = None
    if m:
        res['trackingNo'] = m.group(0).replace(' ', '').upper()

    p = re.search(r'1[3-9]\d{9}', text)
    if p:
        phone = p.group(0)
        res['phone'] = re.sub(r'^(\d{3})\d{4}(\d{4})$', r'\1****\2', phone)

    # Prefer the text explicitly following a recipient/sender address label.
    a = re.search(
        r'(?:(?:收\s*件(?:\s*人)?|收\s*货|寄\s*件|寄\s*货)\s*)?地\s*址\s*[:：]?\s*([^\r\n]+)',
        text,
    )
    if a and a.group(1).strip():
        candidate = a.group(1).strip()
        if not re.match(r'^(?:电话|手机|姓名|收件人|订单号|品名|内容)', candidate):
            res['address'] = candidate

    if not res['address']:
        a = re.search(r'.{0,6}?(省|自治区|市).{2,60}(区|县|路|街|道|号|栋|室)', text)
        if a:
            res['address'] = a.group(0).strip()

    if not res['address']:
        # OCR sometimes drops the word "地址" but still recognizes a city line
        # (often just after the phone). Surface only the visible text fragment.
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        city_names = (
            '北京', '上海', '天津', '重庆', '杭州', '深圳', '广州', '南京', '苏州', '宁波',
            '成都', '武汉', '西安', '郑州', '长沙', '青岛', '厦门', '福州', '合肥', '济南',
            '昆明', '南宁', '贵阳', '海口', '沈阳', '大连', '长春', '哈尔滨', '无锡', '东莞',
        )
        metadata = re.compile(r'订单|品名|内容|签收|时间|电话|手机|姓名|邮编')
        for index, line in enumerate(lines):
            if metadata.search(line) or not any(city in line for city in city_names):
                continue
            fragment = [line]
            for following in lines[index + 1:index + 3]:
                if metadata.search(following) or len(following) > 16:
                    break
                fragment.append(following)
            res['address'] = '\n'.join(fragment)
            break
    return res
