"""
物流轨迹服务：运单号 -> 确定性生成包裹 + 轨迹节点并落库
- 同一运单号永远生成相同结果（确定性，无随机数）
- 首次查询生成并落库，之后读库，满足"库存储 + 系统生成"
"""
import hashlib
import re
from datetime import datetime, timedelta

from api.models import Package, TrackingEvent

CN_HUBS = [
    ('深圳前海仓', '深圳'), ('广州白云仓', '广州'), ('上海青浦仓', '上海'),
    ('杭州萧山仓', '杭州'), ('北京大兴仓', '北京'),
]
CN_AIRPORTS = {'深圳': '宝安机场', '广州': '白云机场', '上海': '浦东机场', '杭州': '萧山机场', '北京': '大兴机场'}

WORLD_CITIES = [
    ('美国', '洛杉矶', '洛杉矶机场'), ('美国', '纽约', '肯尼迪机场'),
    ('德国', '柏林', '柏林机场'), ('法国', '巴黎', '戴高乐机场'),
    ('日本', '东京', '成田机场'), ('韩国', '首尔', '仁川机场'),
    ('新加坡', '新加坡', '樟宜机场'), ('澳大利亚', '悉尼', '金斯福德机场'),
    ('英国', '伦敦', '希思罗机场'),
]

TRACK_ITEMS = [
    '无线蓝牙耳机', '纯棉T恤', '冻干咖啡粉', '精华液护肤套装', '智能手表', '运动鞋',
    '零食大礼包', '口红礼盒', '保温杯', '数据线套装', '瑜伽垫', '坚果礼盒',
    '香水50ml', '男士衬衫', '婴儿奶粉', '机械键盘', '咖啡豆', '面膜套装',
]

FLIGHT_PREFIX = ['CA', 'MU', 'CZ', 'CX', 'KE', 'NH', 'SQ', 'LH', 'AF', 'BA']

# 节点模板：(相对下单小时偏移, 标题, 描述模板)
_NODE_TEMPLATES = [
    (9, '已下单', '订单创建，等待出库'),
    (13, '已揽收', '包裹已出库，交接承运商'),
    (21, '运输中', '干线运输中'),
    (28, '到达转运中心', '已卸货，等待装机'),
    (40, '国际航班起飞', '航班 {flight} 已起飞'),
    (55, '到达目的国', '到达目的国口岸'),
    (63, '清关中', '海关申报查验中'),
    (74, '清关完成', '清关放行，转交本地配送'),
    (80, '派送中', '快递员派送中'),
    (96, '已签收', '签收完成，交付成功'),
]

_STATUS_MAP = ['待揽收', '已揽收', '运输中', '运输中', '国际运输', '国际运输', '清关中', '清关完成', '派送中', '已签收']


def _rand(no):
    """基于运单号的确定性伪随机（同号永远同结果）"""
    seed = int(hashlib.md5(no.encode('utf-8')).hexdigest(), 16) & 0x7fffffff

    def r(n):
        nonlocal seed
        seed = (seed * 1103515245 + 12345) & 0x7fffffff
        return seed % n
    return r


def parse_waybill(no):
    """解析运单号，返回下单日期 datetime，失败返回 None"""
    m = re.search(r'(20\d{2})(\d{2})(\d{2})\d*', no)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return datetime(y, mo, d, 9, 0, 0)
    except ValueError:
        return None


def build_track(no):
    """为运单号确定性生成包裹 + 轨迹并落库，返回 Package 实例。已存在则直接返回。"""
    existing = Package.objects.filter(no=no).first()
    if existing:
        return existing

    d0 = parse_waybill(no) or datetime.now().replace(hour=9, minute=0, second=0, microsecond=0)
    r = _rand(no)

    hub, from_city = CN_HUBS[r(len(CN_HUBS))]
    country, city, airport = WORLD_CITIES[r(len(WORLD_CITIES))]
    item = TRACK_ITEMS[r(len(TRACK_ITEMS))]
    flight = FLIGHT_PREFIX[r(len(FLIGHT_PREFIX))] + str(100 + r(900))

    # 生成节点时间
    nodes = []
    for offset_h, title, desc_tpl in _NODE_TEMPLATES:
        desc = desc_tpl.format(flight=flight)
        if title == '运输中':
            loc = f'{from_city} → {CN_AIRPORTS[from_city]}'
        elif title == '到达转运中心':
            loc = f'{CN_AIRPORTS[from_city]}转运中心'
        elif title == '国际航班起飞':
            loc = f'{CN_AIRPORTS[from_city]} → {airport}'
        elif title == '到达目的国':
            loc = f'{country} · {city}{airport}'
        elif title in ('清关中', '清关完成'):
            loc = f'{city}海关'
        elif title == '派送中':
            loc = f'{city}本地配送'
        elif title == '已签收':
            loc = f'{city} · 收件地址'
        elif title == '已揽收':
            loc = hub
        else:  # 已下单
            loc = hub
        nodes.append((offset_h + r(2), title, loc, desc))

    # 根据当前时间确定进度
    now = datetime.now()
    cur_idx = -1
    for i, (off, *_rest) in enumerate(nodes):
        if d0 + timedelta(hours=off) <= now:
            cur_idx = i
        else:
            break
    status = _STATUS_MAP[cur_idx] if cur_idx >= 0 else '待揽收'
    eta = (d0 + timedelta(hours=100 + r(12))).date()

    pkg = Package.objects.create(
        no=no, item=item, category='其他', weight_kg=round(0.3 + r(1500) / 100.0, 1),
        from_city=f'中国 · {from_city}', to_city=f'{country} · {city}',
        transport='航空', status=status, eta_date=eta,
    )
    for seq, (off, title, loc, desc) in enumerate(nodes, start=1):
        TrackingEvent.objects.create(
            package=pkg, seq=seq, time=d0 + timedelta(hours=off),
            title=title, location=loc, description=desc,
        )
    return pkg


def serialize_track(pkg, now=None):
    """把 Package + events 组装为前端需要的轨迹结构"""
    now = now or datetime.now()
    events = list(pkg.events.all())
    timeline = []
    cur_idx = -1
    for i, e in enumerate(events):
        if e.time <= now:
            cur_idx = i
    for i, e in enumerate(events):
        timeline.append({
            't': e.time.strftime('%m-%d %H:%M'),
            'title': e.title,
            'loc': e.location,
            'desc': e.description,
            'isDone': i < cur_idx or e.title == '已签收',
            'isCurrent': i == cur_idx,
        })
    status = pkg.status
    # 若全部节点已过且存在"已签收"节点，状态置为已签收
    if cur_idx == len(events) - 1 and any(e.title == '已签收' for e in events):
        status = '已签收'
    return {
        'no': pkg.no,
        'item': pkg.item,
        'from': pkg.from_city,
        'to': pkg.to_city,
        'status': status,
        'eta': pkg.eta_date.strftime('%Y-%m-%d') if pkg.eta_date else '',
        'timeline': timeline,
    }
