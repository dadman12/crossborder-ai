"""
物流到达时间预测服务（确定性估算，无随机数）
基于：城市大圆距离 × 运输方式 + 清关/港口 + 包裹类型/重量修正
"""
import math
from datetime import datetime, timedelta

# 城市坐标（经度, 纬度）
CITIES = {
    '中国 · 深圳': (114.06, 22.55),
    '中国 · 上海': (121.47, 31.23),
    '中国 · 广州': (113.26, 23.13),
    '中国 · 北京': (116.40, 39.90),
    '美国 · 洛杉矶': (-118.24, 34.05),
    '美国 · 纽约': (-74.00, 40.71),
    '德国 · 柏林': (13.40, 52.52),
    '日本 · 东京': (139.69, 35.69),
    '韩国 · 首尔': (126.98, 37.57),
    '澳大利亚 · 悉尼': (151.21, -33.87),
}


def haversine(a, b):
    R = 6371.0

    def _rad(x):
        return x * math.pi / 180.0

    dlat = _rad(b[1] - a[1])
    dlon = _rad(b[0] - a[0])
    s = math.sin(dlat / 2) ** 2 + math.cos(_rad(a[1])) * math.cos(_rad(b[1])) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(s))


def calc_days(dist_km, transport, pkg_type, weight_kg):
    """确定性时效估算（天），供兼容调用。"""
    return calc_breakdown(dist_km, transport, pkg_type, weight_kg)['days']


def calc_breakdown(dist_km, transport, pkg_type, weight_kg):
    """返回可解释的规则估算构成；不是从历史运单训练的模型。"""
    if transport == '海运':
        speed, base_days = 550, 1.0
    elif transport == '陆运':
        speed, base_days = 1200, 0.5
    else:  # 航空
        speed, base_days = 900, 2.5
    route_days = dist_km / speed
    type_adjustment = 0.0
    if pkg_type == 'express':
        type_adjustment = -1.0
    elif pkg_type == 'cold':
        type_adjustment = 1.0
    elif pkg_type == 'bulk':
        type_adjustment = 1.0
    weight_adjustment = min(2.0, max(0.0, (weight_kg - 10) / 15))
    raw_days = route_days + base_days + type_adjustment + weight_adjustment
    floor_adjustment = max(0.0, 1.0 - raw_days)
    return {
        'days': max(1.0, raw_days),
        'components': [
            {'name': '路线距离折算', 'days': round(route_days, 2)},
            {'name': '运输基础时长', 'days': round(base_days, 2)},
            {'name': '包裹类型修正', 'days': round(type_adjustment, 2)},
            {'name': '重量修正', 'days': round(weight_adjustment, 2)},
            *([{'name': '最低时效修正', 'days': round(floor_adjustment, 2)}] if floor_adjustment else []),
        ],
    }


def predict(from_city, to_city, transport='航空', pkg_type='std', weight_kg=1.0, ship_date=None):
    """返回预测结果 dict（确定性）。ship_date: 'YYYY-MM-DD'"""
    c1 = CITIES.get(from_city)
    c2 = CITIES.get(to_city)
    dist = haversine(c1, c2) if c1 and c2 else 0.0
    breakdown = calc_breakdown(dist, transport, pkg_type, float(weight_kg))
    days = breakdown['days']
    margin = (4.0 if transport == '海运' else 1.5 if transport == '陆运' else 2.5) + (1.0 if pkg_type == 'bulk' else 0.0)

    base = datetime.strptime(ship_date, '%Y-%m-%d') if ship_date else datetime.now()
    eta = base + timedelta(days=int(math.ceil(days)))
    lo = eta - timedelta(days=int(math.ceil(margin)))
    hi = eta + timedelta(days=int(math.ceil(margin)))

    total = int(math.ceil(days)) + 2 * int(math.ceil(margin))
    return {
        'from': from_city,
        'to': to_city,
        'transport': transport,
        'pkg_type': pkg_type,
        'weight_kg': float(weight_kg),
        'distance_km': round(dist, 0),
        'eta_days': round(days, 1),
        'breakdown': breakdown['components'],
        'margin_days': margin,
        'eta_date': eta.strftime('%Y-%m-%d'),
        'range_start': lo.strftime('%Y-%m-%d'),
        'range_end': hi.strftime('%Y-%m-%d'),
        'range_positions': {
            'left_pct': round(max(0.0, (math.ceil(days) - math.ceil(margin)) / total * 100), 2),
            'width_pct': round((2 * math.ceil(margin)) / total * 100, 2),
            'marker_pct': round(math.ceil(days) / total * 100, 2),
        },
    }
