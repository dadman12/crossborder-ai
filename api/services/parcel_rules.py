"""Shared parcel sorting demo thresholds and carrier limit reference."""
import math


def classify_dimensions(length_cm, width_cm, height_cm, weight_kg=None):
    try:
        values = [float(length_cm), float(width_cm), float(height_cm)]
    except (TypeError, ValueError):
        raise ValueError('长、宽、高不能为空且必须是数字。')
    try:
        weight = float(weight_kg) if weight_kg not in (None, '') else None
    except (TypeError, ValueError):
        raise ValueError('重量必须是数字，或留空不填写。')
    if any(not math.isfinite(value) or value <= 0 or value > 1000 for value in values):
        raise ValueError('长宽高必须是大于 0 且不超过 1000 cm 的有效数字。')
    if weight is not None and (not math.isfinite(weight) or weight <= 0 or weight > 1000):
        raise ValueError('重量必须是大于 0 且不超过 1000 kg 的有效数字。')

    # Logistics convention: longest dimension is length for the carrier-limit check.
    length, width, height = sorted(values, reverse=True)
    total = length + width + height
    if length > 60 or total > 120 or (weight is not None and weight > 20):
        size = '大件'
    elif length > 40 or total > 60 or (weight is not None and weight > 10):
        size = '中件'
    else:
        size = '小件'

    basis = (
        f'实测最长边/次长边/最短边 {length:g}×{width:g}×{height:g} cm，'
        f'三边合计 {total:g} cm'
        + (f'，重量 {weight:g} kg' if weight is not None else '')
        + '；按系统演示分级阈值计算。'
    )

    # Illustrative FedEx Express international package reference. Carrier limits
    # vary by origin, destination, service, and current tariff; this is a warning,
    # not a guarantee of acceptance.
    length_girth = length + 2 * width + 2 * height
    limits = []
    if length > 274:
        limits.append(f'最长边 {length:g} cm 超过 274 cm')
    if length_girth > 330:
        limits.append(f'长围 {length_girth:g} cm 超过 330 cm')
    if weight is not None and weight > 68:
        limits.append(f'重量 {weight:g} kg 超过 68 kg')
    carrier_alert = '；'.join(limits) if limits else '未触发该参考上限；发货前仍需核对线路政策。'

    return {
        'size_estimate': size,
        'size_basis': basis,
        'length_cm': length,
        'width_cm': width,
        'height_cm': height,
        'weight_kg': weight,
        'sum_cm': total,
        'length_girth_cm': length_girth,
        'carrier_alert': carrier_alert,
    }
