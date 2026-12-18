"""
CrossBorder AI - 数据模型
真实持久化的包裹 / 轨迹事件 / 检测流水（取代前端随机假数据）
"""
from django.db import models
from django.conf import settings


class Package(models.Model):
    """跨境包裹（真实存储，可后台增删改查）"""
    no = models.CharField('运单号', max_length=32, unique=True)
    source_record_code = models.CharField('包裹检测编号', max_length=80, unique=True, null=True, blank=True)
    item = models.CharField('物品名称', max_length=64)
    category = models.CharField('类别', max_length=16, default='其他')
    weight_kg = models.FloatField('重量(kg)', default=1.0, null=True, blank=True)
    from_city = models.CharField('始发地', max_length=64, default='中国 · 深圳')
    to_city = models.CharField('目的地', max_length=64, default='美国 · 洛杉矶')
    transport = models.CharField('运输方式', max_length=16, default='航空')
    status = models.CharField('状态', max_length=16, default='待入库')
    length_cm = models.FloatField('实测长(cm)', null=True, blank=True)
    width_cm = models.FloatField('实测宽(cm)', null=True, blank=True)
    height_cm = models.FloatField('实测高(cm)', null=True, blank=True)
    ai_size_estimate = models.CharField('AI视觉尺寸估计', max_length=16, blank=True)
    is_demo_extra = models.BooleanField('隐藏演示样例', default=False, db_index=True)
    eta_date = models.DateField('预计到达', null=True, blank=True)
    created_at = models.DateTimeField('创建时间', auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return self.no


class PackageDetectionLink(models.Model):
    """A conveyor detection code attached to the operational package it belongs to."""
    package = models.ForeignKey(Package, on_delete=models.CASCADE, related_name='detection_links')
    source_package = models.ForeignKey(
        Package, on_delete=models.PROTECT, related_name='source_detection_links',
    )
    record_code = models.CharField('包裹检测编号', max_length=80, unique=True)
    created_at = models.DateTimeField('关联时间', auto_now_add=True)

    class Meta:
        ordering = ['-created_at', '-id']

    def __str__(self):
        return f'{self.record_code} → {self.package.no}'


class PackageStatusEvent(models.Model):
    """Audit trail for operational package status transitions."""
    package = models.ForeignKey(Package, on_delete=models.CASCADE, related_name='status_history')
    from_status = models.CharField('原状态', max_length=24, blank=True)
    to_status = models.CharField('新状态', max_length=24)
    location = models.CharField('流转地点', max_length=128, blank=True)
    note = models.CharField('备注', max_length=240, blank=True)
    changed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL,
        related_name='package_status_changes', null=True, blank=True,
    )
    created_at = models.DateTimeField('变更时间', auto_now_add=True)

    class Meta:
        ordering = ['-created_at', '-id']

    def __str__(self):
        return f'{self.package.no}: {self.from_status or "新建"} → {self.to_status}'


class TrackingEvent(models.Model):
    """包裹轨迹节点"""
    package = models.ForeignKey(Package, on_delete=models.CASCADE, related_name='events')
    seq = models.PositiveIntegerField('序号')
    time = models.DateTimeField('节点时间')
    title = models.CharField('节点标题', max_length=32)
    location = models.CharField('地点', max_length=128)
    description = models.CharField('描述', max_length=256, blank=True)
    # The transport mode describes the leg arriving at this checkpoint.
    transport = models.CharField('到达该节点的运输方式', max_length=16, blank=True, default='')
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL,
        related_name='tracking_events_created', null=True, blank=True,
    )

    class Meta:
        ordering = ['seq']
        unique_together = [('package', 'seq')]

    def __str__(self):
        return f'{self.package.no} #{self.seq} {self.title}'


class DetectionRecord(models.Model):
    """检测流水（真实检测落库，统计由此聚合）"""
    class_name = models.CharField('检测类别', max_length=64)
    category = models.CharField('大类', max_length=16, default='其他')
    confidence = models.FloatField('置信度')
    model = models.CharField('模型档位', max_length=16, default='n')
    created_at = models.DateTimeField('检测时间', auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [models.Index(fields=['-created_at'])]

    def __str__(self):
        return f'{self.class_name} {self.confidence:.3f}'


class ImageInspection(models.Model):
    """Persist image-based parcel inspections so another signed-in device can receive them."""
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
        related_name='image_inspections', null=True, blank=True,
    )
    package = models.ForeignKey(
        Package, on_delete=models.SET_NULL,
        related_name='inspections', null=True, blank=True,
    )
    record_code = models.CharField('检测编号', max_length=40)
    image = models.ImageField('检测图片', upload_to='inspections/%Y/%m/%d/')
    result = models.JSONField('AI 识别结果', default=dict)
    status = models.CharField('识别状态', max_length=16, default='pending')
    length_cm = models.FloatField('长(cm)', null=True, blank=True)
    width_cm = models.FloatField('宽(cm)', null=True, blank=True)
    height_cm = models.FloatField('高(cm)', null=True, blank=True)
    weight_kg = models.FloatField('重量(kg)', null=True, blank=True)
    source = models.CharField('来源设备', max_length=16, default='web')
    created_at = models.DateTimeField('创建时间', auto_now_add=True)
    updated_at = models.DateTimeField('更新时间', auto_now=True)

    class Meta:
        ordering = ['-created_at', '-id']
        indexes = [models.Index(fields=['owner', 'id'])]

    def __str__(self):
        return f'{self.record_code} · {self.created_at:%Y-%m-%d %H:%M:%S}'
