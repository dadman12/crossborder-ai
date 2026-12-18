from django.db import migrations, models


_SEEDED_EXTRA_ITEMS = {
    '无线蓝牙耳机', '纯棉T恤', '冻干咖啡粉', '精华液护肤套装', '智能手表', '运动鞋',
    '零食大礼包', '口红礼盒', '保温杯', '数据线套装', '瑜伽垫', '坚果礼盒',
    '香水50ml', '男士衬衫', '婴儿奶粉', '机械键盘', '咖啡豆', '面膜套装',
    '手机壳', '茶叶礼盒', '充电宝', '羽绒马甲', '巧克力', '墨镜',
    '智能音箱', '笔记本', '运动水壶', '护肤精油', '羽绒服', '平板电脑',
}


def mark_generated_demo_rows(apps, schema_editor):
    Package = apps.get_model('api', 'Package')
    for package in Package.objects.only('id', 'no', 'item').iterator():
        suffix = package.no[-3:]
        if suffix.isdigit() and 200 <= int(suffix) <= 239 and package.item in _SEEDED_EXTRA_ITEMS:
            Package.objects.filter(pk=package.pk).update(is_demo_extra=True)


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0004_package_inspections_and_status_events'),
    ]

    operations = [
        migrations.AddField(
            model_name='package',
            name='length_cm',
            field=models.FloatField(blank=True, null=True, verbose_name='实测长(cm)'),
        ),
        migrations.AddField(
            model_name='package',
            name='width_cm',
            field=models.FloatField(blank=True, null=True, verbose_name='实测宽(cm)'),
        ),
        migrations.AddField(
            model_name='package',
            name='height_cm',
            field=models.FloatField(blank=True, null=True, verbose_name='实测高(cm)'),
        ),
        migrations.AddField(
            model_name='package',
            name='ai_size_estimate',
            field=models.CharField(blank=True, max_length=16, verbose_name='AI视觉尺寸估计'),
        ),
        migrations.AddField(
            model_name='package',
            name='is_demo_extra',
            field=models.BooleanField(db_index=True, default=False, verbose_name='隐藏演示样例'),
        ),
        migrations.RunPython(mark_generated_demo_rows, migrations.RunPython.noop),
    ]
