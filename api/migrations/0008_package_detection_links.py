import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0007_package_source_record_code'),
    ]

    operations = [
        migrations.CreateModel(
            name='PackageDetectionLink',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('record_code', models.CharField(max_length=80, unique=True, verbose_name='包裹检测编号')),
                ('created_at', models.DateTimeField(auto_now_add=True, verbose_name='关联时间')),
                ('package', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='detection_links', to='api.package')),
                ('source_package', models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, related_name='source_detection_links', to='api.package')),
            ],
            options={
                'ordering': ['-created_at', '-id'],
            },
        ),
        migrations.AlterField(
            model_name='package',
            name='source_record_code',
            field=models.CharField(blank=True, max_length=80, null=True, unique=True, verbose_name='包裹检测编号'),
        ),
    ]
