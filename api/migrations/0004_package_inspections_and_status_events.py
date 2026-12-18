import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models


def create_initial_status_snapshots(apps, schema_editor):
    Package = apps.get_model('api', 'Package')
    PackageStatusEvent = apps.get_model('api', 'PackageStatusEvent')
    PackageStatusEvent.objects.bulk_create([
        PackageStatusEvent(
            package_id=package_id,
            from_status='',
            to_status=package_status,
            note='迁移前已有状态（初始快照）',
        )
        for package_id, package_status in Package.objects.values_list('id', 'status').iterator()
    ], batch_size=500)


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0003_imageinspection_status_imageinspection_updated_at'),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.AddField(
            model_name='imageinspection',
            name='package',
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name='inspections',
                to='api.package',
                verbose_name='关联包裹',
            ),
        ),
        migrations.CreateModel(
            name='PackageStatusEvent',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('from_status', models.CharField(blank=True, max_length=24, verbose_name='原状态')),
                ('to_status', models.CharField(max_length=24, verbose_name='新状态')),
                ('note', models.CharField(blank=True, max_length=240, verbose_name='备注')),
                ('created_at', models.DateTimeField(auto_now_add=True, verbose_name='变更时间')),
                ('changed_by', models.ForeignKey(
                    blank=True,
                    null=True,
                    on_delete=django.db.models.deletion.SET_NULL,
                    related_name='package_status_changes',
                    to=settings.AUTH_USER_MODEL,
                    verbose_name='操作人',
                )),
                ('package', models.ForeignKey(
                    on_delete=django.db.models.deletion.CASCADE,
                    related_name='status_history',
                    to='api.package',
                    verbose_name='包裹',
                )),
            ],
            options={
                'ordering': ['-created_at', '-id'],
            },
        ),
        migrations.RunPython(create_initial_status_snapshots, migrations.RunPython.noop),
    ]
