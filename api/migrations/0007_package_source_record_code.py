from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0006_backfill_linked_inspection_sizes'),
    ]

    operations = [
        migrations.AddField(
            model_name='package',
            name='source_record_code',
            field=models.CharField(blank=True, max_length=80, null=True, unique=True, verbose_name='来源记录编号'),
        ),
        migrations.AlterField(
            model_name='package',
            name='weight_kg',
            field=models.FloatField(blank=True, default=1.0, null=True, verbose_name='重量(kg)'),
        ),
    ]
