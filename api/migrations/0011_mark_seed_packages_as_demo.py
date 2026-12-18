from django.db import migrations


SEED_PACKAGE_NUMBERS = [
    'CB20260914001', 'CB20260913002', 'CB20260912003',
    'CB20260911004', 'CB20260910005',
]


def mark_seed_packages(apps, schema_editor):
    Package = apps.get_model('api', 'Package')
    Package.objects.filter(no__in=SEED_PACKAGE_NUMBERS).update(is_demo_extra=True)


class Migration(migrations.Migration):
    dependencies = [('api', '0010_trackingevent_transport')]

    operations = [migrations.RunPython(mark_seed_packages, migrations.RunPython.noop)]
