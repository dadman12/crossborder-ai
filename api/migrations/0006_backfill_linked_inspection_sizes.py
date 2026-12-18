from django.db import migrations


def backfill_linked_inspection_sizes(apps, schema_editor):
    Package = apps.get_model('api', 'Package')
    ImageInspection = apps.get_model('api', 'ImageInspection')
    package_ids = ImageInspection.objects.filter(package__isnull=False).values_list('package_id', flat=True).distinct()
    valid_estimates = {'小件', '中件', '大件'}
    for package_id in package_ids.iterator():
        package = Package.objects.get(pk=package_id)
        latest = ImageInspection.objects.filter(package_id=package_id).order_by('-created_at', '-id').first()
        if not latest:
            continue
        assessment = (latest.result or {}).get('assessment', {})
        estimate = str(assessment.get('size_estimate') or '').strip()
        update_fields = []
        if estimate in valid_estimates:
            package.ai_size_estimate = estimate
            update_fields.append('ai_size_estimate')
        measured = ImageInspection.objects.filter(
            package_id=package_id,
            length_cm__isnull=False,
            width_cm__isnull=False,
            height_cm__isnull=False,
        ).order_by('-created_at', '-id').first()
        if measured:
            package.length_cm = measured.length_cm
            package.width_cm = measured.width_cm
            package.height_cm = measured.height_cm
            update_fields.extend(['length_cm', 'width_cm', 'height_cm'])
            if measured.weight_kg is not None:
                package.weight_kg = measured.weight_kg
                update_fields.append('weight_kg')
        if update_fields:
            package.save(update_fields=update_fields)


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0005_package_dimensions_and_trim_demo_rows'),
    ]

    operations = [
        migrations.RunPython(backfill_linked_inspection_sizes, migrations.RunPython.noop),
    ]
