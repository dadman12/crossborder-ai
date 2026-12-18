from django.conf import settings


def map_provider(request):
    """Expose only the browser settings needed to initialize the optional map SDK."""
    return {
        'mapbox_public_token': getattr(settings, 'MAPBOX_PUBLIC_TOKEN', ''),
    }
