"""CrossBorder AI - 根路由"""
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.views.generic import TemplateView
urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('api.urls')),
    path('phone-camera/', TemplateView.as_view(template_name='frontend/phone_camera.html'), name='phone-camera'),
    # 前端页面（对接后端，由 Django 托管）
    path('', TemplateView.as_view(template_name='frontend/index.html'), name='home'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
