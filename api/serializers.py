"""
CrossBorder AI - DRF 序列化器
"""
from rest_framework import serializers
from .models import Package, TrackingEvent, DetectionRecord


class TrackingEventSerializer(serializers.ModelSerializer):
    class Meta:
        model = TrackingEvent
        fields = ['seq', 'time', 'title', 'location', 'description', 'transport']


class PackageSerializer(serializers.ModelSerializer):
    events = TrackingEventSerializer(many=True, read_only=True)

    class Meta:
        model = Package
        fields = [
            'no', 'source_record_code', 'item', 'category', 'weight_kg',
            'length_cm', 'width_cm', 'height_cm', 'ai_size_estimate',
            'from_city', 'to_city', 'transport', 'status', 'eta_date', 'created_at', 'events',
        ]


class DetectionRecordSerializer(serializers.ModelSerializer):
    class Meta:
        model = DetectionRecord
        fields = ['id', 'class_name', 'category', 'confidence', 'model', 'created_at']
