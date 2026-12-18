"""
CrossBorder AI - API 视图
提供真实模型接口 + 真实持久化数据接口
"""
import os
import re
import math
import secrets
import threading
from io import BytesIO
from datetime import datetime, timedelta

from django.http import HttpResponse
from django.core.cache import cache
from django.core.files.base import ContentFile
from PIL import Image
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.db import transaction
from django.db.models import Count, Max, Q
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated

from .models import Package, PackageDetectionLink, PackageStatusEvent, TrackingEvent, ImageInspection
from .services import detector, ocr_engine, image_analysis, eta
from .services.ai_detector import AIDetectorError, analyze as analyze_parcel_image
from .services.parcel_rules import classify_dimensions


_camera_room_lock = threading.Lock()


def _camera_room_key(room_id):
    return f'phone-camera-room:{room_id}'


class PhoneCameraRoomView(APIView):
    """短时 WebRTC 信令房间；视频媒体走浏览器点对点连接，不经过 Django。"""
    permission_classes = [IsAuthenticated]

    def post(self, request):
        room_id = secrets.token_urlsafe(12)
        cache.set(_camera_room_key(room_id), {
            'owner_id': request.user.pk,
            'events': [],
            'next_id': 1,
        }, timeout=1800)
        return Response({'room_id': room_id, 'expires_in': 1800})


class PhoneCameraSignalView(APIView):
    permission_classes = [IsAuthenticated]

    def _room(self, request, room_id):
        room = cache.get(_camera_room_key(room_id))
        if not room or room['owner_id'] != request.user.pk:
            return None
        return room

    def get(self, request, room_id):
        room = self._room(request, room_id)
        if not room:
            return Response({'error': '配对已过期，或手机与电脑未使用同一账号登录。'}, status=status.HTTP_404_NOT_FOUND)
        role = request.query_params.get('role')
        if role not in ('phone', 'desktop'):
            return Response({'error': '无效的设备角色。'}, status=status.HTTP_400_BAD_REQUEST)
        try:
            after = int(request.query_params.get('after', '0'))
        except ValueError:
            after = 0
        events = [event for event in room['events'] if event['id'] > after and event['from'] != role]
        return Response({'events': events, 'last_id': room['next_id'] - 1})

    def post(self, request, room_id):
        role = request.data.get('role')
        event_type = request.data.get('type')
        payload = request.data.get('payload') or {}
        if role not in ('phone', 'desktop') or event_type not in ('offer', 'answer', 'stop'):
            return Response({'error': '无效的信令数据。'}, status=status.HTTP_400_BAD_REQUEST)
        if not isinstance(payload, dict) or len(str(payload)) > 200_000:
            return Response({'error': '信令内容无效或过大。'}, status=status.HTTP_400_BAD_REQUEST)
        with _camera_room_lock:
            room = self._room(request, room_id)
            if not room:
                return Response({'error': '配对已过期，请重新连接。'}, status=status.HTTP_404_NOT_FOUND)
            room['events'].append({'id': room['next_id'], 'from': role, 'type': event_type, 'payload': payload})
            room['next_id'] += 1
            # 房间只需交换最新几条 SDP/停止事件。
            room['events'] = room['events'][-8:]
            cache.set(_camera_room_key(room_id), room, timeout=1800)
        return Response({'ok': True})


def _load_image(request):
    """从请求中读取并解析图片"""
    f = request.FILES.get('image')
    if not f:
        return None, '缺少 image 字段'
    try:
        img = Image.open(f).convert('RGB')
        img.thumbnail((1600, 1600))
        return img, None
    except Exception as e:
        return None, f'图片解析失败: {e}'


def _importable(module):
    try:
        __import__(module)
        return True
    except Exception:
        return False


class HealthView(APIView):
    """后端与真实模型可用性探测"""

    def get(self, request):
        return Response({
            'status': 'ok',
            'yolo_available': _importable('ultralytics'),
            'paddleocr_available': _importable('paddleocr'),
            'opencv_available': _importable('cv2'),
            'openai_vision_configured': bool(os.environ.get('OPENAI_API_KEY', '').strip()),
            'openai_vision_model': os.environ.get('OPENAI_VISION_MODEL', 'gpt-6.1-sol'),
        })


@method_decorator(ensure_csrf_cookie, name='dispatch')
class CsrfView(APIView):
    """下发 CSRF cookie，供前端 POST 时读取 X-CSRFToken"""

    def get(self, request):
        return Response({'ok': True})


class DetectView(APIView):
    """AI 负责看图验视；尺寸齐全时按公开的演示规则做实测分级。"""

    @staticmethod
    def _measurement_assessment(data):
        keys = ('length_cm', 'width_cm', 'height_cm')
        raw_dimensions = [str(data.get(key, '') or '').strip() for key in keys]
        weight_raw = str(data.get('weight_kg', '') or '').strip()
        if not any(raw_dimensions):
            if weight_raw:
                raise ValueError('重量不能单独判定包裹尺寸，请填写长、宽、高。')
            return None
        if not all(raw_dimensions):
            raise ValueError('请同时填写长、宽、高，或全部留空使用 AI 视觉估计。')
        try:
            measured = classify_dimensions(*raw_dimensions, weight_kg=weight_raw or None)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc) or '尺寸和重量必须填写有效数字。')

        return {
            'size_estimate': measured['size_estimate'],
            'size_source': '实测规则',
            'size_basis': measured['size_basis'],
            'carrier_alert': measured['carrier_alert'],
            'measured_dimensions': {
                'length_cm': measured['length_cm'],
                'width_cm': measured['width_cm'],
                'height_cm': measured['height_cm'],
                'weight_kg': measured['weight_kg'],
            },
        }

    def post(self, request):
        img, err = _load_image(request)
        if err:
            return Response({'error': err}, status=status.HTTP_400_BAD_REQUEST)
        try:
            measured_assessment = self._measurement_assessment(request.data)
            source = str(request.data.get('source') or 'web')
            if source not in ('mobile', 'web', 'camera'):
                source = 'web'
            inspection = None
            requested_inspection_id = request.data.get('inspection_id')
            if requested_inspection_id and request.user and request.user.is_authenticated:
                try:
                    inspection = ImageInspection.objects.get(pk=int(requested_inspection_id), owner=request.user)
                except (TypeError, ValueError, ImageInspection.DoesNotExist):
                    return Response({'error': '找不到这张手机上传记录，请重新拍照上传。'}, status=status.HTTP_404_NOT_FOUND)
            result = analyze_parcel_image(img)
            if measured_assessment:
                result.setdefault('assessment', {}).update(measured_assessment)
            result['fallback'] = False
            if request.user and request.user.is_authenticated and source != 'camera':
                try:
                    import uuid

                    image_buffer = BytesIO()
                    img.save(image_buffer, format='JPEG', quality=90)
                    if inspection is None:
                        inspection = ImageInspection.objects.create(
                            owner=request.user,
                            record_code='PENDING',
                            image=ContentFile(image_buffer.getvalue(), name=f'inspection_{uuid.uuid4().hex}.jpg'),
                            source=source,
                        )
                        inspection.record_code = f'PKG-{inspection.pk:06d}'
                    inspection.result = result
                    inspection.status = 'detected'
                    inspection.length_cm = (measured_assessment or {}).get('measured_dimensions', {}).get('length_cm')
                    inspection.width_cm = (measured_assessment or {}).get('measured_dimensions', {}).get('width_cm')
                    inspection.height_cm = (measured_assessment or {}).get('measured_dimensions', {}).get('height_cm')
                    inspection.weight_kg = (measured_assessment or {}).get('measured_dimensions', {}).get('weight_kg')
                    inspection.save()
                    result['inspection_id'] = inspection.pk
                    result['record_code'] = inspection.record_code
                except Exception:
                    # Keep a successful AI response even if optional history storage fails.
                    inspection = None
            return Response(result)
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except AIDetectorError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)


class ImageInspectionUploadView(APIView):
    """Save a mobile photo immediately without requiring AI inference."""
    permission_classes = [IsAuthenticated]

    def post(self, request):
        import uuid
        uploaded = request.FILES.get('image')
        if not uploaded:
            return Response({'error': '请先拍照或选择一张图片。'}, status=status.HTTP_400_BAD_REQUEST)
        if uploaded.size > 10 * 1024 * 1024:
            return Response({'error': '图片不能超过 10 MB。'}, status=status.HTTP_400_BAD_REQUEST)
        img, err = _load_image(request)
        if err:
            return Response({'error': err}, status=status.HTTP_400_BAD_REQUEST)
        try:
            measured = DetectView._measurement_assessment(request.data)
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        output = BytesIO()
        img.save(output, format='JPEG', quality=90)
        source_name = f'inspection_{uuid.uuid4().hex}.jpg'
        dimensions = (measured or {}).get('measured_dimensions', {})
        record = ImageInspection.objects.create(
            owner=request.user,
            record_code='PENDING',
            image=ContentFile(output.getvalue(), name=source_name),
            result={},
            status='pending',
            length_cm=dimensions.get('length_cm'),
            width_cm=dimensions.get('width_cm'),
            height_cm=dimensions.get('height_cm'),
            weight_kg=dimensions.get('weight_kg'),
            source='mobile',
        )
        record.record_code = f'PKG-{record.pk:06d}'
        record.save(update_fields=['record_code'])
        return Response({
            'inspection_id': record.pk,
            'record_code': record.record_code,
            'status': record.status,
            'message': '照片已上传，电脑端可以查看；需要识别时再启动 AI 检测。',
        }, status=status.HTTP_201_CREATED)


class ImageInspectionFeedView(APIView):
    """Poll recent image inspections for the currently signed-in user."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        queryset = ImageInspection.objects.filter(owner=request.user)
        latest_id = queryset.aggregate(value=Max('id'))['value'] or 0
        records = list(queryset.order_by('-id')[:10])
        records.reverse()
        return Response({
            'latest_id': latest_id,
            'records': [{
                'id': record.id,
                'record_code': record.record_code,
                'image_url': request.build_absolute_uri(record.image.url),
                'created_at': record.created_at.isoformat(),
                'source': record.source,
                'status': record.status,
                'result': record.result,
                'measurements': {
                    'length_cm': record.length_cm,
                    'width_cm': record.width_cm,
                    'height_cm': record.height_cm,
                    'weight_kg': record.weight_kg,
                },
            } for record in records],
        })


class ImageInspectionHistoryView(APIView):
    """Return a paginated inspection archive for the signed-in user."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        from django.core.paginator import Paginator

        kind = request.query_params.get('kind', 'all')
        page_size = 5 if kind == 'detected' else 3
        queryset = ImageInspection.objects.filter(owner=request.user)
        if kind == 'detected':
            queryset = queryset.filter(status='detected')
        if request.query_params.get('ids_only') == '1':
            return Response({
                'count': queryset.count(),
                'ids': list(queryset.order_by('-id').values_list('id', flat=True)),
            })
        paginator = Paginator(queryset.order_by('-id'), page_size)
        page = paginator.get_page(request.query_params.get('page', 1))
        return Response({
            'count': paginator.count,
            'page': page.number,
            'pages': paginator.num_pages,
            'page_size': page_size,
            'records': [{
                'id': record.id,
                'record_code': record.record_code,
                'image_url': request.build_absolute_uri(record.image.url),
                'created_at': record.created_at.isoformat(),
                'source': record.source,
                'status': record.status,
                'result': record.result,
                'measurements': {
                    'length_cm': record.length_cm,
                    'width_cm': record.width_cm,
                    'height_cm': record.height_cm,
                    'weight_kg': record.weight_kg,
                },
            } for record in page.object_list],
        })


class ImageInspectionSelectionView(APIView):
    """Delete selected detected inspections owned by the signed-in user."""
    permission_classes = [IsAuthenticated]

    def delete(self, request):
        ids = request.data.get('ids')
        if not isinstance(ids, list) or not ids or len(ids) > 1000:
            return Response({'error': '请选择 1 到 1000 条检测记录。'}, status=status.HTTP_400_BAD_REQUEST)
        try:
            record_ids = list(dict.fromkeys(int(value) for value in ids))
        except (TypeError, ValueError):
            return Response({'error': '检测记录编号无效。'}, status=status.HTTP_400_BAD_REQUEST)
        if any(record_id <= 0 for record_id in record_ids):
            return Response({'error': '检测记录编号无效。'}, status=status.HTTP_400_BAD_REQUEST)

        kind = request.query_params.get('kind', 'detected')
        queryset = ImageInspection.objects.filter(owner=request.user, pk__in=record_ids)
        if kind != 'all':
            queryset = queryset.filter(status='detected')
        records = list(queryset)
        if len(records) != len(record_ids):
            return Response({'error': '部分记录不存在或不属于当前账号，请刷新后重试。'}, status=status.HTTP_404_NOT_FOUND)
        record_codes = [record.record_code for record in records]
        for record in records:
            if record.image:
                record.image.delete(save=False)
        queryset = ImageInspection.objects.filter(owner=request.user, pk__in=record_ids)
        if kind != 'all':
            queryset = queryset.filter(status='detected')
        deleted_count, _ = queryset.delete()
        return Response({'deleted': deleted_count, 'ids': record_ids, 'record_codes': record_codes})


class ImageInspectionMeasurementsView(APIView):
    """Persist manually measured parcel dimensions on an inspection record."""
    permission_classes = [IsAuthenticated]

    def patch(self, request, inspection_id):
        try:
            record = ImageInspection.objects.get(pk=inspection_id, owner=request.user)
        except ImageInspection.DoesNotExist:
            return Response({'error': '检测记录不存在或不属于当前账号。'}, status=status.HTTP_404_NOT_FOUND)

        fields = {
            'length_cm': '长',
            'width_cm': '宽',
            'height_cm': '高',
            'weight_kg': '重量',
        }
        updates = {}
        for field, label in fields.items():
            if field not in request.data:
                continue
            raw_value = request.data.get(field)
            if raw_value in (None, ''):
                updates[field] = None
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                return Response({'error': f'{label}必须是数字，或留空不填写。'}, status=status.HTTP_400_BAD_REQUEST)
            if not 0 < value <= 1000:
                return Response({'error': f'{label}必须大于 0 且不超过 1000。'}, status=status.HTTP_400_BAD_REQUEST)
            updates[field] = value
        if not updates:
            return Response({'error': '没有提供需要保存的尺寸。'}, status=status.HTTP_400_BAD_REQUEST)
        for field, value in updates.items():
            setattr(record, field, value)
        update_fields = [*updates.keys(), 'updated_at']
        if all(getattr(record, field) is not None for field in ('length_cm', 'width_cm', 'height_cm')):
            measured = classify_dimensions(record.length_cm, record.width_cm, record.height_cm,
                                           weight_kg=record.weight_kg)
            result = dict(record.result or {})
            assessment = dict(result.get('assessment') or {})
            assessment.update({
                'size_estimate': measured['size_estimate'],
                'size_source': '实测规则',
                'size_basis': measured['size_basis'],
                'carrier_alert': measured['carrier_alert'],
                'measured_dimensions': {
                    'length_cm': measured['length_cm'],
                    'width_cm': measured['width_cm'],
                    'height_cm': measured['height_cm'],
                    'weight_kg': measured['weight_kg'],
                },
            })
            result['assessment'] = assessment
            record.result = result
            update_fields.append('result')
        record.save(update_fields=update_fields)
        if record.package_id:
            _sync_inspection_dimensions_to_package(record, clear_incomplete=True)
        return Response({'saved': True, 'measurements': {
            'length_cm': record.length_cm,
            'width_cm': record.width_cm,
            'height_cm': record.height_cm,
            'weight_kg': record.weight_kg,
        }})


class ImageInspectionPackageCreateView(APIView):
    """Create a ledger package from an owned image-inspection record."""
    permission_classes = [IsAuthenticated]

    def post(self, request, inspection_id):
        try:
            inspection = ImageInspection.objects.select_related('package').get(
                pk=inspection_id, owner=request.user,
            )
        except ImageInspection.DoesNotExist:
            return Response({'error': '图片检测记录不存在或不属于当前账号。'}, status=status.HTTP_404_NOT_FOUND)
        if inspection.status != 'detected' or not inspection.result:
            return Response({'error': '请先完成图片检测，再记录到包裹台账。'}, status=status.HTTP_400_BAD_REQUEST)
        if inspection.package_id:
            return Response({'ok': True, 'created': False, 'package_no': inspection.package.no,
                             'record_code': inspection.record_code})

        assessment = (inspection.result or {}).get('assessment') or {}
        objects = (inspection.result or {}).get('boxes') or []
        first_object = next((obj for obj in objects if isinstance(obj, dict)), {})
        item = str(first_object.get('cls') or assessment.get('package_type') or '图片检测包裹').strip()
        if item in {'未能确认', '无法确认', '未识别物品'}:
            item = str(first_object.get('cls') or '图片检测包裹').strip()
        item = item[:64] or '图片检测包裹'
        category_map = {
            '箱包': '家居用品', '电子产品': '电子产品', '服装': '服装',
            '食品': '食品', '易碎品': '家居用品', '包裹': '其他', '其他': '其他',
        }
        category = category_map.get(str(first_object.get('category') or ''), '其他')
        dims = (inspection.length_cm, inspection.width_cm, inspection.height_cm)
        size_estimate = str(assessment.get('size_estimate') or '').strip()
        if all(value is not None for value in dims):
            try:
                size_estimate = classify_dimensions(*dims, weight_kg=inspection.weight_kg)['size_estimate']
            except ValueError:
                pass

        with transaction.atomic():
            existing = Package.objects.select_for_update().filter(
                source_record_code=inspection.record_code,
            ).first()
            if existing:
                inspection.package = existing
                inspection.save(update_fields=['package', 'updated_at'])
                return Response({'ok': True, 'created': False, 'package_no': existing.no,
                                 'record_code': inspection.record_code})
            now = datetime.now()
            prefix = f'CB{now.year}{now.month:02d}{now.day:02d}'
            package = Package.objects.create(
                source_record_code=inspection.record_code,
                no=_next_package_no(prefix),
                item=item,
                category=category,
                weight_kg=inspection.weight_kg,
                # Image recognition cannot know the actual route or transport mode.
                from_city='',
                to_city='',
                transport='',
                status='待分拣',
                length_cm=inspection.length_cm,
                width_cm=inspection.width_cm,
                height_cm=inspection.height_cm,
                ai_size_estimate=size_estimate if size_estimate in {'小件', '中件', '大件'} else '',
            )
            inspection.package = package
            inspection.save(update_fields=['package', 'updated_at'])
            PackageStatusEvent.objects.create(
                package=package, from_status='', to_status=package.status,
                note='图片检测入账', changed_by=request.user,
            )
        return Response({'ok': True, 'created': True, 'package_no': package.no,
                         'record_code': inspection.record_code}, status=status.HTTP_201_CREATED)


class BatchTemplateView(APIView):
    """Download a starter workbook with the expected parcel columns."""

    def get(self, request):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = '包裹数据'
        headers = ['包裹编号', '物品名称', '长(cm)', '宽(cm)', '高(cm)', '重量(kg)', '包装异常/备注']
        sheet.append(headers)
        sample_rows = [
            ['DEMO-001', '手机壳及配件', 20, 15, 5, 0.3, '正常'],
            ['DEMO-002', '手机配件纸盒', 25, 18, 10, 1.2, '正常'],
            ['DEMO-003', 'A4 文件纸箱', 32, 24, 5, 1.5, '正常'],
            ['DEMO-004', '鞋盒', 35, 24, 13, 1.8, '正常'],
            ['DEMO-005', '衣物快递袋', 40, 30, 8, 1.0, '封口完整'],
            ['DEMO-006', '中型纸箱', 45, 30, 20, 3.4, '正常'],
            ['DEMO-007', '咖啡机', 48, 35, 32, 8.0, '易碎物品'],
            ['DEMO-008', '玻璃器皿', 38, 28, 24, 5.2, '易碎；需要防震'],
            ['DEMO-009', '电脑显示器', 75, 55, 18, 11.5, '易碎；屏幕类'],
            ['DEMO-010', '大号行李箱', 70, 48, 28, 7.6, '正常'],
            ['DEMO-011', '大型纸箱', 80, 60, 45, 18.0, '正常'],
            ['DEMO-012', '滑雪板长包装', 150, 35, 20, 9.0, '超长件；人工核对线路'],
            ['DEMO-013', '金属设备部件', 50, 40, 30, 22.0, '超重件'],
            ['DEMO-014', '杂货纸箱', 45, 30, 20, 3.4, '外箱角部破损'],
            ['DEMO-015', '食品纸箱', 30, 20, 15, 2.0, '外包装潮湿'],
            ['DEMO-016', '服装纸箱', 35, 25, 20, 2.2, '封口胶带松脱'],
            ['DEMO-017', '待核实样品', None, 20, 10, 1.0, '缺少长边尺寸，演示错误行反馈'],
        ]
        for row in sample_rows:
            sheet.append(row)
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = f'A1:G{sheet.max_row}'
        instructions = workbook.create_sheet('填写说明')
        instructions.append(['这是可直接试跑的样例数据集，共含 17 条演示记录；使用真实数据前请替换 DEMO 行。'])
        instructions.append(['尺寸单位为 cm，重量单位为 kg；长宽高应填写包裹外包装实测尺寸。'])
        instructions.append(['包装异常/备注可填写破损、潮湿、封口松脱、易碎等信息；留空时系统会注明无法判断外观问题。'])
        instructions.append(['导出结果新增：分拣大小、问题反馈、处理建议、FedEx 国际件参考提示和处理状态。'])
        instructions.append(['系统分级为演示规则，FedEx 国际件提示仅供参考；实际限制请按目的地和服务查询。'])
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='9B7B3D')
        for column, width in {'A': 18, 'B': 24, 'C': 14, 'D': 14, 'E': 14, 'F': 14, 'G': 36}.items():
            sheet.column_dimensions[column].width = width

        output = BytesIO()
        workbook.save(output)
        response = HttpResponse(
            output.getvalue(),
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )
        response['Content-Disposition'] = 'attachment; filename="parcel_batch_template.xlsx"'
        return response


class DetectionDatasetExportView(APIView):
    """Export one or more image inspections as batch-compatible XLSX rows."""
    permission_classes = [IsAuthenticated]

    def post(self, request):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        inspection_ids = request.data.get('inspection_ids')
        if inspection_ids is not None:
            if not isinstance(inspection_ids, list) or not inspection_ids or len(inspection_ids) > 1000:
                return Response({'error': '请选择 1 到 1000 条检测记录。'}, status=status.HTTP_400_BAD_REQUEST)
            try:
                requested_ids = list(dict.fromkeys(int(value) for value in inspection_ids))
            except (TypeError, ValueError):
                return Response({'error': '检测记录编号无效。'}, status=status.HTTP_400_BAD_REQUEST)
            if any(record_id <= 0 for record_id in requested_ids):
                return Response({'error': '检测记录编号无效。'}, status=status.HTTP_400_BAD_REQUEST)
            inspections = list(ImageInspection.objects.filter(
                owner=request.user, status='detected', pk__in=requested_ids,
            ))
            if len(inspections) != len(requested_ids):
                return Response({'error': '部分记录不存在或不属于当前账号，请刷新后重试。'}, status=status.HTTP_404_NOT_FOUND)
            inspection_by_id = {record.id: record for record in inspections}
            records = []
            for record_id in requested_ids:
                inspection = inspection_by_id[record_id]
                result = inspection.result if isinstance(inspection.result, dict) else {}
                boxes = result.get('boxes') or []
                records.append({
                    'record_id': inspection.record_code,
                    'item_names': [
                        box.get('cls') or box.get('name')
                        for box in boxes if isinstance(box, dict) and (box.get('cls') or box.get('name'))
                    ],
                    'length_cm': inspection.length_cm,
                    'width_cm': inspection.width_cm,
                    'height_cm': inspection.height_cm,
                    'weight_kg': inspection.weight_kg,
                    'assessment': result.get('assessment'),
                })
        else:
            records = request.data.get('records')
        if records is None and request.data.get('item_names') is not None:
            records = [request.data]
        if not isinstance(records, list) or not records:
            return Response({'error': '没有可导出的识别记录。'}, status=status.HTTP_400_BAD_REQUEST)
        if len(records) > 1000:
            return Response({'error': '单个数据集最多导出 1000 条识别记录。'}, status=status.HTTP_400_BAD_REQUEST)

        export_rows = []
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                return Response({'error': f'第 {index} 条识别记录格式不正确。'}, status=status.HTTP_400_BAD_REQUEST)
            record_id = str(record.get('record_id') or f'DEMO-{index:03d}')[:40]
            item_names = record.get('item_names')
            if not isinstance(item_names, list):
                return Response({'error': f'{record_id} 缺少 AI 识别物品名称。'}, status=status.HTTP_400_BAD_REQUEST)
            item_names = [str(name).strip()[:120] for name in item_names if str(name).strip()]
            if not item_names:
                return Response({'error': f'{record_id} 没有可导出的 AI 识别物品。'}, status=status.HTTP_400_BAD_REQUEST)

            dimensions = []
            for key, label in (('length_cm', '长'), ('width_cm', '宽'), ('height_cm', '高')):
                try:
                    value = float(record.get(key))
                except (TypeError, ValueError):
                    return Response({'error': f'{record_id} 缺少包裹实测{label}度。'}, status=status.HTTP_400_BAD_REQUEST)
                if not 0 < value <= 1000:
                    return Response({'error': f'{record_id} 的{label}度必须大于 0 且不超过 1000 cm。'}, status=status.HTTP_400_BAD_REQUEST)
                dimensions.append(value)

            weight_raw = record.get('weight_kg')
            weight = None
            if weight_raw not in (None, ''):
                try:
                    weight = float(weight_raw)
                except (TypeError, ValueError):
                    return Response({'error': f'{record_id} 的重量必须是数字，或留空不填写。'}, status=status.HTTP_400_BAD_REQUEST)
                if not 0 < weight <= 1000:
                    return Response({'error': f'{record_id} 的重量必须大于 0 且不超过 1000 kg。'}, status=status.HTTP_400_BAD_REQUEST)

            assessment = record.get('assessment') if isinstance(record.get('assessment'), dict) else {}
            condition = str(assessment.get('condition') or '').strip()
            issues = assessment.get('issues')
            issues = [str(item).strip() for item in issues if str(item).strip()] if isinstance(issues, list) else []
            advice = str(assessment.get('handling_advice') or '').strip()
            normal_markers = ('正常', '无明显异常', '无异常', '未见明显问题', '未见异常', '完好', '良好')
            damage_markers = ('破损', '撕裂', '开裂', '凹陷', '潮湿', '浸湿', '松脱', '松动', '漏液', '变形', '挤压', '损坏', '破洞', '渗漏', '污渍')
            condition_lower = condition.lower()
            has_damage = any(marker in condition_lower for marker in damage_markers)
            has_unnegated_abnormal = '异常' in condition_lower and not any(
                marker in condition_lower for marker in ('无异常', '无明显异常', '未见异常', '未见明显异常')
            )
            is_normal = any(marker in condition_lower for marker in normal_markers)
            if issues or has_damage or has_unnegated_abnormal:
                status_label = '异常'
            elif is_normal:
                status_label = '正常'
            else:
                status_label = '待复核'
            advice_summary = advice.split('。', 1)[0].strip()[:200] if advice else ''
            if status_label == '异常':
                issue_summary = '；'.join(issues[:3])[:100] or condition[:100] or 'AI 判断存在包装异常'
                advice_summary = advice_summary or '先拍照留档并人工复核，再按问题加固或更换包装。'
                note = f'异常；问题：{issue_summary}；建议：{advice_summary}'[:240]
            elif status_label == '正常':
                advice_summary = advice_summary or '按实测尺寸分级，出库前复核封口。'
                note = f'正常；建议：{advice_summary}'[:240]
            else:
                review_reason = condition[:80] if condition else 'AI 未能判断包装外观'
                advice_summary = advice_summary or '人工复核包装外观及封口后再出库。'
                note = f'待复核；判断：{review_reason}；建议：{advice_summary}'[:240]
            export_rows.append([record_id, '、'.join(item_names), *dimensions, weight, note])

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = '包裹数据'
        sheet.append(['包裹编号', '物品名称', '长(cm)', '宽(cm)', '高(cm)', '重量(kg)', '包装异常/备注'])
        for row in export_rows:
            sheet.append(row)
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = f'A1:G{sheet.max_row}'
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='9B7B3D')
        for column, width in {'A': 20, 'B': 42, 'C': 14, 'D': 14, 'E': 14, 'F': 14, 'G': 52}.items():
            sheet.column_dimensions[column].width = width
        instructions = workbook.create_sheet('填写说明')
        instructions.append(['本文件由图片检测结果生成，字段与批量处理模板兼容，可直接上传到“批量处理”。'])
        instructions.append(['物品名称来自 AI 图片识别；长宽高和重量取自图片检测页填写值，请确认是包裹外包装实测数据。'])
        instructions.append(['“包装异常/备注”先写正常、异常或待复核，再附可见问题和处理建议；AI 外观判断仅作辅助参考。'])
        instructions.append(['批量处理根据实测尺寸分级，不会重新检查图片。'])
        output = BytesIO()
        workbook.save(output)
        response = HttpResponse(
            output.getvalue(),
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )
        response['Content-Disposition'] = 'attachment; filename="detection_dataset.xlsx"'
        return response


class BatchClassifyView(APIView):
    """Classify package rows in an XLSX workbook without calling the vision model."""

    HEADER_ALIASES = {
        'parcel_id': {'包裹编号', '运单号', '编号', 'parcel_id', 'package_id', 'tracking_number'},
        'item_name': {'物品名称', '物品', '包裹名称', 'item_name', 'item', 'package_name'},
        'length': {'长(cm)', '长度(cm)', '长（cm）', '长度', 'length_cm', 'length'},
        'width': {'宽(cm)', '宽度(cm)', '宽（cm）', '宽度', 'width_cm', 'width'},
        'height': {'高(cm)', '高度(cm)', '高（cm）', '高度', 'height_cm', 'height'},
        'weight': {'重量(kg)', '重量（kg）', '重量', 'weight_kg', 'weight'},
        'notes': {'包装异常/备注', '异常备注', '问题备注', '包装备注', '包装状况', 'notes', 'issue', 'condition'},
    }

    @staticmethod
    def _normalize_header(value):
        return ''.join(str(value or '').strip().lower().split()).replace('（', '(').replace('）', ')')

    @classmethod
    def _inspect_workbook(cls, upload, include_all=False):
        """Read the active sheet and return its mapped columns plus row validation."""
        from openpyxl import load_workbook

        if not upload:
            raise ValueError('请先上传 Excel 文件。')
        if not upload.name.lower().endswith('.xlsx'):
            raise ValueError('目前支持 .xlsx 格式，请使用页面提供的 Excel 模板。')
        if upload.size > 10 * 1024 * 1024:
            raise ValueError('文件超过 10 MB，请拆分后再处理。')
        try:
            workbook = load_workbook(BytesIO(upload.read()), data_only=True, read_only=True)
        except Exception:
            raise ValueError('Excel 文件无法读取，请确认文件未损坏并使用 .xlsx 格式。')
        sheet = workbook.active
        if sheet.max_row > 10001:
            raise ValueError('单个工作表最多处理 10000 条包裹记录，请拆分文件。')
        headers = [cls._normalize_header(cell) for cell in next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), ())]
        columns = {}
        for index, header in enumerate(headers):
            for key, aliases in cls.HEADER_ALIASES.items():
                if header in {cls._normalize_header(alias) for alias in aliases}:
                    columns[key] = index
        missing = [key for key in ('length', 'width', 'height') if key not in columns]
        if missing:
            raise ValueError('缺少长、宽、高列。请使用模板，或确保表头包含：长(cm)、宽(cm)、高(cm)。')

        field_names = {
            'parcel_id': '包裹编号', 'item_name': '物品名称', 'length': '长(cm)',
            'width': '宽(cm)', 'height': '高(cm)', 'weight': '重量(kg)', 'notes': '异常/备注',
        }
        mappings = [{'field': label, 'column': headers[index]} for key, label in field_names.items() if (index := columns.get(key)) is not None]
        preview_rows, invalid_rows = [], []
        invalid_count = 0
        total = 0
        for row_number, values in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
            if not any(value is not None and str(value).strip() for value in values):
                continue
            total += 1
            def value_for(key):
                index = columns.get(key)
                return values[index] if index is not None and index < len(values) else None
            record = {
                'row': row_number,
                'parcel_id': str(value_for('parcel_id') or f'第 {row_number} 行'),
                'item_name': str(value_for('item_name') or '—'),
                'dimensions': ' × '.join(str(value_for(key) or '—') for key in ('length', 'width', 'height')),
                'weight': str(value_for('weight') or '—'),
            }
            try:
                classify_dimensions(value_for('length'), value_for('width'), value_for('height'), value_for('weight'))
                record['valid'] = True
                record['issue'] = ''
            except (TypeError, ValueError) as exc:
                record['valid'] = False
                record['issue'] = str(exc) or '尺寸数据无效'
                invalid_count += 1
                if len(invalid_rows) < 20:
                    invalid_rows.append({'row': row_number, 'parcel_id': record['parcel_id'], 'issue': record['issue']})
            if include_all or len(preview_rows) < 8:
                preview_rows.append(record)
        workbook.close()
        return {'total': total, 'mappings': mappings, 'preview': preview_rows, 'invalid_rows': invalid_rows, 'invalid_count': invalid_count}


    def post(self, request):
        from openpyxl import load_workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        import json

        upload = request.FILES.get('file')
        if not upload:
            return Response({'error': '请先上传 Excel 文件。'}, status=status.HTTP_400_BAD_REQUEST)
        if not upload.name.lower().endswith('.xlsx'):
            return Response({'error': '目前支持 .xlsx 格式，请使用页面提供的 Excel 模板。'}, status=status.HTTP_400_BAD_REQUEST)
        if upload.size > 10 * 1024 * 1024:
            return Response({'error': '文件超过 10 MB，请拆分后再处理。'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            workbook = load_workbook(BytesIO(upload.read()), data_only=True)
        except Exception:
            return Response({'error': 'Excel 文件无法读取，请确认文件未损坏并使用 .xlsx 格式。'}, status=status.HTTP_400_BAD_REQUEST)
        sheet = workbook.active
        if sheet.max_row > 10001:
            return Response({'error': '单个工作表最多处理 10000 条包裹记录，请拆分文件。'}, status=status.HTTP_400_BAD_REQUEST)

        header_cells = [self._normalize_header(cell.value) for cell in sheet[1]]
        columns = {}
        for index, header in enumerate(header_cells):
            for key, aliases in self.HEADER_ALIASES.items():
                if header in {self._normalize_header(alias) for alias in aliases}:
                    columns[key] = index
        missing = [key for key in ('length', 'width', 'height') if key not in columns]
        if missing:
            return Response({
                'error': '缺少长、宽、高列。请使用模板，或确保表头包含：长(cm)、宽(cm)、高(cm)。'
            }, status=status.HTTP_400_BAD_REQUEST)

        result_columns = ['包裹大小', '分级依据', '问题反馈', '处理建议', 'FedEx 国际件参考提示', '处理状态']
        for header in result_columns:
            sheet.cell(row=1, column=sheet.max_column + 1, value=header)
        result_start = sheet.max_column - len(result_columns) + 1
        counts = {'total': 0, '小件': 0, '中件': 0, '大件': 0, 'errors': 0, 'carrier_alerts': 0}

        def value_for(row, key):
            index = columns.get(key)
            return row[index] if index is not None and index < len(row) else None

        for row_number in range(2, sheet.max_row + 1):
            row_values = [sheet.cell(row=row_number, column=col).value for col in range(1, result_start)]
            if not any(value is not None and str(value).strip() for value in row_values):
                continue
            counts['total'] += 1
            try:
                result = classify_dimensions(
                    value_for(row_values, 'length'),
                    value_for(row_values, 'width'),
                    value_for(row_values, 'height'),
                    value_for(row_values, 'weight'),
                )
                status_text = '完成'
                counts[result['size_estimate']] += 1
                if '未触发该参考上限' not in result['carrier_alert']:
                    counts['carrier_alerts'] += 1
                notes = str(value_for(row_values, 'notes') or '').strip()
                item_name = str(value_for(row_values, 'item_name') or '').strip()
                note_lower = notes.lower()
                fragile_tokens = ('易碎', '玻璃', '陶瓷', '屏幕', '精密', 'fragile')
                damage_tokens = ('破损', '撕裂', '开裂', '凹陷', '潮湿', '浸湿', '松脱', '松动', '漏液', '变形', '挤压', 'damage', 'tear', 'wet', 'leak')
                damage_found = any(token in note_lower for token in damage_tokens)
                fragile_found = any(token in f'{item_name} {note_lower}'.lower() for token in fragile_tokens)
                if damage_found:
                    feedback = f'异常备注需复核：{notes}'
                    advice = '先拍照留档并人工检查；确认货物安全后再加固包装或更换外箱。'
                elif '未触发该参考上限' not in result['carrier_alert']:
                    feedback = '尺寸或重量触发承运参考上限提示。'
                    advice = '出库前核对目的地、服务类型和承运商规则；必要时改走大件/货运渠道。'
                elif fragile_found:
                    feedback = f'易碎/精密物品提示：{notes or item_name}'
                    advice = '增加缓冲材料并固定箱内物品，封箱后确认无晃动；按承运商要求贴易碎标识。'
                elif not notes or any(token in note_lower for token in ('正常', '无异常', '完好', '封口完整')):
                    feedback = (
                        f'备注标注包装正常：{notes}；Excel 批处理不检查图片外观。'
                        if notes else '未提供可确认的外观异常信息；Excel 批处理不检查图片外观。'
                    )
                    advice = {
                        '小件': '核对封口并填充箱内空隙，避免运输中物品晃动。',
                        '中件': '核对外箱强度、封口和填充；按实测尺寸选择运输服务。',
                        '大件': '人工复核搬运方式、外箱强度及承运线路限制，必要时加固或改走大件渠道。',
                    }[result['size_estimate']]
                else:
                    feedback = f'备注：{notes}'
                    advice = '请人工确认备注中的包装要求，并在出库前复核包裹外观与封口。'
                output_values = [
                    result['size_estimate'], result['size_basis'], feedback, advice,
                    result['carrier_alert'], status_text,
                ]
            except (TypeError, ValueError) as exc:
                counts['errors'] += 1
                output_values = ['', '', '尺寸数据不完整或无效。', '补全并核对长、宽、高及重量后重新处理。', '', f'数据错误：{str(exc)[:180]}']
            for offset, value in enumerate(output_values):
                sheet.cell(row=row_number, column=result_start + offset, value=value)

        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='9B7B3D')
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = sheet.dimensions
        for column_index in range(1, sheet.max_column + 1):
            longest = max((len(str(sheet.cell(row=r, column=column_index).value or '')) for r in range(1, min(sheet.max_row, 300) + 1)), default=12)
            sheet.column_dimensions[get_column_letter(column_index)].width = min(max(longest + 2, 12), 48)

        summary = workbook.create_sheet('批量处理摘要')
        summary.append(['包裹批量分级摘要', '结果'])
        summary.append(['有效记录', counts['total']])
        summary.append(['小件', counts['小件']])
        summary.append(['中件', counts['中件']])
        summary.append(['大件', counts['大件']])
        summary.append(['数据错误', counts['errors']])
        summary.append(['触发承运参考上限提示', counts['carrier_alerts']])
        summary.append(['系统分级规则', '小件：三边合计≤60cm且最长边≤40cm；中件：三边合计≤120cm且最长边≤60cm；超出为大件。重量>10kg至少为中件，>20kg为大件。'])
        summary.append(['承运参考', 'FedEx Express 国际件资料列出的参考上限：单件重量 68kg、最长边 274cm、最长边+围长 330cm。具体线路与服务请以承运商当前政策为准。'])
        for cell in summary[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='9B7B3D')
        summary.column_dimensions['A'].width = 26
        summary.column_dimensions['B'].width = 100
        summary.freeze_panes = 'A2'

        output = BytesIO()
        workbook.save(output)
        response = HttpResponse(
            output.getvalue(),
            content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )
        response['Content-Disposition'] = 'attachment; filename="parcel_batch_results.xlsx"'
        response['X-Batch-Stats'] = json.dumps(counts, ensure_ascii=True)
        return response


class BatchPreviewView(APIView):
    """Preflight the uploaded workbook before running classification."""

    def post(self, request):
        try:
            result = BatchClassifyView._inspect_workbook(
                request.FILES.get('file'),
                include_all=request.query_params.get('all') == '1',
            )
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        if result['total'] == 0:
            return Response({'error': '工作表中没有可处理的数据行。'}, status=status.HTTP_400_BAD_REQUEST)
        return Response(result)


class OcrView(APIView):
    """PaddleOCR 面单识别（上传图片）"""

    def post(self, request):
        img, err = _load_image(request)
        if err:
            return Response({'error': err}, status=status.HTTP_400_BAD_REQUEST)
        try:
            text, confidence = ocr_engine.recognize(img)
            fields = ocr_engine.parse_fields(text)
            return Response({
                'recognized': True,
                'model': 'paddleocr',
                'raw_text': text,
                'trackingNo': fields['trackingNo'],
                'orderNo': fields['orderNo'],
                'phone': fields['phone'],
                'address': fields['address'],
                'confidence': confidence,
            })
        except Exception as e:
            return Response({
                'recognized': False,
                'model': 'unavailable',
                'message': str(e),
            })


class AnomalyView(APIView):
    """包裹外观验视：语义视觉判断 + 像素统计辅助指标。"""

    def post(self, request):
        img, err = _load_image(request)
        if err:
            return Response({'error': err}, status=status.HTTP_400_BAD_REQUEST)
        result = image_analysis.anomaly_score(img)
        result['model'] = 'image-statistics'
        result['visual_assessment_available'] = False
        result['visual_assessment_note'] = '视觉验视服务暂不可用；本次图像统计分不具备破损识别能力。请人工检查包装。'
        try:
            vision_result = analyze_parcel_image(img)
        except AIDetectorError:
            # Keep the pixel-statistics fallback explicit; it must never imply that
            # a low edge/contrast score means the parcel is undamaged.
            pass
        else:
            result['assessment'] = vision_result.get('assessment') or {}
            result['summary'] = vision_result.get('summary') or ''
            result['vision_model'] = vision_result.get('model') or ''
            result['visual_assessment_available'] = bool(result['assessment'])
            if result['visual_assessment_available']:
                result['visual_assessment_note'] = ''
                result['model'] = 'vision+image-statistics'
        return Response(result)


class GradCamView(APIView):
    """真 Grad-CAM（YOLO 梯度回传），失败降级到图像梯度热区"""

    def post(self, request):
        img, err = _load_image(request)
        if err:
            return Response({'error': err}, status=status.HTTP_400_BAD_REQUEST)
        try:
            result = detector.gradcam(img, target_layer=request.data.get('layer', 'layer4'))
            result['fallback'] = False
        except Exception as e:
            hotspots = image_analysis.attention_heatmap(img)
            result = {
                'hotspots': hotspots,
                'model': 'image-gradient',
                'fallback': True,
                'message': str(e),
            }
        return Response(result)


class PredictView(APIView):
    """物流到达时间预测（确定性估算）"""

    def post(self, request):
        data = request.data
        from_city = data.get('from_city', '中国 · 深圳')
        to_city = data.get('to_city', '美国 · 洛杉矶')
        transport = data.get('transport', '航空')
        pkg_type = data.get('pkg_type', 'std')
        if from_city not in eta.CITIES or to_city not in eta.CITIES:
            return Response({'error': '始发地或目的地不在当前可估算城市范围内'}, status=status.HTTP_400_BAD_REQUEST)
        if from_city == to_city:
            return Response({'error': '始发地和目的地不能相同'}, status=status.HTTP_400_BAD_REQUEST)
        if transport not in {'航空', '海运', '陆运'}:
            return Response({'error': '不支持该运输方式'}, status=status.HTTP_400_BAD_REQUEST)
        if pkg_type not in {'std', 'express', 'cold', 'bulk'}:
            return Response({'error': '不支持该包裹类型'}, status=status.HTTP_400_BAD_REQUEST)
        try:
            weight_kg = float(data.get('weight_kg', 1.0))
            if not 0 < weight_kg <= 10000:
                raise ValueError
        except (TypeError, ValueError):
            return Response({'error': '包裹重量须大于 0 且不超过 10000 kg'}, status=status.HTTP_400_BAD_REQUEST)
        ship_date = data.get('ship_date') or None
        if ship_date:
            try:
                datetime.strptime(ship_date, '%Y-%m-%d')
            except (TypeError, ValueError):
                return Response({'error': '发货日期格式应为 YYYY-MM-DD'}, status=status.HTTP_400_BAD_REQUEST)
        result = eta.predict(from_city, to_city, transport, pkg_type, weight_kg, ship_date)
        result['model'] = 'deterministic-eta'
        return Response(result)


class TrackOverviewView(APIView):
    """物流追踪总览使用的台账统计、城市路线和最近流转记录。"""

    def get(self, request):
        all_packages = Package.objects.filter(is_demo_extra=False, source_detection_links__isnull=True)
        packages = all_packages
        status_filter = (request.query_params.get('status') or 'all').strip()
        range_filter = (request.query_params.get('range') or 'all').strip()
        range_days = {'7d': 7, '30d': 30, '90d': 90}.get(range_filter)
        cutoff = datetime.now() - timedelta(days=range_days) if range_days else None
        if status_filter != 'all':
            packages = packages.filter(status=status_filter)
        if cutoff:
            packages = packages.filter(created_at__gte=cutoff)

        delivered_statuses = ['已签收', '已交付']
        transit_statuses = ['已揽收', '国际运输', '运输中', '清关中', '清关完成', '派送中']
        total = packages.count()
        delivered = packages.filter(status__in=delivered_statuses).count()
        in_transit = packages.filter(status__in=transit_statuses).count()
        # 其余台账状态都计入待处理（包括入库、检测、分拣和异常处理）。
        pending = packages.exclude(status__in=delivered_statuses + transit_statuses).count()

        route_rows = list(packages.values('from_city', 'to_city').annotate(
            count=Count('id'),
        ).order_by('-count', 'from_city', 'to_city'))
        status_rows = list(packages.values('status').annotate(
            count=Count('id'),
        ).order_by('-count', 'status'))

        route_packages = []
        route_package_ids = []
        route_statuses = {}
        for row in packages.values('from_city', 'to_city', 'status').annotate(count=Count('id')):
            key = (row['from_city'], row['to_city'])
            route_statuses.setdefault(key, []).append({
                'status': row['status'] or '未填写状态', 'count': row['count'],
            })
        route_samples = {}
        for package in packages.values(
            'id', 'no', 'item', 'status', 'from_city', 'to_city', 'transport',
        ).order_by('-created_at', '-id'):
            key = (package['from_city'], package['to_city'])
            samples = route_samples.setdefault(key, [])
            if len(samples) < 6:
                samples.append({
                    'id': package['id'], 'no': package['no'],
                    'item': package['item'], 'status': package['status'],
                    'transport': package['transport'] or '未填写',
                })
        for index, row in enumerate(route_rows):
            key = (row['from_city'], row['to_city'])
            samples = route_samples.get(key, [])
            route_package_ids.extend(sample['id'] for sample in samples)
            route_packages.append({
                'index': index,
                'from': row['from_city'] or '未填写始发地',
                'to': row['to_city'] or '未填写目的地',
                'count': row['count'],
                'status_counts': route_statuses.get(key, []),
                'packages': samples,
            })

        latest_locations = {}
        location_status_events = PackageStatusEvent.objects.filter(
            package_id__in=route_package_ids,
        ).exclude(location='').order_by('-created_at', '-id')
        for event in location_status_events:
            latest_locations.setdefault(event.package_id, {
                'time': event.created_at, 'location': event.location,
            })
        location_tracking_events = TrackingEvent.objects.filter(
            package_id__in=route_package_ids,
        ).exclude(location='').order_by('-time', '-id')
        for event in location_tracking_events:
            current = latest_locations.get(event.package_id)
            if current is None or event.time > current['time']:
                latest_locations[event.package_id] = {
                    'time': event.time, 'location': event.location,
                }
        latest_activity = {}
        for event in PackageStatusEvent.objects.filter(
            package_id__in=route_package_ids,
        ).order_by('-created_at', '-id'):
            latest_activity.setdefault(event.package_id, {
                'time': event.created_at, 'title': event.to_status or '状态更新',
            })
        for event in TrackingEvent.objects.filter(
            package_id__in=route_package_ids,
        ).order_by('-time', '-id'):
            current = latest_activity.get(event.package_id)
            if current is None or event.time > current['time']:
                latest_activity[event.package_id] = {
                    'time': event.time, 'title': event.title or '物流节点更新',
                }
        for route in route_packages:
            for package in route['packages']:
                node = latest_locations.get(package['id'])
                package['current_node'] = node['location'] if node else ''
                package['current_node_time'] = node['time'].strftime('%Y-%m-%d %H:%M') if node else ''
                activity = latest_activity.get(package['id'])
                package['last_event_time'] = activity['time'].strftime('%Y-%m-%d %H:%M') if activity else ''
                package['last_event_title'] = activity['title'] if activity else package['status'] or '尚无流转记录'
                package.pop('id', None)

        # Expose actual, ordered checkpoint data so the overview map can draw each
        # transport leg from the ledger instead of inventing a direct route.
        sample_nos = [sample['no'] for route in route_packages for sample in route['packages']]
        package_ids_by_no = dict(Package.objects.filter(no__in=sample_nos).values_list('no', 'id'))
        samples_by_id = {
            package_ids_by_no.get(sample['no']): sample
            for route in route_packages for sample in route['packages']
            if package_ids_by_no.get(sample['no']) is not None
        }
        for event in TrackingEvent.objects.filter(package_id__in=samples_by_id).order_by('package_id', 'time', 'id'):
            sample = samples_by_id[event.package_id]
            sample.setdefault('route_stops', []).append({
                'name': event.location,
                'time': event.time.strftime('%Y-%m-%d %H:%M'),
                'title': event.title,
                'transport': event.transport or sample['transport'],
                'kind': 'checkpoint',
            })
        for event in PackageStatusEvent.objects.filter(package_id__in=samples_by_id).exclude(location='').order_by('package_id', 'created_at', 'id'):
            sample = samples_by_id[event.package_id]
            sample.setdefault('route_stops', []).append({
                'name': event.location,
                'time': event.created_at.strftime('%Y-%m-%d %H:%M'),
                'title': event.to_status,
                'transport': sample['transport'],
                'kind': 'status',
            })
        for sample in samples_by_id.values():
            sample.get('route_stops', []).sort(key=lambda stop: stop['time'])

        recent_events = []
        status_events = PackageStatusEvent.objects.filter(
            package__in=packages,
        )
        tracking_events = TrackingEvent.objects.filter(package__in=packages)
        if cutoff:
            status_events = status_events.filter(created_at__gte=cutoff)
            tracking_events = tracking_events.filter(time__gte=cutoff)
        for event in status_events.select_related('package').order_by('-created_at', '-id')[:8]:
            recent_events.append({
                'time_value': event.created_at,
                'no': event.package.no,
                'item': event.package.item,
                'title': event.to_status,
                'location': event.location,
                'description': event.note or (
                    f'{event.from_status} → {event.to_status}' if event.from_status
                    else '包裹建档'
                ),
            })
        for event in tracking_events.select_related('package').order_by('-time', '-id')[:8]:
            recent_events.append({
                'time_value': event.time,
                'no': event.package.no,
                'item': event.package.item,
                'title': event.title,
                'location': event.location,
                'description': event.description,
            })
        recent_events.sort(key=lambda event: event['time_value'], reverse=True)
        recent_events = [{
            # 项目使用本地时间且 USE_TZ=False，数据库时间为 naive datetime。
            'time': event['time_value'].strftime('%Y-%m-%d %H:%M'),
            'no': event['no'],
            'item': event['item'],
            'title': event['title'],
            'location': event['location'],
            'description': event['description'],
        } for event in recent_events[:8]]

        return Response({
            'total': total,
            'all_total': all_packages.count(),
            'in_transit': in_transit,
            'pending': pending,
            'delivered': delivered,
            'routes': [{
                'from': row['from_city'] or '未填写始发地',
                'to': row['to_city'] or '未填写目的地',
                'count': row['count'],
            } for row in route_rows[:8]],
            'route_count': len(route_rows),
            'range': range_filter if range_filter in {'all', '7d', '30d', '90d'} else 'all',
            'status_filter': status_filter,
            'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'time_basis': '包裹建档时间',
            'status_distribution': [{
                'status': row['status'] or '未填写状态',
                'count': row['count'],
            } for row in status_rows],
            'recent_events': recent_events,
            'route_groups': route_packages,
        })


class TrackOverviewPackageListView(APIView):
    """Return real ledger rows for a selected overview metric card."""

    def get(self, request):
        packages = Package.objects.filter(is_demo_extra=False, source_detection_links__isnull=True)
        status_filter = (request.query_params.get('status') or 'all').strip()
        if status_filter != 'all':
            packages = packages.filter(status=status_filter)
        range_filter = (request.query_params.get('range') or 'all').strip()
        range_days = {'7d': 7, '30d': 30, '90d': 90}.get(range_filter)
        if range_days:
            packages = packages.filter(created_at__gte=datetime.now() - timedelta(days=range_days))

        bucket = (request.query_params.get('bucket') or 'all').strip()
        delivered_statuses = ['已签收', '已交付']
        transit_statuses = ['已揽收', '国际运输', '运输中', '清关中', '清关完成', '派送中']
        if bucket == 'transit':
            packages = packages.filter(status__in=transit_statuses)
            title = '运输中'
        elif bucket == 'pending':
            packages = packages.exclude(status__in=delivered_statuses + transit_statuses)
            title = '待处理'
        elif bucket == 'delivered':
            packages = packages.filter(status__in=delivered_statuses)
            title = '已送达'
        else:
            bucket = 'all'
            title = '台账包裹'

        total = packages.count()
        rows = list(packages.values(
            'no', 'item', 'status', 'from_city', 'to_city', 'weight_kg', 'created_at',
        ).order_by('-created_at', '-id')[:100])
        return Response({
            'bucket': bucket,
            'title': title,
            'total': total,
            'packages': [{
                **row,
                'from_city': row['from_city'] or '未填写始发地',
                'to_city': row['to_city'] or '未填写目的地',
                'created_at': row['created_at'].strftime('%Y-%m-%d %H:%M'),
            } for row in rows],
            'truncated': total > len(rows),
        })


class LogisticsAnomalyView(APIView):
    """Operational logistics exceptions derived from package and movement records."""
    permission_classes = [IsAuthenticated]

    ACTIVE_STATUSES = {'已揽收', '国际运输', '运输中', '清关中', '清关完成', '派送中'}
    DELIVERED_STATUSES = {'已签收', '已交付'}

    @staticmethod
    def _missing_city(value):
        value = str(value or '').strip()
        return not value or bool(re.match(
            r'^(?:待|未知|未填写|未录入|暂无|未分配|待分配|unassigned|pending|n/?a)',
            value, re.I,
        ))

    def get(self, request):
        try:
            stale_hours = int(request.query_params.get('stale_hours', 48))
        except (TypeError, ValueError):
            stale_hours = 48
        stale_hours = min(168, max(12, stale_hours))
        now = datetime.now()
        packages = Package.objects.filter(
            is_demo_extra=False,
            source_detection_links__isnull=True,
        ).prefetch_related('events', 'status_history')

        rows = []
        stale_count = 0
        data_gap_count = 0
        for package in packages:
            events = list(package.events.all())
            status_events = list(package.status_history.all())
            timed_records = [(package.created_at, '包裹建档', '')]
            timed_records.extend((event.time, event.title or '物流节点', event.location) for event in events)
            timed_records.extend((event.created_at, event.to_status or '状态更新', event.location) for event in status_events)
            timed_records.sort(key=lambda row: row[0] or datetime.min)
            last_time, last_title, last_location = timed_records[-1] if timed_records else (None, '', '')
            located_records = [(event.time, event.location, event.title or '物流节点') for event in events if (event.location or '').strip()]
            located_records.extend(
                (event.created_at, event.location, event.to_status or '状态更新')
                for event in status_events if (event.location or '').strip()
            )
            latest_location_record = max(located_records, key=lambda row: row[0] or datetime.min) if located_records else None
            located_checkpoints = [event for event in events if (event.location or '').strip()]
            latest_checkpoint = max(located_checkpoints, key=lambda event: event.time or datetime.min) if located_checkpoints else None
            current_location = latest_location_record[1] if latest_location_record else last_location
            idle_hours = max(0, round((now - last_time).total_seconds() / 3600, 1)) if last_time else None
            status_value = package.status or '状态未知'
            reasons = []

            if status_value == '异常处理中':
                reasons.append({
                    'code': 'manual_exception', 'title': '已标记异常处理中', 'severity': 'high',
                    'description': '台账当前状态已进入异常处理，需跟进处理结果。',
                })
            if package.status in self.ACTIVE_STATUSES and idle_hours is not None and idle_hours >= stale_hours:
                severity = 'critical' if idle_hours >= 120 else ('high' if idle_hours >= 72 else 'medium')
                reasons.append({
                    'code': 'stale', 'title': '物流长时间未更新', 'severity': severity,
                    'description': f'已连续 {idle_hours:g} 小时没有新的状态或轨迹记录（提醒阈值 {stale_hours} 小时）。',
                })
            if package.status in self.ACTIVE_STATUSES and latest_checkpoint:
                checkpoint_title = latest_checkpoint.title or ''
                checkpoint_hours = max(0, round((now - latest_checkpoint.time).total_seconds() / 3600, 1))
                if '中转' in checkpoint_title and checkpoint_hours >= 24:
                    reasons.append({
                        'code': 'hub_stay', 'title': '中转节点停留较久',
                        'severity': 'high' if checkpoint_hours >= 48 else 'medium',
                        'description': f'{latest_checkpoint.location} · {checkpoint_hours:g} 小时前记录到达中转节点。',
                    })
            if package.status in self.ACTIVE_STATUSES and not located_records:
                reasons.append({
                    'code': 'no_checkpoint', 'title': '缺少城市轨迹节点', 'severity': 'low',
                    'description': '包裹处于运输阶段，但尚无带地点的物流轨迹记录。',
                })
            if package.eta_date and package.eta_date < now.date() and package.status not in self.DELIVERED_STATUSES:
                overdue_days = (now.date() - package.eta_date).days
                reasons.append({
                    'code': 'eta_overdue', 'title': '预计送达日期已过',
                    'severity': 'high' if overdue_days >= 3 else 'medium',
                    'description': f'预计送达日期为 {package.eta_date.strftime("%Y-%m-%d")}，已逾期 {overdue_days} 天。',
                })
            missing_origin = self._missing_city(package.from_city)
            missing_destination = self._missing_city(package.to_city)
            if missing_origin or missing_destination:
                missing = '始发地和目的地' if missing_origin and missing_destination else ('始发地' if missing_origin else '目的地')
                reasons.append({
                    'code': 'route_incomplete', 'title': '路线信息不完整', 'severity': 'low',
                    'description': f'包裹台账尚未填写{missing}。',
                })
            if package.status in self.DELIVERED_STATUSES:
                delivered_recorded = any(event.to_status in self.DELIVERED_STATUSES for event in status_events)
                if not delivered_recorded:
                    reasons.append({
                        'code': 'delivery_time_missing', 'title': '缺少签收时间记录', 'severity': 'low',
                        'description': '当前状态为已送达，但状态历史中没有签收或交付时间。',
                    })
            if not reasons:
                continue

            severity_rank = {'critical': 3, 'high': 2, 'medium': 1, 'low': 0}
            severity = max((reason['severity'] for reason in reasons), key=lambda value: severity_rank[value])
            if any(reason['code'] in {'stale', 'hub_stay'} for reason in reasons):
                stale_count += 1
            if any(reason['code'] in {'no_checkpoint', 'route_incomplete', 'delivery_time_missing'} for reason in reasons):
                data_gap_count += 1
            rows.append({
                'no': package.no, 'item': package.item, 'status': status_value,
                'from': package.from_city or '未填写始发地', 'to': package.to_city or '未填写目的地',
                'transport': package.transport or '未记录', 'latest_location': current_location or '暂无地点记录',
                'latest_event': last_title or '暂无流转记录',
                'last_update': last_time.strftime('%Y-%m-%d %H:%M') if last_time else '',
                'idle_hours': idle_hours, 'eta_date': package.eta_date.strftime('%Y-%m-%d') if package.eta_date else '',
                'severity': severity, 'reasons': reasons,
            })

        severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        rows.sort(key=lambda row: (severity_order[row['severity']], -(row['idle_hours'] or 0), row['no']))
        urgent_count = sum(1 for row in rows if row['severity'] in {'critical', 'high'})
        severity_counts = {
            level: sum(1 for row in rows if row['severity'] == level)
            for level in ('critical', 'high', 'medium', 'low')
        }
        reason_counts = {}
        for row in rows:
            for reason_code in {reason['code'] for reason in row['reasons']}:
                reason_counts[reason_code] = reason_counts.get(reason_code, 0) + 1
        return Response({
            'summary': {
                'total': len(rows), 'urgent': urgent_count, 'stale': stale_count,
                'data_gaps': data_gap_count, 'ledger_total': packages.count(),
                'severity_counts': severity_counts, 'reason_counts': reason_counts,
            },
            'stale_hours': stale_hours,
            'updated_at': now.strftime('%Y-%m-%d %H:%M:%S'),
            'source_note': '仅依据包裹台账、状态历史与轨迹记录；提醒规则用于排查，不代表承运方实时定位。',
            'exceptions': rows[:300],
            'truncated': len(rows) > 300,
        })


class TrackView(APIView):
    """查找台账包裹，并用台账状态历史构建物流时间线。"""

    def get(self, request):
        no = (request.query_params.get('no') or '').strip().upper()
        if not no:
            return Response({'error': '请输入系统包裹号、图片检测编号或过带编号。'},
                            status=status.HTTP_400_BAD_REQUEST)

        lookup = (Q(no__iexact=no) | Q(source_record_code__iexact=no) |
                  Q(detection_links__record_code__iexact=no))
        if getattr(request.user, 'is_authenticated', False):
            lookup |= Q(inspections__owner=request.user, inspections__record_code__iexact=no)
        matches = Package.objects.filter(
            lookup,
            is_demo_extra=False,
            source_detection_links__isnull=True,
        ).distinct()
        if not matches.exists():
            return Response({'error': '未找到台账包裹，请核对编号或先在包裹管理中建档。'},
                            status=status.HTTP_404_NOT_FOUND)
        if matches.count() > 1:
            return Response({'error': '该检测编号关联到多个台账包裹，请使用系统包裹号查询。'},
                            status=status.HTTP_409_CONFLICT)

        package = matches.first()
        status_events = list(package.status_history.select_related('changed_by').order_by('created_at', 'id'))
        tracking_events = list(package.events.select_related('created_by').order_by('time', 'id'))
        current_event_index = next(
            (index for index in range(len(status_events) - 1, -1, -1)
             if status_events[index].to_status == package.status),
            -1,
        )
        timeline = [{
            '_sort': event.created_at,
            't': event.created_at.strftime('%Y-%m-%d %H:%M'),
            'title': event.to_status,
            'loc': event.location,
            'desc': event.note or (f'{event.from_status} → {event.to_status}' if event.from_status else '包裹建档'),
            'actor': event.changed_by.username if event.changed_by else '系统',
            'kind': 'status',
            'isDone': index < current_event_index,
            'isCurrent': index == current_event_index,
        } for index, event in enumerate(status_events)]
        timeline.extend({
            '_sort': event.time,
            't': event.time.strftime('%Y-%m-%d %H:%M'),
            'title': event.title,
            'loc': event.location,
            'desc': event.description,
            'actor': event.created_by.username if event.created_by else '人工记录',
            'kind': 'checkpoint',
            'transport': event.transport or package.transport or '未填写',
            'isDone': True,
            'isCurrent': False,
        } for event in tracking_events)
        timeline.sort(key=lambda event: event['_sort'])
        for event in timeline:
            event.pop('_sort', None)

        eta_value = package.eta_date.strftime('%Y-%m-%d') if package.eta_date else ''
        eta_note = '台账预计日期' if eta_value else ''
        eta_range = None
        departure_event = next(
            (event for event in status_events if event.to_status in {'已揽收', '运输中', '国际运输'}),
            None,
        )
        delivery_event = next(
            (event for event in reversed(status_events) if event.to_status in {'已签收', '已交付'}),
            None,
        )
        moving_statuses = {
            '已揽收', '运输中', '国际运输', '清关中', '清关完成', '派送中',
        }
        if not eta_value and package.status in moving_statuses:
            departure_date = departure_event.created_at.date() if departure_event else package.created_at.date()
            if package.from_city in eta.CITIES and package.to_city in eta.CITIES:
                estimate = eta.predict(
                    from_city=package.from_city,
                    to_city=package.to_city,
                    transport='陆运' if package.transport == '公路' else package.transport,
                    pkg_type='std',
                    weight_kg=package.weight_kg or 1.0,
                    ship_date=departure_date.strftime('%Y-%m-%d'),
                )
                eta_value = estimate['eta_date']
                eta_range = [estimate['range_start'], estimate['range_end']]
                eta_note = f"时效模型估算 · 预计区间 {estimate['range_start']} 至 {estimate['range_end']} · 以实际物流为准"
            else:
                eta_note = '当前始发地或目的地不在估算城市范围内，可在台账填写预计日期。'
        elif not eta_value and package.status in {'已签收', '已交付'}:
            eta_note = '包裹已送达，实际签收时间见状态时间线。'
        elif not eta_value:
            eta_note = '包裹进入已揽收或运输中后，系统才按路线估算。'
        return Response({
            'no': package.no,
            'item': package.item,
            'category': package.category,
            'weight_kg': package.weight_kg,
            'length_cm': package.length_cm,
            'width_cm': package.width_cm,
            'height_cm': package.height_cm,
            **_package_size_summary(package),
            'from': package.from_city,
            'to': package.to_city,
            'status': package.status,
            'eta': eta_value,
            'eta_range': eta_range,
            'eta_note': eta_note,
            'origin_time': departure_event.created_at.strftime('%Y-%m-%d %H:%M') if departure_event else '',
            'destination_time': delivery_event.created_at.strftime('%Y-%m-%d %H:%M') if delivery_event else '',
            'timeline': timeline,
            'route_stops': [
                {'name': event['loc'], 'time': event['t'], 'kind': event['kind'], 'title': event['title'],
                 'transport': event.get('transport') or package.transport}
                for event in timeline if event['loc']
            ],
            'transport': package.transport or '未填写',
        })


PACKAGE_STATUS_TRANSITIONS = {
    '待入库': {'检测中', '异常处理中'},
    '待检测': {'检测中', '异常处理中'},
    '检测中': {'待分拣', '已分拣', '异常处理中'},
    '待分拣': {'已分拣', '异常处理中'},
    '已分拣': {'待揽收', '运输中', '异常处理中'},
    '待揽收': {'已揽收', '运输中', '异常处理中'},
    '已揽收': {'运输中', '国际运输', '异常处理中'},
    '国际运输': {'运输中', '清关中', '异常处理中'},
    '运输中': {'清关中', '清关完成', '派送中', '已交付', '已签收', '异常处理中'},
    '清关中': {'清关完成', '派送中', '异常处理中'},
    '清关完成': {'运输中', '派送中', '异常处理中'},
    '派送中': {'已交付', '已签收', '异常处理中'},
    '异常处理中': {'待检测', '检测中', '待分拣', '已分拣', '运输中'},
    '已交付': set(),
    '已签收': set(),
}


def _package_size_summary(package):
    dimensions = (package.length_cm, package.width_cm, package.height_cm)
    summary = {
        'length_cm': package.length_cm,
        'width_cm': package.width_cm,
        'height_cm': package.height_cm,
        'size_class': package.ai_size_estimate or '',
        'size_source': '视觉估计' if package.ai_size_estimate else '待测量',
    }
    if any(value is None for value in dimensions):
        return summary
    try:
        summary['size_class'] = classify_dimensions(*dimensions, weight_kg=package.weight_kg)['size_estimate']
        summary['size_source'] = '实测规则'
    except ValueError:
        pass
    return summary


def _sync_inspection_dimensions_to_package(inspection, clear_incomplete=False):
    package = inspection.package
    if not package:
        return False
    fields = ('length_cm', 'width_cm', 'height_cm')
    dimensions = [getattr(inspection, field) for field in fields]
    complete = all(value is not None for value in dimensions)
    if not complete and not clear_incomplete:
        return False
    for field, value in zip(fields, dimensions):
        setattr(package, field, value)
    update_fields = list(fields)
    if inspection.weight_kg is not None:
        package.weight_kg = inspection.weight_kg
        update_fields.append('weight_kg')
    package.save(update_fields=update_fields)
    return complete


def _next_package_no(prefix):
    """Allocate the next visible package number without assuming IDs are gapless."""
    suffixes = []
    for existing_no in Package.objects.filter(no__startswith=prefix).values_list('no', flat=True):
        suffix = existing_no[len(prefix):]
        if suffix.isdigit():
            suffixes.append(int(suffix))
    sequence = max(suffixes, default=0) + 1
    candidate = f'{prefix}{sequence:03d}'
    while Package.objects.filter(no=candidate).exists():
        sequence += 1
        candidate = f'{prefix}{sequence:03d}'
    return candidate


def _transition_package_status(package, new_status, note='', actor=None, location=''):
    new_status = str(new_status or '').strip()
    with transaction.atomic():
        locked_package = Package.objects.select_for_update().get(pk=package.pk)
        allowed = PACKAGE_STATUS_TRANSITIONS.get(locked_package.status, set())
        if new_status not in allowed:
            options = '、'.join(sorted(allowed)) or '无（该包裹已结束流转）'
            raise ValueError(f'不能从“{locked_package.status}”流转到“{new_status}”。下一步可选：{options}。')
        previous = locked_package.status
        locked_package.status = new_status
        locked_package.save(update_fields=['status'])
        PackageStatusEvent.objects.create(
            package=locked_package,
            from_status=previous,
            to_status=new_status,
            location=str(location or '').strip()[:128],
            note=str(note or '').strip()[:240],
            changed_by=actor if getattr(actor, 'is_authenticated', False) else None,
        )
        package.status = new_status
    return package


class PackageListView(APIView):
    """包裹列表（分页/搜索/筛选），数据来自数据库"""

    def get(self, request):
        qs = Package.objects.filter(is_demo_extra=False, source_detection_links__isnull=True)
        search = (request.query_params.get('search') or '').strip()
        status_f = (request.query_params.get('status') or '').strip()
        category = (request.query_params.get('category') or '').strip()
        transport = (request.query_params.get('transport') or '').strip()
        region = (request.query_params.get('region') or '').strip()
        created_after = (request.query_params.get('created_after') or '').strip()
        created_on = (request.query_params.get('created_on') or '').strip()
        if search:
            search_query = (Q(no__icontains=search) | Q(source_record_code__icontains=search) |
                            Q(item__icontains=search) | Q(to_city__icontains=search) |
                            Q(detection_links__record_code__icontains=search))
            if getattr(request.user, 'is_authenticated', False):
                search_query |= Q(inspections__owner=request.user,
                                  inspections__record_code__icontains=search)
            qs = qs.filter(search_query).distinct()
        if status_f:
            qs = qs.filter(status=status_f)
        if category:
            qs = qs.filter(category=category)
        if transport:
            qs = qs.filter(transport=transport)
        if created_after:
            try:
                qs = qs.filter(created_at__gte=datetime.strptime(created_after, '%Y-%m-%d'))
            except ValueError:
                pass
        if created_on:
            try:
                qs = qs.filter(created_at__date=datetime.strptime(created_on, '%Y-%m-%d').date())
            except ValueError:
                pass
        if region:
            matching_ids = [pkg.id for pkg in qs.only('id', 'to_city') if _region_of(pkg.to_city) == region]
            qs = qs.filter(pk__in=matching_ids)

        try:
            page = max(1, int(request.query_params.get('page', 1)))
        except (TypeError, ValueError):
            page = 1
        try:
            page_size = max(1, min(100, int(request.query_params.get('page_size', 10))))
        except (TypeError, ValueError):
            page_size = 10

        total = qs.count()
        items = []
        for pkg in qs[(page - 1) * page_size:page * page_size]:
            inspection_qs = pkg.inspections.all()
            if getattr(request.user, 'is_authenticated', False):
                inspection_qs = inspection_qs.filter(owner=request.user)
            else:
                inspection_qs = inspection_qs.none()
            detection_codes = []
            if pkg.source_record_code:
                detection_codes.append(pkg.source_record_code)
            detection_codes.extend(pkg.detection_links.values_list('record_code', flat=True))
            detection_codes.extend(inspection_qs.order_by('-created_at').values_list('record_code', flat=True))
            detection_codes = list(dict.fromkeys(detection_codes))
            items.append({
                'id': pkg.no,
                'source_record_code': pkg.source_record_code or '',
                'detection_codes': detection_codes[:4],
                'item': pkg.item,
                'cat': pkg.category,
                'weight': '' if pkg.weight_kg is None else str(pkg.weight_kg),
                'from': pkg.from_city,
                'transport': pkg.transport or '未填写',
                'dest': pkg.to_city,
                'status': pkg.status,
                'time': pkg.created_at.strftime('%Y-%m-%d %H:%M'),
                'inspection_count': len(detection_codes),
                **_package_size_summary(pkg),
            })
        return Response({'total': total, 'page': page, 'page_size': page_size, 'items': items})

    def post(self, request):
        """新增包裹（真实落库）"""
        item = (request.data.get('item') or '').strip()
        if not item:
            return Response({'error': '请输入物品名称'}, status=status.HTTP_400_BAD_REQUEST)
        source_record_code = str(request.data.get('source_record_code') or '').strip() or None
        if source_record_code:
            existing = Package.objects.filter(source_record_code=source_record_code).first()
            if existing:
                return Response({'ok': True, 'created': False, 'id': existing.no,
                                 'source_record_code': existing.source_record_code})
        category = str(request.data.get('category') or '其他').strip()
        dest = str(request.data.get('dest') or '').strip()
        status_f = request.data.get('status', '待入库')
        initial_statuses = {'待入库', '待检测', '待分拣'}
        if status_f not in initial_statuses:
            return Response({'error': '新建包裹的初始状态只能是“待入库”“待检测”或“待分拣”。'}, status=status.HTTP_400_BAD_REQUEST)
        from_city = str(request.data.get('from_city') or '').strip()
        weight_raw = request.data.get('weight')
        if weight_raw in (None, ''):
            weight = None
        else:
            try:
                weight = float(weight_raw)
            except (TypeError, ValueError):
                return Response({'error': '重量必须是数字，或留空不填写。'}, status=status.HTTP_400_BAD_REQUEST)
            if not math.isfinite(weight) or not 0 < weight <= 1000:
                return Response({'error': '重量必须大于 0 且不超过 1000 kg。'}, status=status.HTTP_400_BAD_REQUEST)
        dimensions = {}
        for field in ('length_cm', 'width_cm', 'height_cm'):
            raw = request.data.get(field)
            if raw in (None, ''):
                dimensions[field] = None
                continue
            try:
                dimensions[field] = float(raw)
            except (TypeError, ValueError):
                return Response({'error': '长、宽、高必须是数字。'}, status=status.HTTP_400_BAD_REQUEST)
        if any(value is not None for value in dimensions.values()):
            if any(value is None for value in dimensions.values()):
                return Response({'error': '请同时填写完整的长、宽、高。'}, status=status.HTTP_400_BAD_REQUEST)
            try:
                classify_dimensions(dimensions['length_cm'], dimensions['width_cm'], dimensions['height_cm'],
                                    weight_kg=weight)
            except ValueError as exc:
                return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        now = datetime.now()
        prefix = f'CB{now.year}{now.month:02d}{now.day:02d}'
        no = _next_package_no(prefix)
        transport = str(request.data.get('transport') or '').strip()
        if transport and transport not in {'航空', '铁路', '海运', '公路', '陆运'}:
            return Response({'error': '运输方式请选择航空、铁路、海运或公路。'}, status=status.HTTP_400_BAD_REQUEST)
        if transport == '陆运':
            transport = '公路'
        package = Package.objects.create(
            source_record_code=source_record_code,
            no=no, item=item, category=category, weight_kg=weight,
            from_city=from_city, to_city=dest, transport=transport, status=status_f,
            **dimensions,
        )
        PackageStatusEvent.objects.create(
            package=package, from_status='', to_status=status_f,
            note='过带实测建档' if source_record_code else '包裹建档',
            changed_by=request.user if getattr(request.user, 'is_authenticated', False) else None,
        )
        return Response({'ok': True, 'id': no})


class PackageBulkActionView(APIView):
    """Apply a delete or a legal status transition to selected ledger rows."""
    permission_classes = [IsAuthenticated]

    def post(self, request):
        action = str(request.data.get('action') or '').strip()
        raw_ids = request.data.get('ids')
        if action not in {'delete', 'status'}:
            return Response({'error': '批量操作类型无效。'}, status=status.HTTP_400_BAD_REQUEST)
        if not isinstance(raw_ids, list) or not raw_ids or len(raw_ids) > 100:
            return Response({'error': '请勾选 1 到 100 个包裹。'}, status=status.HTTP_400_BAD_REQUEST)
        package_nos = list(dict.fromkeys(str(value).strip() for value in raw_ids if str(value).strip()))
        if not package_nos:
            return Response({'error': '请选择有效的包裹编号。'}, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            packages = list(Package.objects.select_for_update().filter(
                no__in=package_nos,
                is_demo_extra=False,
                source_detection_links__isnull=True,
            ).distinct())
            if len(packages) != len(package_nos):
                return Response({'error': '部分包裹已不存在或不可操作，请刷新列表后重试。'},
                                status=status.HTTP_409_CONFLICT)
            if action == 'delete':
                deleted_count = len(packages)
                for package in packages:
                    package.delete()
                return Response({'ok': True, 'deleted': deleted_count})

            to_status = str(request.data.get('to_status') or '').strip()
            if not to_status:
                return Response({'error': '请选择目标状态。'}, status=status.HTTP_400_BAD_REQUEST)
            invalid = []
            for package in packages:
                allowed = PACKAGE_STATUS_TRANSITIONS.get(package.status, set())
                if to_status not in allowed:
                    options = '、'.join(sorted(allowed)) or '无（该包裹已结束流转）'
                    invalid.append(f'{package.no}（当前{package.status}，可选：{options}）')
            if invalid:
                return Response({'error': f'所选包裹不能全部流转到“{to_status}”：' + '；'.join(invalid[:5])},
                                status=status.HTTP_400_BAD_REQUEST)

            for package in packages:
                previous = package.status
                package.status = to_status
                package.save(update_fields=['status'])
                PackageStatusEvent.objects.create(
                    package=package,
                    from_status=previous,
                    to_status=to_status,
                    note='包裹管理批量状态流转',
                    changed_by=request.user,
                )
        return Response({'ok': True, 'updated': len(packages), 'status': to_status})


class PackageDetailView(APIView):
    """单个包裹的编辑 / 删除"""
    permission_classes = [IsAuthenticated]

    def get(self, request, no):
        pkg = Package.objects.filter(no=no).first()
        if not pkg:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        inspections = pkg.inspections.filter(owner=request.user).select_related('owner').all()[:50]
        detection_links = pkg.detection_links.select_related('source_package').all()[:50]
        camera_detection_records = []
        if pkg.source_record_code:
            camera_detection_records.append({
                'record_code': pkg.source_record_code,
                'item': pkg.item,
                'package_no': pkg.no,
                **_package_size_summary(pkg),
            })
        camera_detection_records.extend({
            'record_code': link.record_code,
            'item': link.source_package.item,
            'package_no': link.source_package.no,
            **_package_size_summary(link.source_package),
        } for link in detection_links)
        status_history = pkg.status_history.select_related('changed_by').all()[:50]
        return Response({
            'package': {
                'id': pkg.no, 'item': pkg.item, 'category': pkg.category,
                'source_record_code': pkg.source_record_code or '',
                'weight_kg': pkg.weight_kg, 'from_city': pkg.from_city,
                'to_city': pkg.to_city, 'transport': pkg.transport,
                'status': pkg.status,
                'created_at': pkg.created_at.strftime('%Y-%m-%d %H:%M'),
                **_package_size_summary(pkg),
            },
            'inspections': [{
                'id': inspection.id,
                'record_code': inspection.record_code,
                'status': inspection.status,
                'source': inspection.source,
                'created_at': inspection.created_at.strftime('%Y-%m-%d %H:%M'),
                'image_url': request.build_absolute_uri(inspection.image.url) if inspection.image else '',
                'summary': (inspection.result or {}).get('summary', ''),
                'assessment': (inspection.result or {}).get('assessment', {}),
                'measurements': {
                    'length_cm': inspection.length_cm,
                    'width_cm': inspection.width_cm,
                    'height_cm': inspection.height_cm,
                    'weight_kg': inspection.weight_kg,
                },
            } for inspection in inspections],
            'camera_detection_records': camera_detection_records,
            'status_history': [{
                'from_status': event.from_status,
                'to_status': event.to_status,
                'location': event.location,
                'note': event.note,
                'changed_by': event.changed_by.username if event.changed_by else '系统',
                'created_at': event.created_at.strftime('%Y-%m-%d %H:%M'),
            } for event in status_history],
            'tracking_events': [{
                'id': event.id,
                'seq': event.seq,
                'time': event.time.strftime('%Y-%m-%d %H:%M'),
                'title': event.title,
                'location': event.location,
                'description': event.description,
                'transport': event.transport or '',
                'created_by': event.created_by.username if event.created_by else '人工记录',
            } for event in pkg.events.select_related('created_by').all()[:100]],
            'allowed_next_statuses': sorted(PACKAGE_STATUS_TRANSITIONS.get(pkg.status, set())),
        })

    def put(self, request, no):
        pkg = Package.objects.filter(no=no).first()
        if not pkg:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        if 'item' in request.data:
            pkg.item = request.data['item']
        if 'category' in request.data:
            pkg.category = request.data['category']
        if 'weight' in request.data:
            raw_weight = request.data['weight']
            if raw_weight in (None, ''):
                pkg.weight_kg = None
            else:
                try:
                    pkg.weight_kg = float(raw_weight)
                except (TypeError, ValueError):
                    return Response({'error': '重量必须是数字，或留空不填写。'}, status=status.HTTP_400_BAD_REQUEST)
                if not math.isfinite(pkg.weight_kg) or not 0 < pkg.weight_kg <= 1000:
                    return Response({'error': '重量必须大于 0 且不超过 1000 kg。'}, status=status.HTTP_400_BAD_REQUEST)
        dimensions = {
            'length_cm': pkg.length_cm,
            'width_cm': pkg.width_cm,
            'height_cm': pkg.height_cm,
        }
        for field in dimensions:
            if field not in request.data:
                continue
            raw_value = request.data[field]
            if raw_value in (None, ''):
                dimensions[field] = None
                continue
            try:
                dimensions[field] = float(raw_value)
            except (TypeError, ValueError):
                return Response({'error': '长、宽、高必须是数字，或全部留空。'}, status=status.HTTP_400_BAD_REQUEST)
        if any(value is not None for value in dimensions.values()):
            if any(value is None for value in dimensions.values()):
                return Response({'error': '请同时填写完整的长、宽、高。'}, status=status.HTTP_400_BAD_REQUEST)
            try:
                classify_dimensions(*[dimensions[field] for field in ('length_cm', 'width_cm', 'height_cm')],
                                    weight_kg=pkg.weight_kg)
            except ValueError as exc:
                return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        for field, value in dimensions.items():
            setattr(pkg, field, value)
        if 'from_city' in request.data:
            pkg.from_city = str(request.data['from_city'] or '').strip()
        if 'dest' in request.data:
            pkg.to_city = str(request.data['dest'] or '').strip()
        if 'transport' in request.data:
            transport = str(request.data['transport'] or '').strip()
            if transport and transport not in {'航空', '铁路', '海运', '公路', '陆运'}:
                return Response({'error': '运输方式请选择航空、铁路、海运或公路。'}, status=status.HTTP_400_BAD_REQUEST)
            pkg.transport = '公路' if transport == '陆运' else transport
        if 'status' in request.data:
            try:
                _transition_package_status(pkg, request.data['status'], request.data.get('status_note', ''), request.user,
                                           request.data.get('status_location', ''))
            except ValueError as exc:
                return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        pkg.save()
        return Response({'ok': True})

    def delete(self, request, no):
        pkg = Package.objects.filter(no=no).first()
        if not pkg:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        pkg.delete()
        return Response({'ok': True})


class PackageStatusTransitionView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, no):
        pkg = Package.objects.filter(no=no).first()
        if not pkg:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        try:
            _transition_package_status(pkg, request.data.get('to_status'), request.data.get('note', ''), request.user,
                                       request.data.get('location', ''))
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        return Response({'ok': True, 'status': pkg.status})


class PackageTrackingEventView(APIView):
    """Record an actual carrier or operator-reported logistics checkpoint."""
    permission_classes = [IsAuthenticated]

    def post(self, request, no):
        package = Package.objects.filter(no=no, is_demo_extra=False).first()
        if not package:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        title = str(request.data.get('title') or '').strip()
        location = str(request.data.get('location') or '').strip()
        description = str(request.data.get('description') or '').strip()
        transport = str(request.data.get('transport') or package.transport or '').strip()
        if not title or not location:
            return Response({'error': '请填写物流节点和中转城市/地点。'}, status=status.HTTP_400_BAD_REQUEST)
        if len(title) > 32 or len(location) > 128 or len(description) > 256:
            return Response({'error': '节点、地点或备注长度超出限制。'}, status=status.HTTP_400_BAD_REQUEST)
        if transport not in {'航空', '铁路', '海运', '公路', '陆运'}:
            return Response({'error': '请选择到达该节点所乘的运输方式。'}, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            locked_package = Package.objects.select_for_update().get(pk=package.pk)
            last_seq = locked_package.events.aggregate(last=Max('seq'))['last'] or 0
            event = TrackingEvent.objects.create(
                package=locked_package,
                seq=last_seq + 1,
                time=datetime.now(),
                title=title,
                location=location,
                description=description,
                transport='公路' if transport == '陆运' else transport,
                created_by=request.user,
            )
        return Response({
            'ok': True,
            'id': event.id,
            'title': event.title,
            'location': event.location,
            'time': event.time.strftime('%Y-%m-%d %H:%M'),
            'transport': event.transport,
        })


class PackageInspectionLinkView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, no):
        pkg = Package.objects.filter(no=no).first()
        if not pkg:
            return Response({'error': '包裹不存在'}, status=status.HTTP_404_NOT_FOUND)
        record_code = str(request.data.get('record_code') or '').strip()
        if not record_code:
            return Response({'error': '请输入检验记录编号。'}, status=status.HTTP_400_BAD_REQUEST)
        inspection = ImageInspection.objects.filter(owner=request.user, record_code=record_code).first()
        if inspection:
            if inspection.package_id and inspection.package_id != pkg.id:
                return Response({'error': f'该图片检测编号已关联包裹 {inspection.package.no}。'}, status=status.HTTP_409_CONFLICT)
            inspection.package = pkg
            inspection.save(update_fields=['package'])
            assessment = (inspection.result or {}).get('assessment', {})
            visual_estimate = str(assessment.get('size_estimate') or '').strip()
            visual_size_synced = visual_estimate in {'小件', '中件', '大件'}
            if visual_size_synced:
                pkg.ai_size_estimate = visual_estimate
                pkg.save(update_fields=['ai_size_estimate'])
            dimensions_synced = _sync_inspection_dimensions_to_package(inspection)
            return Response({'ok': True, 'record_code': inspection.record_code, 'package_no': pkg.no,
                             'record_type': 'image', 'dimensions_synced': dimensions_synced,
                             'visual_size_synced': visual_size_synced})

        source_package = Package.objects.filter(source_record_code=record_code).first()
        if not source_package:
            normalized_code = re.sub(r'[^A-Z0-9-]', '', record_code.upper()).strip('-')
            candidate_rows = []
            if normalized_code:
                candidates = Package.objects.exclude(source_record_code__isnull=True).filter(
                    Q(source_record_code__istartswith=normalized_code + '-') |
                    Q(source_record_code__icontains=normalized_code)
                ).distinct()[:10]
                candidate_rows = list(candidates)
            if len(candidate_rows) == 1:
                source_package = candidate_rows[0]
            elif len(candidate_rows) > 1:
                codes = '、'.join(row.source_record_code for row in candidate_rows)
                return Response({'error': f'该抓拍编号对应多个物体，请输入“单个物体分析”显示的完整编号：{codes}。'},
                                status=status.HTTP_400_BAD_REQUEST)
        if not source_package:
            return Response({'error': '找不到该包裹检测编号。请使用图片检测编号 PKG-… 或过带编号 CAM-…-01。'},
                            status=status.HTTP_404_NOT_FOUND)
        if source_package.id == pkg.id:
            return Response({'ok': True, 'record_code': record_code, 'package_no': pkg.no,
                             'record_type': 'conveyor', 'already_linked': True,
                             'dimensions_synced': False})
        existing_link = PackageDetectionLink.objects.filter(record_code=record_code).select_related('package').first()
        if existing_link:
            if existing_link.package_id == pkg.id:
                return Response({'ok': True, 'record_code': record_code, 'package_no': pkg.no,
                                 'record_type': 'conveyor', 'already_linked': True,
                                 'dimensions_synced': False})
            return Response({'error': f'该包裹检测编号已关联包裹 {existing_link.package.no}。'},
                            status=status.HTTP_409_CONFLICT)
        PackageDetectionLink.objects.create(package=pkg, source_package=source_package, record_code=record_code)
        dimensions_synced = False
        if (pkg.length_cm is None and pkg.width_cm is None and pkg.height_cm is None and
                source_package.length_cm is not None and source_package.width_cm is not None and
                source_package.height_cm is not None):
            pkg.length_cm = source_package.length_cm
            pkg.width_cm = source_package.width_cm
            pkg.height_cm = source_package.height_cm
            pkg.weight_kg = source_package.weight_kg
            dimensions_synced = True
            pkg.save(update_fields=['length_cm', 'width_cm', 'height_cm', 'weight_kg'])
        if not dimensions_synced and not pkg.ai_size_estimate and source_package.ai_size_estimate:
            pkg.ai_size_estimate = source_package.ai_size_estimate
            pkg.save(update_fields=['ai_size_estimate'])
        return Response({'ok': True, 'record_code': record_code, 'package_no': pkg.no,
                         'record_type': 'conveyor', 'dimensions_synced': dimensions_synced})


class StatsDashboardView(APIView):
    """仪表盘只统计业务台账与已完成的图片检测记录，不读取种子检测流水。"""

    def get(self, request):
        now = datetime.now()
        today = now.date()
        packages = Package.objects.filter(
            is_demo_extra=False,
            source_detection_links__isnull=True,
        )
        delivered_statuses = ['已签收', '已交付']
        transit_statuses = ['已揽收', '国际运输', '运输中', '清关中', '清关完成', '派送中']
        kpis = {
            'package_total': packages.count(),
            'created_today': packages.filter(created_at__date=today).count(),
            'in_transit': packages.filter(status__in=transit_statuses).count(),
            'delivered': packages.filter(status__in=delivered_statuses).count(),
        }

        inspections = list(ImageInspection.objects.filter(status='detected').order_by('-created_at'))
        days = [today - timedelta(days=i) for i in range(6, -1, -1)]
        daily_counts = {day: 0 for day in days}
        category_counts = {}
        for inspection in inspections:
            created_day = inspection.created_at.date()
            if created_day in daily_counts:
                daily_counts[created_day] += 1
            result_data = inspection.result or {}
            for detected_object in result_data.get('boxes') or []:
                if not isinstance(detected_object, dict):
                    continue
                label = str(detected_object.get('category') or detected_object.get('cls') or '').strip()
                if label and label not in {'未能确认', '未识别物品', '无法确认'}:
                    category_counts[label] = category_counts.get(label, 0) + 1

        recent_records = inspections[:6]
        recent = []
        feed = []
        for record in recent_records:
            result_data = record.result or {}
            assessment = result_data.get('assessment') or {}
            objects = [obj for obj in (result_data.get('boxes') or []) if isinstance(obj, dict)]
            first_object = objects[0] if objects else {}
            label = str(first_object.get('cls') or assessment.get('package_type') or '未识别目标').strip()
            confidence = str(first_object.get('confidence_level') or '—').strip()
            recent.append({
                'id': record.record_code,
                'cls': label,
                'conf': confidence,
                'time': record.created_at.strftime('%m-%d %H:%M'),
            })
            feed.append({
                'time': record.created_at.strftime('%H:%M'),
                'text': f'检测完成：{label}，识别到 {len(objects)} 个目标',
            })

        return Response({
            'kpis': kpis,
            'trend': {
                'labels': [day.strftime('%m/%d') for day in days],
                'data': [daily_counts[day] for day in days],
            },
            'type_dist': [
                {'label': label, 'value': value}
                for label, value in sorted(category_counts.items(), key=lambda item: (-item[1], item[0]))
            ],
            'recent': recent,
            'feed': feed,
        })


def _heatmap_14weeks():
    """近 14 周 × 7 天（周一~周日）的检测量矩阵，用于热力图"""
    now = datetime.now()
    monday = now.date() - timedelta(days=now.weekday())
    start = monday - timedelta(weeks=13)
    counts = {}
    records = ImageInspection.objects.filter(status='detected', created_at__date__gte=start).only('created_at')
    for record in records:
        d = record.created_at.date()
        counts[d] = counts.get(d, 0) + 1
    matrix = []
    for wd in range(7):  # 周一=0 ... 周日=6
        row = []
        for w in range(14):
            day = start + timedelta(days=w * 7 + wd)
            row.append(counts.get(day, 0))
        matrix.append(row)
    return matrix


# 目的地 -> 大区映射（用于分析页目的地饼图）
_DEST_REGIONS = [
    ('美国', '美国'), ('加拿大', '美国'), ('英国', '欧盟'), ('德国', '欧盟'),
    ('法国', '欧盟'), ('荷兰', '欧盟'), ('日本', '日韩'), ('韩国', '日韩'),
    ('新加坡', '东南亚'), ('马来西亚', '东南亚'), ('泰国', '东南亚'),
    ('中国', '中国'), ('北京', '中国'), ('深圳', '中国'),
    ('俄罗斯', '俄罗斯'), ('莫斯科', '俄罗斯'),
    ('澳大利亚', '其他'),
]


def _region_of(city):
    if not str(city or '').strip():
        return '未填写'
    for kw, region in _DEST_REGIONS:
        if kw in city:
            return region
    return '其他'


class StatsAnalyticsView(APIView):
    """分析页统计：按真实包裹台账、流转事件和检测记录聚合。"""

    def get(self, request):
        now = datetime.now()
        period = request.query_params.get('period', '12m')
        period_days = {'30d': 30, '90d': 90, '12m': 365}
        if period not in (*period_days, 'all'):
            period = '12m'
        start = now - timedelta(days=period_days[period]) if period in period_days else None

        base_packages = Package.objects.filter(is_demo_extra=False, source_detection_links__isnull=True)
        packages = base_packages
        if start:
            packages = packages.filter(created_at__gte=start)
        status_filter = (request.query_params.get('status') or '').strip()
        category_filter = (request.query_params.get('category') or '').strip()
        transport_filter = (request.query_params.get('transport') or '').strip()
        region_filter = (request.query_params.get('region') or '').strip()
        if status_filter:
            packages = packages.filter(status=status_filter)
        if category_filter:
            packages = packages.filter(category=category_filter)
        if transport_filter:
            packages = packages.filter(transport=transport_filter)

        package_rows = list(packages.order_by('-created_at'))
        if region_filter:
            package_rows = [pkg for pkg in package_rows if _region_of(pkg.to_city) == region_filter]
        package_ids = [pkg.id for pkg in package_rows]
        delivered_statuses = ['已签收', '已交付']
        transit_statuses = ['已揽收', '国际运输', '运输中', '清关中', '清关完成', '派送中']
        statuses = [pkg.status or '状态未知' for pkg in package_rows]
        total = len(package_rows)
        delivered = sum(value in delivered_statuses for value in statuses)
        in_transit = sum(value in transit_statuses for value in statuses)
        pending = sum(value not in delivered_statuses + transit_statuses for value in statuses)
        exception_count = statuses.count('异常处理中')

        # Monthly intake and status transitions follow the selected package cohort.
        months, in_data, out_data, exception_data = [], [], [], []
        first_month = start.replace(day=1) if start else min(
            (pkg.created_at.replace(day=1, hour=0, minute=0, second=0, microsecond=0) for pkg in package_rows),
            default=now.replace(day=1, hour=0, minute=0, second=0, microsecond=0),
        )
        # Keep long histories readable while retaining the selected period totals above.
        earliest_index = max(first_month.year * 12 + first_month.month - 1, now.year * 12 + now.month - 36)
        final_index = now.year * 12 + now.month - 1
        inbound_by_month = {}
        for pkg in package_rows:
            key = (pkg.created_at.year, pkg.created_at.month)
            inbound_by_month[key] = inbound_by_month.get(key, 0) + 1
        event_counts_by_month = {}
        movement_events = PackageStatusEvent.objects.filter(package_id__in=package_ids)
        if start:
            movement_events = movement_events.filter(created_at__gte=start)
        for row in movement_events.values('created_at__year', 'created_at__month', 'to_status').annotate(count=Count('id')):
            key = (row['created_at__year'], row['created_at__month'])
            counts = event_counts_by_month.setdefault(key, {'delivered': 0, 'exception': 0})
            if row['to_status'] in delivered_statuses:
                counts['delivered'] += row['count']
            if row['to_status'] == '异常处理中':
                counts['exception'] += row['count']
        month_indices = range(earliest_index, final_index + 1)
        for month_index in month_indices:
            m_start = datetime(month_index // 12, month_index % 12 + 1, 1)
            months.append(m_start.strftime('%Y年%m月'))
            key = (m_start.year, m_start.month)
            in_data.append(inbound_by_month.get(key, 0))
            event_counts = event_counts_by_month.get(key, {})
            out_data.append(event_counts.get('delivered', 0))
            exception_data.append(event_counts.get('exception', 0))

        # Use a finer real-data bucket for short windows so sparse monthly labels do not
        # compress a 30/90 day view. The existing `monthly` series remains unchanged for
        # consumers that still rely on it.
        if period in ('30d', '90d'):
            granularity = 'day' if period == '30d' else 'week'
            span_days = 30 if period == '30d' else 90
            bucket_days = 1 if period == '30d' else 7
            bucket_count = (span_days + bucket_days - 1) // bucket_days
            range_start = now.date() - timedelta(days=span_days)
            trend_labels = []
            trend_inbound = [0] * bucket_count
            trend_delivered = [0] * bucket_count
            trend_exception = [0] * bucket_count
            for index in range(bucket_count):
                bucket_start = range_start + timedelta(days=index * bucket_days)
                trend_labels.append(bucket_start.strftime('%m-%d'))
            for pkg in package_rows:
                days_from_start = (pkg.created_at.date() - range_start).days
                index = days_from_start // bucket_days
                if 0 <= index < bucket_count:
                    trend_inbound[index] += 1
            for event in movement_events.values('created_at', 'to_status'):
                days_from_start = (event['created_at'].date() - range_start).days
                index = days_from_start // bucket_days
                if 0 <= index < bucket_count:
                    if event['to_status'] in delivered_statuses:
                        trend_delivered[index] += 1
                    if event['to_status'] == '异常处理中':
                        trend_exception[index] += 1
        else:
            granularity = 'month'
            trend_labels = months
            trend_inbound = in_data
            trend_delivered = out_data
            trend_exception = exception_data

        def distribution(values):
            counts = {}
            for value in values:
                label = str(value or '未填写')
                counts[label] = counts.get(label, 0) + 1
            return [{'label': key, 'value': value} for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]

        cat_bar = distribution([pkg.category for pkg in package_rows])
        dest_pie = distribution([_region_of(pkg.to_city) for pkg in package_rows])
        transport_dist = distribution([pkg.transport or '未填写' for pkg in package_rows])
        status_dist = distribution(statuses)
        destination_city_dist = distribution([pkg.to_city for pkg in package_rows])[:8]

        # Confidence is qualitative in the vision response. Count those levels
        # directly instead of mapping them to synthetic numeric probabilities.
        buckets = ['低', '中', '高']
        hist_by_level = {level: 0 for level in buckets}
        detections = ImageInspection.objects.filter(status='detected')
        if start:
            detections = detections.filter(created_at__gte=start)
        for record in detections.only('result'):
            for detected_object in (record.result or {}).get('boxes') or []:
                if not isinstance(detected_object, dict):
                    continue
                level = str(detected_object.get('confidence_level') or '').strip()
                if level in hist_by_level:
                    hist_by_level[level] += 1
        hist = [hist_by_level[level] for level in buckets]

        preview = [{
            'no': pkg.no,
            'item': pkg.item,
            'category': pkg.category,
            'status': pkg.status or '状态未知',
            'from': pkg.from_city,
            'to': pkg.to_city,
            'transport': pkg.transport or '未填写',
            'created_at': pkg.created_at.strftime('%Y-%m-%d %H:%M'),
        } for pkg in package_rows[:12]]
        detection_count = detections.count()

        return Response({
            'updated_at': now.strftime('%Y-%m-%d %H:%M:%S'),
            'filters': {
                'period': period, 'status': status_filter, 'category': category_filter,
                'transport': transport_filter, 'region': region_filter,
                'start_date': start.strftime('%Y-%m-%d') if start else '',
            },
            'filter_options': {
                'statuses': sorted(set(base_packages.values_list('status', flat=True)) - {''}),
                'categories': sorted(set(base_packages.values_list('category', flat=True)) - {''}),
                'transports': sorted(set(base_packages.values_list('transport', flat=True)) - {''}),
                'regions': sorted({_region_of(city) for city in base_packages.values_list('to_city', flat=True) if city}),
            },
            'summary': {
                'total': total,
                'in_transit': in_transit,
                'pending': pending,
                'delivered': delivered,
                'exception': exception_count,
                'delivery_rate': round(delivered / total * 100, 1) if total else 0,
                'detection_records': detection_count,
            },
            'monthly': {'labels': months, 'inbound': in_data, 'delivered': out_data, 'exception': exception_data},
            'trend': {'granularity': granularity, 'labels': trend_labels, 'inbound': trend_inbound,
                      'delivered': trend_delivered, 'exception': trend_exception},
            'category_bar': cat_bar,
            'dest_pie': dest_pie,
            'transport_dist': transport_dist,
            'status_dist': status_dist,
            'destination_city_dist': destination_city_dist,
            'conf_hist': {'labels': buckets, 'data': hist},
            'heatmap': _heatmap_14weeks(),
            'packages': preview,
        })


def _knowledge_city(value):
    """Normalize a recorded location label without inventing a city."""
    city = str(value or '').strip()
    city = re.sub(r'^(?:到达中转站|到达|途经|货物中转|中转站|中转|地点)\s*[·:：-]\s*', '', city)
    return city.strip()


def _knowledge_place_is_real(value):
    return bool(value and not re.match(
        r'^(?:待|未知|未填写|未录入|暂无|未分配|待分配|unassigned|pending|n/?a)',
        str(value).strip(), re.I,
    ))


class KnowledgeGraphView(APIView):
    """Build a city and transport network only from operational ledger records."""
    permission_classes = [IsAuthenticated]

    def get(self, request):
        packages = Package.objects.filter(
            is_demo_extra=False,
            source_detection_links__isnull=True,
        ).prefetch_related('events', 'status_history')

        node_rows = {}
        edge_rows = {}
        mapped_package_nos = set()
        transport_modes = set()
        mode_packages = {}
        mode_edges = {}
        package_rows = {}

        def ensure_node(name):
            if name not in node_rows:
                node_rows[name] = {
                    'id': name, 'name': name, 'roles': set(), 'package_nos': set(),
                    'statuses': {}, 'latest_time': '', 'latest_value': None,
                    'packages': {},
                }
            return node_rows[name]

        for package in packages:
            origin = _knowledge_city(package.from_city)
            destination = _knowledge_city(package.to_city)
            stops = []
            for event in package.events.all():
                city = _knowledge_city(event.location)
                if _knowledge_place_is_real(city):
                    stops.append({
                        'city': city, 'time': event.time, 'transport': event.transport,
                        'title': event.title or '物流节点',
                    })
            for event in package.status_history.all():
                city = _knowledge_city(event.location)
                if _knowledge_place_is_real(city):
                    stops.append({
                        'city': city, 'time': event.created_at, 'transport': '',
                        'title': event.to_status or '状态更新',
                    })
            stops.sort(key=lambda item: item['time'])

            sequence = []
            if _knowledge_place_is_real(origin):
                sequence.append({'city': origin, 'role': '始发地', 'transport': ''})
            for stop in stops:
                if sequence and sequence[-1]['city'] == stop['city']:
                    sequence[-1]['time'] = stop['time']
                    sequence[-1]['title'] = stop['title']
                    if stop['transport']:
                        sequence[-1]['transport'] = stop['transport']
                    continue
                sequence.append({**stop, 'role': '中转城市'})
            if _knowledge_place_is_real(destination):
                if sequence and sequence[-1]['city'] == destination:
                    sequence[-1]['role'] = '目的地'
                else:
                    sequence.append({
                        'city': destination, 'role': '目的地',
                        'transport': package.transport or '',
                    })

            # Keep graph edges directional and attach each leg's recorded transport.
            for index, current in enumerate(sequence):
                node = ensure_node(current['city'])
                node['roles'].add(current.get('role') or '中转城市')
                node['package_nos'].add(package.no)
                node['statuses'][package.no] = package.status or '未知状态'
                stamp = current.get('time')
                if stamp and (node['latest_value'] is None or stamp > node['latest_value']):
                    node['latest_value'] = stamp
                    node['latest_time'] = stamp.strftime('%Y-%m-%d %H:%M')
                previous_node_package = node['packages'].get(package.no)
                previous_node_time = previous_node_package.get('_time') if previous_node_package else None
                if previous_node_package is None or (stamp and (previous_node_time is None or stamp > previous_node_time)):
                    node['packages'][package.no] = {
                        'no': package.no, 'item': package.item, 'status': package.status,
                        'from': origin, 'to': destination,
                        'latest_time': stamp.strftime('%Y-%m-%d %H:%M') if stamp else '',
                        'location': current['city'], '_time': stamp,
                    }
                if index + 1 >= len(sequence):
                    continue

                following = sequence[index + 1]
                if current['city'] == following['city']:
                    continue
                # TrackingEvent.transport records the mode arriving at its stop.
                transport = following.get('transport') or package.transport or '未记录'
                transport = '公路' if transport == '陆运' else transport
                transport_modes.add(transport)
                edge_key = (current['city'], following['city'], transport)
                mode_packages.setdefault(transport, set()).add(package.no)
                mode_edges.setdefault(transport, set()).add(edge_key)
                edge = edge_rows.setdefault(edge_key, {'packages': {}})
                latest_stamp = following.get('time')
                previous = edge['packages'].get(package.no)
                detail = {
                    'no': package.no, 'item': package.item, 'status': package.status,
                    'from': origin, 'to': destination, 'transport': transport,
                    'latest_time': latest_stamp.strftime('%Y-%m-%d %H:%M') if latest_stamp else '',
                    'location': following['city'],
                }
                if previous is None or (latest_stamp and latest_stamp > (previous.get('_time') or datetime.min)):
                    edge['packages'][package.no] = {**detail, '_time': latest_stamp}
                mapped_package_nos.add(package.no)
                previous_package = package_rows.get(package.no)
                previous_package_time = previous_package.get('_time') if previous_package else None
                if previous_package is None or (latest_stamp and (previous_package_time is None or latest_stamp > previous_package_time)):
                    package_rows[package.no] = {**detail, '_time': latest_stamp}

        nodes = []
        for node in node_rows.values():
            packages_for_node = sorted(
                node['packages'].values(), key=lambda row: row.get('_time') or datetime.min, reverse=True,
            )
            for package_row in packages_for_node:
                package_row.pop('_time', None)
            node['packages'] = packages_for_node[:20]
            node['package_count'] = len(node['package_nos'])
            node['status_counts'] = [
                {'status': status_name, 'count': sum(1 for value in node['statuses'].values() if value == status_name)}
                for status_name in sorted(set(node['statuses'].values()))
            ]
            node['status_counts'].sort(key=lambda row: (-row['count'], row['status']))
            node['roles'] = sorted(node['roles'])
            node.pop('package_nos', None)
            node.pop('statuses', None)
            node.pop('latest_value', None)
            nodes.append(node)

        links = []
        for index, ((source, target, transport), row) in enumerate(edge_rows.items()):
            packages_for_edge = sorted(
                row['packages'].values(),
                key=lambda item: item.get('_time') or datetime.min,
                reverse=True,
            )
            latest_time = packages_for_edge[0].get('_time') if packages_for_edge else None
            for package_row in packages_for_edge:
                package_row.pop('_time', None)
            links.append({
                'id': f'{index}:{source}:{target}:{transport}',
                'source': source, 'target': target, 'transport': transport,
                'package_count': len(row['packages']), 'value': len(row['packages']),
                'latest_time': latest_time.strftime('%Y-%m-%d %H:%M') if latest_time else '',
                'packages': packages_for_edge[:20],
            })

        recent_packages = sorted(
            package_rows.values(), key=lambda row: row.get('_time') or datetime.min, reverse=True,
        )
        for package_row in recent_packages:
            package_row.pop('_time', None)
        transport_rows = [
            {
                'mode': mode,
                'package_count': len(mode_packages.get(mode, set())),
                'connection_count': len(mode_edges.get(mode, set())),
            }
            for mode in sorted(transport_modes)
        ]

        return Response({
            'summary': {
                'city_count': len(nodes), 'connection_count': len(links),
                'package_count': len(mapped_package_nos),
                'ledger_count': packages.count(), 'transport_count': len(transport_modes),
            },
            'nodes': nodes,
            'links': links,
            'packages': recent_packages[:100],
            'transport_modes': transport_rows,
            'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'source_note': '城市、路线、运输方式和包裹均来自真实台账与流转记录；路线为城市级记录，不代表 GPS 实时位置。',
        })


# ============ 认证（Django session，密码哈希存储） ============

class AuthRegisterView(APIView):
    def post(self, request):
        u = (request.data.get('username') or '').strip()
        email = (request.data.get('email') or '').strip()
        pwd = request.data.get('password') or ''
        if not u or not pwd:
            return Response({'error': '请填写用户名和密码'}, status=status.HTTP_400_BAD_REQUEST)
        if len(pwd) < 6:
            return Response({'error': '密码至少 6 位'}, status=status.HTTP_400_BAD_REQUEST)
        if User.objects.filter(username=u).exists():
            return Response({'error': '用户名已存在'}, status=status.HTTP_400_BAD_REQUEST)
        User.objects.create_user(username=u, email=email, password=pwd)
        return Response({'ok': True, 'username': u})


class AuthLoginView(APIView):
    def post(self, request):
        u = (request.data.get('username') or '').strip()
        pwd = request.data.get('password') or ''
        user = authenticate(request, username=u, password=pwd)
        if user is None and '@' in u:
            # 允许用邮箱登录
            by_email = User.objects.filter(email=u).first()
            if by_email:
                user = authenticate(request, username=by_email.username, password=pwd)
        if user is None:
            return Response({'error': '用户名或密码错误'}, status=status.HTTP_400_BAD_REQUEST)
        login(request, user)
        return Response({'ok': True, 'username': user.username, 'email': user.email})


class AuthLogoutView(APIView):
    def post(self, request):
        logout(request)
        return Response({'ok': True})


class AuthMeView(APIView):
    def get(self, request):
        if request.user.is_authenticated:
            return Response({'username': request.user.username, 'email': request.user.email})
        return Response({'username': None}, status=status.HTTP_401_UNAUTHORIZED)

    def put(self, request):
        if not request.user.is_authenticated:
            return Response({'error': '请先登录'}, status=status.HTTP_401_UNAUTHORIZED)
        username = (request.data.get('username') or '').strip()
        email = (request.data.get('email') or '').strip()
        if not username:
            return Response({'error': '用户名不能为空'}, status=status.HTTP_400_BAD_REQUEST)
        if User.objects.exclude(pk=request.user.pk).filter(username=username).exists():
            return Response({'error': '用户名已被使用'}, status=status.HTTP_400_BAD_REQUEST)
        if email and '@' not in email:
            return Response({'error': '请输入有效邮箱地址'}, status=status.HTTP_400_BAD_REQUEST)
        request.user.username = username
        request.user.email = email
        request.user.save(update_fields=['username', 'email'])
        return Response({'ok': True, 'username': username, 'email': email})
