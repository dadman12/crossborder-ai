# 跨境智验 · 融合视觉大模型与尺寸规则引擎的包裹智能验视与分拣系统

> 演示路线 · 图像辅助 → 实测分级 → 轨迹回看。无需外部密钥即可查看本地台账。

**独立开发** · Python · Django REST Framework · SQLite · OpenCV · YOLOv8

仓库收到一张纸箱照片时，可以看到包装是否凹陷，却很难凭照片算出边长。跨境智验保留图像分析给出的建议，由操作员复核并录入实际尺寸，最终按可解释的规则分级。工作人员可以通过包裹编号回看验视、状态变更和物流事件。

[业务流程](#业务流程) · [尺寸分级](#尺寸分级) · [本地启动](#本地启动) · [接口速查](#接口速查)

## 业务流程

![台账登记、图像采集、智能辅助、人工复核、实测分级、规则判定和状态追踪](docs/workflow.png)

**建议先看一次从收件到追踪的过程。** 登录后进入包裹台账，选择一条演示记录，查看状态和轨迹。随后用模拟面单创建验视记录，核对图像建议，录入三边与重量，观察分级理由。最后在包裹详情里查看关联记录。使用外部视觉分析前请先完成下方服务配置。

| 环节 | 输入与输出 | 实现位置 |
| --- | --- | --- |
| 图像验视 | 提取外观特征和可疑异常，缺少尺度时允许返回无法判断 | [视觉服务](api/services/ai_detector.py) |
| 面单辅助 | 从图片中提取文字，交给人工核对 | [OCR 服务](api/services/ocr_engine.py) |
| 实测分拣 | 输入厘米和千克，输出分级、触发依据与承运限制提示 | [规则引擎](api/services/parcel_rules.py) |
| 台账追踪 | 关联包裹、检测记录、状态历史与轨迹节点 | [数据模型](api/models.py) |

## 尺寸分级

![三边排序和大中小件判定逻辑](docs/rules.png)

输入三边后先校验数值，再从大到小排序。重量可选。按下表从上往下匹配，每行满足任一条件即可。阈值采用严格大于，正好等于边界时继续判断其他条件。

| 顺序 | 最长边 | 三边和 | 重量 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 1 | > 60 cm | > 120 cm | > 20 kg | 大件 |
| 2 | > 40 cm | > 60 cm | > 10 kg | 中件 |
| 3 | 其余 | 其余 | 其余 | 小件 |

**三个可手算的例子** · [查看逐步复核操作](api/README.md)

| 三边（厘米） | 重量 | 分级 | 原因 |
| --- | ---: | --- | --- |
| 30 × 20 × 10 | 2 kg | 小件 | 三边和刚好 60 cm |
| 20 × 45 × 25 | 3 kg | 中件 | 排序后最长边为 45 cm，三边和为 90 cm |
| 30 × 20 × 10 | 21 kg | 大件 | 单独由重量触发 |

分拣等级用于仓内分类，承运限制另行提示。实际发货仍需核对具体渠道政策。

## 图像分析如何复核

| 结果 | 判断依据 | 在演示中如何解释 |
| --- | --- | --- |
| 外观建议 | [视觉模型](api/services/ai_detector.py)根据可见包装、破损和参照物给出建议 | 缺少比例尺时不推算实际厘米数 |
| 模型热图 | [Grad-CAM](api/services/detector.py)对模型输出反向传播，提取目标层响应 | 仅当接口返回 fallback=false 时按模型热图解读 |
| 图像梯度热区 | [梯度分析](api/services/image_analysis.py)提取图像变化强的区域 | fallback=true 时仅反映图像边缘与纹理，不代表模型关注点 |
| 实测分级 | 人工输入三边和可选重量，经后端规则校验 | 可用上面的边界样例复算 |

### 复核路径

```mermaid
flowchart LR
 A[同一张模拟面单] --> B[视觉建议]
 A --> C[人工测量]
 B --> D[检查异常与依据]
 C --> E[尺寸规则分级]
 D --> F[验视记录]
 E --> F
 F --> G[关联包裹]
```

## 架构与数据关系

```mermaid
flowchart TD
 A[桌面浏览器] --> B[Django REST API]
 M[手机取景页] --> B
 B --> C[视觉分析与 OCR]
 B --> D[实测尺寸与规则]
 C --> E[验视记录]
 D --> E
 E --> F[包裹台账]
 F --> G[状态变更历史]
 F --> H[物流轨迹事件]
```

[前端页面](templates/frontend/index.html)通过 [API 路由](api/urls.py)调用[视图层](api/views.py)。模型中将包裹业务状态与运输轨迹拆开记录，分别由 `PackageStatusEvent` 和 `TrackingEvent` 保存。地图中的起讫城市用于展示路线，不能作为实时定位数据。

## 本地启动

在 Windows PowerShell 中进入解压后的仓库根目录，使用 Python 3.11。首次安装依赖需联网。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path static,media
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py seed_data
.\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

打开 [本地首页](http://127.0.0.1:8000/)，按页面提示注册本地账号并登录。[演示数据命令](api/management/commands/seed_data.py)用于生成包裹和轨迹。原始数据库、真实面单、上传目录与模型权重均未随包分发。

### 可选能力

| 能力 | 配置方法 |
| --- | --- |
| 外部视觉模型 | 启动前在服务端设置 `OPENAI_BASE_URL`、`OPENAI_VISION_MODEL`、`OPENAI_API_KEY`，选择支持图像输入与 Responses 接口的服务。基础地址需含版本路径，程序追加 `/responses` |
| 本地检测 | 安装 [requirements.txt](requirements.txt) 中的 Ultralytics，按[检测器](api/services/detector.py)的配置准备权重 |
| OCR | 按依赖文件的可选说明安装 PaddleOCR 与匹配的 PaddlePaddle |
| 地图 | 设置 `MAPBOX_PUBLIC_TOKEN` 并允许本地域名 |

外部视觉服务会接收图片。演示时使用虚构面单，密钥只保存在本地环境中。修改变量后重启 Django。

## 接口速查

| 请求 | 用途 |
| --- | --- |
| `POST /api/gradcam/` | 查看热图及降级标志 |
| `GET /api/health/` | 查看服务状态 |
| `POST /api/inspections/upload/` | 上传验视图片 |
| `PATCH /api/inspections/{id}/measurements/` | 补录实测值 |
| `POST /api/inspections/{id}/package/` | 从验视记录创建包裹 |
| `POST /api/packages/{no}/transition/` | 更新包裹状态 |
| `POST /api/packages/{no}/events/` | 新增物流事件 |

**排查提示** 出现数据库表缺失时，确认当前虚拟环境已执行迁移。接口返回 403 时，检查登录会话和 CSRF 请求头。只有地图空白时，先检查公开令牌及域名限制，无需重建数据库。
