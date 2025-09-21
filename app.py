# -*- coding: utf-8 -*-
import json
from flask import Flask, request, render_template, Response, send_from_directory, jsonify
from flask_cors import CORS
from openai import OpenAI
import os
from Config import DATASET_CONFIG, MODEL_CONFIG

try:
    import cv2
    import numpy as np
    from ultralytics import YOLO
    print("成功导入cv2模块")
    ML_AVAILABLE = True
except ImportError as e:
    ML_AVAILABLE = False
    print(f"导入cv2模块失败: {str(e)}")
    print("请使用pip install opencv-python安装cv2模块")
import base64
import io

try:
    from PIL import Image
    print("成功导入PIL模块")
    PIL_AVAILABLE = True
except ImportError as e:
    PIL_AVAILABLE = False
    print(f"导入PIL模块失败: {str(e)}")
    print("请使用pip install pillow安装PIL模块")
import os
import csv
import time

# 配置Flask应用，指定静态文件夹路径
template_dir = os.path.abspath('.')
static_dir = os.path.abspath('.')
app = Flask(__name__, 
            template_folder=template_dir, 
            static_folder=static_dir,
            static_url_path='')
# 配置跨域，允许所有来源访问
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST"], "allow_headers": ["*"], "expose_headers": ["*"], "supports_credentials": True}})

# 初始化 OpenAI 客户端（阿里云 DashScope）
client = OpenAI(
    api_key="sk-e36642139ac240588e14efdd8e0352ba",  # 替换为你的实际 Key
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 加载模型（可选）
model = None
if ML_AVAILABLE:
    try:
        model_path = 'models/Common-Weed-and-Crop.pt'
        model = YOLO(model_path, task='detect')
    except Exception:
        ML_AVAILABLE = False
        print("警告：无法加载模型，请确保模型文件正确放置在models目录下")

# 添加ping端点，用于前端检测服务可用性
@app.route('/api/ping', methods=['GET'])
def ping():
    return json.dumps({'status': 'success', 'message': '服务器运行正常'}), 200, {'Content-Type': 'application/json'}

# 类别名称映射
names = {0: 'bluegrass', 1: "chenopodium_album", 2: "cirsium_setosum", 3: "corn", 4: "sedge", 5: "cotton",
         6: "nightshade", 7: "tomato", 8: "velvet", 9: "lettuce", 10: "radish"}
CH_names = ['蓝草', '藜麦', '菊苣', '玉米', '莎草', '棉花', '茄', '番茄', '天鹅绒', '生菜', '萝卜']


def base64_to_cv2(base64_string):
    """将base64字符串转换为OpenCV图像"""
    # 移除data:image/jpeg;base64,前缀
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]

    # 解码base64
    image_data = base64.b64decode(base64_string)

    # 转换为PIL图像
    if not PIL_AVAILABLE:
        raise RuntimeError('PIL not available')
    pil_image = Image.open(io.BytesIO(image_data))

    # 转换为OpenCV格式
    cv2_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    return cv2_image


def cv2_to_base64(cv2_image):
    """将OpenCV图像转换为base64字符串"""
    # 转换为RGB
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)

    # 转换为PIL图像
    if not PIL_AVAILABLE:
        raise RuntimeError('PIL not available')
    pil_image = Image.fromarray(rgb_image)

    # 转换为base64
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG')
    img_str = base64.b64encode(buffer.getvalue()).decode()

    return img_str


@app.route('/')
def index():
    # 直接返回静态文件路径，避免模板渲染错误
    return app.send_static_file('index.html')

# 或者如果index.html不在static目录下，可以使用以下方式
@app.route('/index.html')
def index_html():
    return send_from_directory('.', 'index.html')


# ================== 农作物分布大屏 本地数据接口 ==================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def _safe_float(val, default=0.0):
    try:
        if val is None or val == '':
            return default
        return float(val)
    except Exception:
        return default


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _load_csv(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


@app.route('/api/area')
def api_area():
    """区域作物面积/趋势接口
    请求参数：
      - adcode（默认100000 中国）
      - mode=trend 时，返回按 period 聚合的时间序列
    数据源优先级：data/area.json > data/area.csv > 内置示例
    """
    adcode = request.args.get('adcode', '100000')
    mode = request.args.get('mode')
    items = []
    json_path = os.path.join(DATA_DIR, 'area.json')
    csv_path = os.path.join(DATA_DIR, 'area.csv')

    if mode == 'trend':
        # 趋势：优先 CSV（适合包含 period 列的明细），其次 JSON（需要自定义结构）
        trend = []
        if os.path.exists(csv_path):
            try:
                rows = _load_csv(csv_path)
                # period 聚合
                agg = {}
                for r in rows:
                    if r.get('adcode') and r.get('adcode') != adcode:
                        continue
                    period = r.get('period') or 'unknown'
                    w = _safe_float(r.get('wheat'))
                    ri = _safe_float(r.get('rice'))
                    c = _safe_float(r.get('corn'))
                    if period not in agg:
                        agg[period] = {'wheat': 0.0, 'rice': 0.0, 'corn': 0.0}
                    agg[period]['wheat'] += w
                    agg[period]['rice'] += ri
                    agg[period]['corn'] += c
                # 排序 period
                for period in sorted(agg.keys()):
                    d = agg[period]
                    trend.append({
                        'period': period,
                        'wheat': round(d['wheat'], 4),
                        'rice': round(d['rice'], 4),
                        'corn': round(d['corn'], 4),
                        'total': round(d['wheat'] + d['rice'] + d['corn'], 4)
                    })
                result = {'adcode': int(adcode), 'trend': trend}
                return Response(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    content_type='application/json; charset=utf-8'
                )
            except Exception:
                pass
        # JSON 或内置示例：返回简单三段趋势
        trend = [
            {'period': '2023', 'wheat': 3000, 'rice': 2800, 'corn': 2900, 'total': 8700},
            {'period': '2024', 'wheat': 3150, 'rice': 2950, 'corn': 3000, 'total': 9100},
            {'period': '2025', 'wheat': 3280, 'rice': 3050, 'corn': 3120, 'total': 9450}
        ]
        result = {'adcode': int(adcode), 'trend': trend}
        return Response(
            json.dumps(result, ensure_ascii=False, indent=2),
            content_type='application/json; charset=utf-8'
        )

    if os.path.exists(json_path):
        try:
            data = _load_json(json_path)
            # 若顶层是多adcode映射，取对应；若是直接items数组，则直接用
            if isinstance(data, dict) and 'items' in data:
                items = data.get('items', [])
            elif isinstance(data, dict) and adcode in data:
                items = data.get(adcode, [])
            elif isinstance(data, list):
                items = data
        except Exception:
            items = []
    elif os.path.exists(csv_path):
        try:
            rows = _load_csv(csv_path)
            for r in rows:
                if r.get('adcode') and r.get('adcode') != adcode:
                    continue
                items.append({
                    'name': r.get('name') or r.get('region_name') or '',
                    'adcode': int(r.get('child_adcode') or r.get('adcode') or 0),
                    'wheat': _safe_float(r.get('wheat')),
                    'rice': _safe_float(r.get('rice')),
                    'corn': _safe_float(r.get('corn')),
                    'yoy': {
                        'wheat': _safe_float(r.get('yoy_wheat'), None),
                        'rice': _safe_float(r.get('yoy_rice'), None),
                        'corn': _safe_float(r.get('yoy_corn'), None),
                    }
                })
        except Exception:
            items = []
    if not items:
        # 内置省级示例
        items = [
            {'name': '河南省', 'adcode': 410000, 'wheat': 520, 'rice': 80, 'corn': 260},
            {'name': '黑龙江省', 'adcode': 230000, 'wheat': 60, 'rice': 420, 'corn': 180},
            {'name': '山东省', 'adcode': 370000, 'wheat': 430, 'rice': 120, 'corn': 300},
            {'name': '四川省', 'adcode': 510000, 'wheat': 150, 'rice': 360, 'corn': 140},
            {'name': '安徽省', 'adcode': 340000, 'wheat': 300, 'rice': 220, 'corn': 160},
            {'name': '湖南省', 'adcode': 430000, 'wheat': 80, 'rice': 410, 'corn': 120},
            {'name': '江西省', 'adcode': 360000, 'wheat': 50, 'rice': 360, 'corn': 90},
            {'name': '广西壮族自治区', 'adcode': 450000, 'wheat': 20, 'rice': 240, 'corn': 100},
            {'name': '河北省', 'adcode': 130000, 'wheat': 310, 'rice': 60, 'corn': 280},
            {'name': '吉林省', 'adcode': 220000, 'wheat': 40, 'rice': 180, 'corn': 360}
        ]

    result = {'adcode': int(adcode), 'items': items}
    return Response(
        json.dumps(result, ensure_ascii=False, indent=2),
        content_type='application/json; charset=utf-8'
    )


@app.route('/api/top5')
def api_top5():
    """TOP5 种植点接口
    请求参数：adcode（必传，省/市/县），可选 crop（按作物过滤）
    数据源优先级：data/top5.json > data/top5.csv > 内置示例
    CSV 推荐列：adcode,region_name,crop,point_name,lon,lat,area,yoy,rank,period
    """
    adcode = request.args.get('adcode', '100000')
    crop_filter = request.args.get('crop')
    items = []
    json_path = os.path.join(DATA_DIR, 'top5.json')
    csv_path = os.path.join(DATA_DIR, 'top5.csv')

    if os.path.exists(json_path):
        try:
            data = _load_json(json_path)
            arr = []
            if isinstance(data, dict) and 'items' in data:
                arr = data.get('items', [])
            elif isinstance(data, dict) and adcode in data:
                arr = data.get(adcode, [])
            elif isinstance(data, list):
                arr = data
            for p in arr:
                if crop_filter and p.get('crop') != crop_filter:
                    continue
                items.append(p)
        except Exception:
            items = []
    elif os.path.exists(csv_path):
        try:
            rows = _load_csv(csv_path)
            for r in rows:
                # 兼容两种列命名：
                # 1) 统一列：adcode,region_name,point_name
                # 2) 提供样例：province_adcode,province_name,county_name,county_adcode
                row_province = r.get('province_adcode') or r.get('adcode')
                row_county = r.get('county_adcode')
                # 优先按 province_adcode 匹配，若没有则按 adcode 匹配
                if row_province and row_province != adcode:
                    continue
                if crop_filter and r.get('crop') != crop_filter:
                    continue
                name = r.get('point_name') or r.get('county_name') or r.get('name') or ''
                items.append({
                    'name': name,
                    'lon': _safe_float(r.get('lon')),
                    'lat': _safe_float(r.get('lat')),
                    'crop': r.get('crop') or '',
                    'area': _safe_float(r.get('area')),
                    'yoy': r.get('yoy') or None,
                    'rank': int(_safe_float(r.get('rank'), 0)) or None,
                    'period': r.get('period') or None,
                    'county_adcode': row_county
                })
        except Exception:
            items = []
    if not items:
        items = [
            {'name': '示例县A', 'lon': 113.6, 'lat': 34.8, 'crop': '小麦', 'area': 120, 'yoy': '+5.2%'},
            {'name': '示例县B', 'lon': 117.0, 'lat': 36.6, 'crop': '玉米', 'area': 98, 'yoy': '+3.1%'},
            {'name': '示例县C', 'lon': 104.1, 'lat': 30.7, 'crop': '水稻', 'area': 140, 'yoy': '+2.4%'},
            {'name': '示例县D', 'lon': 112.9, 'lat': 28.2, 'crop': '水稻', 'area': 132, 'yoy': '+4.0%'},
            {'name': '示例县E', 'lon': 115.8, 'lat': 33.9, 'crop': '小麦', 'area': 110, 'yoy': '+1.8%'}
        ]

    result = {'adcode': int(adcode), 'items': items}
    return Response(
        json.dumps(result, ensure_ascii=False, indent=2),
        content_type='application/json; charset=utf-8'
    )


@app.route('/api/alerts')
def api_alerts():
    """预警中心接口
    数据源优先级：data/alerts.json > data/alerts.csv > 内置示例
    CSV 推荐列：type,text,suggest
    """
    items = []
    json_path = os.path.join(DATA_DIR, 'alerts.json')
    csv_path = os.path.join(DATA_DIR, 'alerts.csv')

    if os.path.exists(json_path):
        try:
            data = _load_json(json_path)
            if isinstance(data, dict) and 'items' in data:
                items = data.get('items', [])
            elif isinstance(data, list):
                items = data
        except Exception:
            items = []
    elif os.path.exists(csv_path):
        try:
            rows = _load_csv(csv_path)
            for r in rows:
                items.append({
                    'type': r.get('type') or '',
                    'text': r.get('text') or '',
                    'suggest': r.get('suggest') or ''
                })
        except Exception:
            items = []
    if not items:
        items = [
            {'type': '病虫害', 'text': '某县水稻区稻飞虱预警', 'suggest': '推荐使用A药剂，每亩XX克'},
            {'type': '气象', 'text': '未来3天暴雨，低洼玉米区需排水', 'suggest': '提前清沟排涝，关注倒伏'},
            {'type': '面积波动', 'text': '某乡镇棉花面积同比-20%，建议核查', 'suggest': '现场核验，查找原因'}
        ]

    result = {'items': items}
    return Response(
        json.dumps(result, ensure_ascii=False, indent=2),
        content_type='application/json; charset=utf-8'
    )


@app.route('/api/points')
def api_points():
    """乡镇/村点位散点热力数据
    CSV 推荐列：adcode,lon,lat,crop,area,weight,period
    返回：{ items:[{lon,lat,crop,area,weight}...] }
    """
    items = []
    json_path = os.path.join(DATA_DIR, 'points.json')
    csv_path = os.path.join(DATA_DIR, 'points.csv')
    adcode = request.args.get('adcode')
    crop_filter = request.args.get('crop')

    if os.path.exists(json_path):
        try:
            data = _load_json(json_path)
            arr = data.get('items', data) if isinstance(data, dict) else data
            for p in arr:
                if adcode and str(p.get('adcode')) != str(adcode):
                    continue
                if crop_filter and p.get('crop') != crop_filter:
                    continue
                items.append({
                    'lon': _safe_float(p.get('lon')),
                    'lat': _safe_float(p.get('lat')),
                    'crop': p.get('crop'),
                    'area': _safe_float(p.get('area')),
                    'weight': _safe_float(p.get('weight', p.get('area')))
                })
        except Exception:
            items = []
    elif os.path.exists(csv_path):
        try:
            rows = _load_csv(csv_path)
            for r in rows:
                if adcode and r.get('adcode') and r.get('adcode') != adcode:
                    continue
                if crop_filter and r.get('crop') != crop_filter:
                    continue
                items.append({
                    'lon': _safe_float(r.get('lon')),
                    'lat': _safe_float(r.get('lat')),
                    'crop': r.get('crop'),
                    'area': _safe_float(r.get('area')),
                    'weight': _safe_float(r.get('weight', r.get('area')))
                })
        except Exception:
            items = []

    result = {'items': items}
    return Response(
        json.dumps(result, ensure_ascii=False, indent=2),
        content_type='application/json; charset=utf-8'
    )


@app.route('/api/recognize', methods=['POST'])
def recognize_crop():
    try:
        # 首先检查ML服务可用性
        if not ML_AVAILABLE or model is None:
            missing_components = []
            if not ML_AVAILABLE:
                missing_components.append("OpenCV/numpy/ultralytics")
            if model is None:
                missing_components.append("模型文件")
            
            return Response(
                json.dumps({
                    'success': False,
                    'error': '识别服务未启用',
                    'details': f'缺少以下组件: {"、".join(missing_components)}',
                    'solution': '请安装所需依赖: pip install opencv-python numpy ultralytics pillow\n并确保模型文件models/Common-Weed-and-Crop.pt存在'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=503
            )
        
        data = request.get_json()

        if 'image' not in data:
            return Response(
                json.dumps({
                    'success': False,
                    'error': '没有提供图像数据',
                    'solution': '请确保请求中包含image字段'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=400
            )

        # 获取base64图像数据
        image_base64 = data['image']

        # 转换为OpenCV图像
        try:
            cv2_image = base64_to_cv2(image_base64)
        except Exception as e:
            return Response(
                json.dumps({
                    'success': False,
                    'error': '图像处理失败',
                    'details': str(e),
                    'solution': '请确保提供的是有效的base64图像数据'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=400
            )

        # 进行目标检测
        try:
            start_time = time.time()
            results = model(cv2_image)[0]
            end_time = time.time()

            # 处理检测结果
            detection_time = round(end_time - start_time, 3)

            # 获取检测框信息
            boxes = results.boxes
            if boxes is not None:
                locations = boxes.xyxy.tolist()  # 检测框坐标
                confidences = boxes.conf.tolist()  # 置信度
                class_ids = boxes.cls.tolist()  # 类别ID

                # 转换为中文名称
                chinese_names = [CH_names[int(cls_id)] for cls_id in class_ids]

                # 绘制检测结果
                result_image = results.plot()

                # 转换为base64
                result_base64 = cv2_to_base64(result_image)

                # 构建返回结果
                detections = []
                for i, (location, confidence, class_id, chinese_name) in enumerate(
                        zip(locations, confidences, class_ids, chinese_names)):
                    detections.append({
                        'id': i + 1,
                        'class_id': int(class_id),
                        'class_name': chinese_name,
                        'confidence': round(confidence * 100, 2),
                        'location': [int(coord) for coord in location]
                    })

                return Response(
                    json.dumps({
                        'success': True,
                        'detection_time': detection_time,
                        'detection_count': len(detections),
                        'detections': detections,
                        'result_image': result_base64
                    }, ensure_ascii=False),
                    content_type='application/json; charset=utf-8'
                )
            else:
                # 没有检测到任何目标
                result_image = cv2_image
                result_base64 = cv2_to_base64(result_image)

                return Response(
        json.dumps({
            'success': True,
            'detection_time': detection_time,
            'detection_count': 0,
            'detections': [],
            'result_image': result_base64,
            'message': '未检测到农作物'
        }, ensure_ascii=False),
        content_type='application/json; charset=utf-8'
    )
        except Exception as e:
            print(f"推理过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return Response(
                json.dumps({
                    'success': False,
                    'error': '识别过程中发生错误',
                    'details': str(e),
                    'solution': '请检查服务器日志获取详细错误信息'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=500
            )

    except Exception as e:
        print(f"API请求处理错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return Response(
            json.dumps({
                'success': False,
                'error': '服务器内部错误',
                'details': str(e),
                'solution': '请稍后再试或联系管理员'
            }, ensure_ascii=False),
            content_type='application/json; charset=utf-8',
            status=500
        )


@app.route('/api/agriculture-qa', methods=['POST'])
def agriculture_qa():
    try:
        # 接收前端传来的用户问题
        data = request.get_json()
        user_question = data.get('question', '').strip()

        if not user_question:
            return jsonify({'error': '问题不能为空'}), 400

        # 调用 Qwen 模型（设定农业专家角色）
        completion = client.chat.completions.create(
            model="qwen-plus",  # 可换为 qwen-turbo 更快
            messages=[
                {"role": "system", "content": """
                    你是一个专业的中国农业种植与养殖顾问，精通水稻、小麦、玉米、蔬菜、果树、家禽、水产等领域的病虫害防治、施肥管理、气候应对和增产技术。
                    回答要简洁实用，面向农民，避免学术术语，给出可操作建议。
                    """},
                {"role": "user", "content": user_question}
            ],
            temperature=0.5,
            max_tokens=512
        )

        answer = completion.choices[0].message.content.strip()
        return jsonify({'answer': answer})

    except Exception as e:
        print("Error:", str(e))
        return jsonify({'error': 'AI服务暂时不可用，请稍后再试。'}), 500



# 测试路由
@app.route('/test', methods=['GET'])
def test():
    return jsonify({'message': '后端服务正常运行！'})

# MobileNet农作物识别API
@app.route('/api/crop_recognize', methods=['POST'])
def crop_recognize():
    try:
        # 加载配置和模型
        import torch
        import torch.nn.functional as F
        from torchvision import transforms
        from PIL import Image
        import json
        import os
        import numpy as np
        import base64
        import io
        
        # 导入MobileNet模型
        from models.mobilenet import mobilenet
        
        # 模型配置
        num_classes = MODEL_CONFIG['class_num']  # 从配置中获取类别数量
        model_path = os.path.join(MODEL_CONFIG['weights_dir'], 'best-epoch.pth')  # 使用训练好的最佳模型
        class_indices_path = DATASET_CONFIG['class_indices_path']  # 从配置中获取类别索引文件路径
        
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            # 如果找不到特定模型，尝试使用其他可用模型
            model_files = [f for f in os.listdir(MODEL_CONFIG['weights_dir']) if f.endswith('.pth')]
            if not model_files:
                return Response(
                    json.dumps({
                        'success': False,
                        'error': '未找到模型文件',
                        'solution': '请确保在models目录下有训练好的模型文件'
                    }, ensure_ascii=False),
                    content_type='application/json; charset=utf-8',
                    status=503
                )
            model_path = os.path.join(Config.MODEL_DIR, model_files[0])
        
        # 加载类别索引
        if not os.path.exists(class_indices_path):
            return Response(
                json.dumps({
                    'success': False,
                    'error': '未找到类别索引文件',
                    'solution': '请确保data/class_indices.json文件存在'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=503
            )
        
        with open(class_indices_path, 'r', encoding='utf-8') as f:
            class_indices = json.load(f)
        
        # 反转类别索引，用于将索引转换为类别名称
        # 注意：原始索引是数字字符串，需要转换为整数
        idx_to_class = {int(k): v for k, v in class_indices.items()}
        
        # 创建模型
        model = mobilenet(alpha=1.0, class_num=num_classes)
        
        # 加载模型权重
        try:
            # 尝试不同的设备加载模型
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()
        except Exception as e:
            # 尝试处理不同的模型格式
            try:
                checkpoint = torch.load(model_path, map_location=device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                model.to(device)
                model.eval()
            except Exception as inner_e:
                return Response(
                    json.dumps({
                        'success': False,
                        'error': '模型加载失败',
                        'details': str(inner_e),
                        'solution': '请检查模型文件格式是否正确'
                    }, ensure_ascii=False),
                    content_type='application/json; charset=utf-8',
                    status=503
                )
        
        # 图像预处理
        data_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # 接收前端传来的图像数据
        data = request.get_json()
        if 'image' not in data:
            return Response(
                json.dumps({
                    'success': False,
                    'error': '没有提供图像数据',
                    'solution': '请确保请求中包含image字段'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=400
            )
        
        # 获取base64图像数据
        image_base64 = data['image']
        
        # 转换为PIL图像
        try:
            # 如果base64字符串有前缀，移除它
            if image_base64.startswith('data:image/'):
                image_base64 = image_base64.split(',')[1]
                
            # 解码base64图像
            image_data = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
        except Exception as e:
            return Response(
                json.dumps({
                    'success': False,
                    'error': '图像处理失败',
                    'details': str(e),
                    'solution': '请确保提供的是有效的base64图像数据'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=400
            )
        
        # 进行预测
        try:
            start_time = time.time()
            
            # 预处理图像
            img_tensor = data_transform(image).unsqueeze(0).to(device)
            
            # 模型推理
            with torch.no_grad():
                output = model(img_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
            end_time = time.time()
            detection_time = round(end_time - start_time, 3)
            
            # 获取预测类别
            class_idx = predicted.item()
            confidence = round(confidence.item() * 100, 2)
            
            # 获取类别名称（英文）
            english_class_name = idx_to_class.get(class_idx, 'unknown')
            
            # 从data_inf_36.py获取农作物中文名称和详细信息
            try:
                import data_inf_36
                # data_inf_36是一个字典，键是英文名称，值是中文描述
                # 遍历字典找到对应的中文描述
                chinese_name = ''
                crop_info = ''
                # 使用data_inf字典而不是模块的__dict__属性
                if hasattr(data_inf_36, 'data_inf'):
                    # 先尝试完全匹配
                    if english_class_name in data_inf_36.data_inf:
                        chinese_name = data_inf_36.data_inf[english_class_name].split('，')[0]
                        crop_info = data_inf_36.data_inf[english_class_name]
                    else:
                        # 如果完全匹配失败，尝试部分匹配
                        for key, value in data_inf_36.data_inf.items():
                            if key.lower().replace(' ', '_') == english_class_name.lower() or english_class_name.lower().replace('_', ' ') == key.lower():
                                chinese_name = value.split('，')[0]
                                crop_info = value
                                break
                
                # 如果没有找到，使用默认值
                if not chinese_name:
                    chinese_name = '未知蔬菜'
            except Exception as e:
                print(f"获取农作物信息失败: {str(e)}")
                chinese_name = '未知蔬菜'
                crop_info = ''
            
            # 模拟检测框（MobileNet是分类模型，没有真实检测框）
            width, height = image.size
            location = [10, 10, width-10, height-10]
            
            # 构建返回结果
            detection = {
                'id': 1,
                'class_id': class_idx,
                'class_name': chinese_name,  # 使用中文名称
                'english_name': english_class_name,  # 保留英文名称
                'confidence': confidence,
                'location': location,
                'info': crop_info
            }
            
            # 返回结果
            return Response(
                json.dumps({
                    'success': True,
                    'detection_time': detection_time,
                    'detection_count': 1,
                    'detections': [detection],
                    'message': f'识别结果: {chinese_name} ({confidence}%)'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8'
            )
            
        except Exception as e:
            print(f"推理过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return Response(
                json.dumps({
                    'success': False,
                    'error': '识别过程中发生错误',
                    'details': str(e),
                    'solution': '请检查服务器日志获取详细错误信息'
                }, ensure_ascii=False),
                content_type='application/json; charset=utf-8',
                status=500
            )
        
    except Exception as e:
        print(f"API请求处理错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return Response(
            json.dumps({
                'success': False,
                'error': '服务器内部错误',
                'details': str(e),
                'solution': '请稍后再试或联系管理员'
            }, ensure_ascii=False),
            content_type='application/json; charset=utf-8',
            status=500
        )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
