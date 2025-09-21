from flask import Flask, request, jsonify
from flask_cors import CORS  # 处理前端跨域请求
from openai import OpenAI
from dotenv import load_dotenv  # 加载环境变量
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type
import os
import requests  # 用于重试机制的异常判断

# 加载环境变量
load_dotenv()

# 初始化Flask应用
app = Flask(__name__)

# 处理跨域请求
CORS(app)

# 初始化OpenAI客户端（对接阿里云DashScope）
client = OpenAI(
    api_key="sk-e36642139ac240588e14efdd8e0352ba",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 定义全国农作物数据模板
CROP_DATA_TEMPLATE = """
你是专业的农业数据分析师，需基于真实全国农作物统计数据，按以下模板生成{crop_name}的完整信息，要求：
1. 数据必须真实有效（优先引用2022-2024年最新数据，无最新数据可使用近5年稳定数据）；
2. 所有[X]占位符需替换为具体数值/区域/品种，不可保留占位符；
3. 数据来源必须是权威机构（如农业农村部、国家统计局、中国农业科学院等），且与数据类型匹配；
4. 语言简洁正式，符合政府报告表述风格，不添加模板外的额外内容。

一、基本信息
1. 种植季节
北方产区：以 [季节类型，如春播秋收、一年一熟] 为主，春季播种、秋季收获；
南方产区：以 [季节类型，如双季种植（早稻 + 晚稻）、一年两熟 / 三熟] 为主，早季 [X] 月播种、[X] 月收获，晚季 [X] 月播种、[X] 月收获；
特殊产区：受海拔影响，以 [季节类型，如一季中熟品种] 为主，[X] - [X] 月播种，[X] - [X] 月收获。（数据来源：农业农村部《全国主要农作物种植区划指南》、中国农业科学院作物科学研究所）
2. 适宜温度
播种发芽期：适宜温度 [X] - [X]℃，低于 [X]℃ 或高于 [X]℃ 会导致发芽率下降；
营养生长期：适宜温度 [X] - [X]℃，此阶段需稳定积温 [X]℃ 以上；
生殖生长期：适宜温度 [X] - [X]℃，温度波动超过 [±X]℃ 易影响结实率；
耐极端温度：短期可耐受最低温度 [X]℃、最高温度 [X]℃，长期极端温度会导致减产。（数据来源：《中国主要农作物气象适宜性手册》、国家气象中心农业气象服务报告）
3. 土壤要求
土壤类型：优先选择 [土壤类型，如壤土、砂壤土、黑土、潮土]，此类土壤保水保肥能力强、透气性好，如东北产区的黑土、华北产区的潮土均为优质种植土壤；
土壤 pH 值：适宜范围 [X] - [X]，中性至微酸性（或微碱性）土壤最佳，pH 值低于 [X] 需施用石灰调节，高于 [X] 需增施有机肥改良；
土壤肥力：要求有机质含量 ≥ [X]%，碱解氮 ≥ [X] mg/kg，有效磷 ≥ [X] mg/kg，速效钾 ≥ [X] mg/kg，贫瘠土壤需提前施用基肥（如腐熟有机肥、复合肥）提升肥力。（数据来源：农业农村部全国农业技术推广服务中心《主要农作物土壤肥力管理规范》、中国农科院农业资源与农业区划研究所）
4. 水分需求
苗期（如出苗至三叶期）：需水量较少，占全生育期的 [X]%，土壤相对湿度保持 [X]% - [X]% 即可，避免积水导致烂根；
关键生育期（如拔节期、孕穗期、灌浆期）：需水量最大，占全生育期的 [X]% - [X]%，此阶段需保证充足灌溉，土壤相对湿度维持 [X]% - [X]%，北方产区多依赖灌溉，南方产区可结合自然降水；
成熟期：需水量减少，占全生育期的 [X]%，土壤相对湿度控制在 [X]% - [X]%，促进籽粒饱满（或果实成熟），避免水分过多导致倒伏或品质下降。（数据来源：《中国主要农作物灌溉用水定额》、水利部农村水利水电司）
5. 种植时间
东北产区（如黑龙江、吉林）：[具体月份，如 4 月下旬 - 5 月上旬] 播种，此时地温稳定在 [X]℃ 以上，利于种子发芽；
华北产区（如河南、山东）：[具体月份，如 10 月上旬 - 10 月中旬（冬播）/ 4 月上旬 - 4 月中旬（春播）]，冬播品种需在霜降前完成播种，确保越冬前形成壮苗；
长江中下游产区（如江苏、湖北）：[具体月份，如 3 月下旬 - 4 月上旬（早播）/ 6 月下旬 - 7 月上旬（晚播）]，早播品种需避开倒春寒，晚播品种需抢时播种；
华南产区（如广东、广西）：[具体月份，如 2 月下旬 - 3 月上旬（早季）/ 7 月上旬 - 7 月中旬（晚季）]，全年无霜区可实现一年三熟，播种时间灵活调整。（数据来源：农业农村部《全国主要农作物适宜播种期指导意见》、各省份农业农村厅年度种植技术方案）
6. 描述
[作物名称] 是全国 [作物类别，如三大粮食作物之一、重要经济作物、主要油料作物]，株高 [X] - [X] 厘米，生育期 [X] - [X] 天，具有 [核心特性，如适应性强、抗逆性好、产量潜力大、营养丰富] 等特点；在全国农业生产中占据重要地位，不仅是保障粮食安全（或供给工业原料、满足消费需求）的关键作物，还能与 [轮作作物，如大豆、油菜、蔬菜] 形成合理轮作体系，提升土壤肥力，助力农业可持续发展。（数据来源：《中国农业年鉴》、中国农业科学院作物科学研究所品种资源报告）
7. 种植要点
品种选择：根据产区气候选对应品种（如北方选耐寒品种、南方选耐高温高湿品种），优先选用国家或省级审定的主推品种（如 [具体品种示例，如‘济麦 44’‘Y 两优 900’]），避免使用未经审定的品种；
种子处理：播种前进行 [处理方式，如晒种 2 - 3 天、药剂拌种（防病虫害）、浸种催芽（水稻）]，提升发芽率和抗逆性；
田间管理：
播种密度：根据品种特性和土壤肥力，每亩播种 [X] - [X] 公斤（或 [X] - [X] 株），确保合理群体结构；
施肥管理：遵循‘基肥为主、追肥为辅’原则，基肥施腐熟有机肥 [X] 公斤 / 亩 + 复合肥 [X] 公斤 / 亩，关键期（如拔节期、灌浆期）追施 [肥料类型，如尿素、钾肥] [X] 公斤 / 亩；
病虫害防控：采用‘绿色防控优先’策略，物理防治（如诱虫灯）、生物防治（如释放天敌）结合化学防治（选用低毒低残留农药，如 [具体农药类型，如吡虫啉、戊唑醇]），重点防控 [主要病虫害，如小麦锈病、水稻稻飞虱、玉米螟]；
收获时机：当 [成熟特征，如籽粒含水量降至 [X]% 以下、植株叶片变黄脱落、果实着色均匀] 时及时收获，避免过晚导致落粒（或品质下降），收获后需 [产后处理，如晾晒、烘干、清选]，确保仓储安全。（数据来源：农业农村部全国农业技术推广服务中心《[作物名称] 绿色高效栽培技术规程》、国家农业技术推广机构培训教材）

二、种植相关数据
1. 种植面积：全国{crop_name}常年种植面积约[X]万公顷，占全国粮食作物（或经济作物）种植总面积的[X]%，其中[具体产区，如东北平原、黄淮海地区]种植面积占全国的[X]%，是核心优势产区。（数据来源：农业农村部年度全国农作物种植结构公报）
2. 种植分布：全国{crop_name}主要集中在[具体区域/省份，如黑龙江、河南、山东、江苏等省份]，这些地区因[气候/土壤优势，如温带季风气候、黑土/潮土肥沃、灌溉条件充足]，种植面积合计达[X]万公顷，占全国总种植面积的[X]%。（数据来源：中国农业科学院《全国农作物区域布局报告》）
3. 种植品种：全国种植的{crop_name}主要推广品种有[品种1、品种2等，如‘济麦44’‘中麦895’（小麦）、‘Y两优900’‘晶两优534’（水稻）]，其中[品种1]种植面积占比[X]%，该品种具备[特性，如抗倒伏、抗病虫害、广适性强、高产优质]，经国家农作物品种审定委员会审定，平均亩产可达[X]公斤，在多产区表现优异。（数据来源：国家农作物品种审定委员会年度审定公告、农业农村部主推品种名录）

三、产量相关数据
1. 总产量：近五年（20XX-20XX年），全国{crop_name}总产量稳定在[X]万吨左右，占全国粮食总产量的[X]%；20XX年总产量达到[X]万吨，创历史新高，其中[核心产区，如黑龙江省、河南省]贡献了全国[X]%的产量。（数据来源：国家统计局年度全国粮食产量数据公告）
2. 单位面积产量：全国{crop_name}平均亩产约[X]公斤，其中[高产产区，如河南省新乡市、江苏省扬州市]依托[种植技术，如集约化种植、测土配方施肥、病虫害绿色防控技术]，亩产可达[X]公斤，较全国平均水平高出[X]%，部分高标准农田亩产突破[X]公斤。（数据来源：农业农村部全国农业技术推广服务中心《主要农作物高产创建报告》）
"""

# 核心接口：接收前端作物名称，返回AI生成的全国数据
# 重试机制：超时或连接错误时重试，最多3次，间隔2秒
@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(2),
    retry=retry_if_exception_type((requests.exceptions.Timeout, 
                                  requests.exceptions.ConnectionError,
                                  TimeoutError))
)
@app.route("/api/get-crop-data", methods=["POST"])
def get_crop_data():
    try:
        # 1. 接收前端请求参数
        request_data = request.get_json()
        if not request_data:
            return jsonify({"code": 400, "msg": "请求参数为空，请传入作物名称"}), 400

        # 提取作物名称（必填参数）
        crop_name = request_data.get("crop_name", "").strip()
        if not crop_name:
            return jsonify({"code": 400, "msg": "缺少必填参数：crop_name（作物名称）"}), 400

        # 2. 调用AI接口生成数据
        prompt = CROP_DATA_TEMPLATE.format(crop_name=crop_name)
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=[
                {"role": "system",
                 "content": "你是严谨的农业数据生成助手，仅输出符合模板的真实数据，不添加额外注释或对话内容"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=2000,
            timeout=60  # 延长超时时间至60秒
        )

        # 3. 提取并校验返回结果
        if not hasattr(response, 'choices') or len(response.choices) == 0 or not response.choices[0].message:
            return jsonify({"code": 500, "msg": "AI返回结果格式异常"}), 500

        crop_data = response.choices[0].message.content.strip()
        if not crop_data:
            return jsonify({"code": 500, "msg": "AI返回数据为空"}), 500

        # 校验关键模块是否完整
        required_sections = ["一、基本信息", "二、种植相关数据", "三、产量相关数据"]
        for section in required_sections:
            if section not in crop_data:
                return jsonify({"code": 500, "msg": f"AI返回数据不完整，缺少{section}模块"}), 500

        # 4. 返回成功结果
        # 适配Windows系统的时间获取方式
        if os.name == 'nt':  # Windows系统
            update_time = os.popen("echo %date% %time%").read().strip()
        else:  # Linux/Mac系统
            update_time = os.popen("date '+%Y-%m-%d %H:%M:%S'").read().strip()

        return jsonify({
            "code": 200,
            "msg": "获取农作物数据成功",
            "data": {
                "crop_name": crop_name,
                "crop_detail": crop_data,
                "update_time": update_time
            }
        }), 200

    # 异常处理
    except Exception as e:
        error_msg = str(e)
        if "API key" in error_msg:
            return jsonify({"code": 500, "msg": "API密钥错误或未配置"}), 500
        elif "timeout" in error_msg:
            return jsonify({"code": 504, "msg": "API请求超时，请稍后重试"}), 504
        elif "model" in error_msg:
            return jsonify({"code": 500, "msg": "模型不存在或无访问权限"}), 500
        else:
            return jsonify({"code": 500, "msg": f"获取数据失败：{error_msg}"}), 500


# 服务测试接口
@app.route("/api/test", methods=["GET"])
def test_service():
    return jsonify({
        "code": 200,
        "msg": "后端服务正常运行",
        "data": {
            "support_api": "/api/get-crop-data（POST，需传crop_name参数）",
            "example_request": '{"crop_name": "小麦"}'
        }
    }), 200


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False  # 生产环境关闭调试模式
    )
