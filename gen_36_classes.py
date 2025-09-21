# gen_english_36.py
import json

# 36 类中文 → 英文映射（已对齐顺序）
CN_TO_EN = {
    "苹果": "apple",
    "香蕉": "banana",
    "甜菜根": "beetroot",
    "彩椒": "bell_pepper",
    "卷心菜": "cabbage",
    "辣椒": "chilli",
    "胡萝卜": "carrot",
    "菜花": "cauliflower",
    "葫芦": "gourd",
    "西兰花": "broccoli",
    "番茄": "tomato",
    "豆角": "green_bean",
    "辣椒": "chilli",          # 重复保留
    "青茄子": "green_eggplant",
    "黄瓜": "cucumber",
    "墨西哥辣椒": "jalapeno",
    "猕猴桃": "kiwi",
    "柠檬": "lemon",
    "生菜": "lettuce",
    "芒果": "mango",
    "洋葱": "onion",
    "橙子": "orange",
    "甜椒粉椒": "paprika",
    "梨": "pear",
    "豌豆": "pea",
    "菠萝": "pineapple",
    "石榴": "pomegranate",
    "土豆": "potato",
    "萝卜": "radish",
    "大豆": "soybean",
    "菠菜": "spinach",
    "甜玉米": "sweet_corn",
    "甘薯": "sweet_potato",
    "番茄": "tomato",          # 重复保留
    "芜菁": "turnip",
    "西瓜": "watermelon"
}

# 1. 生成英文 class_indices.json
with open("D:/vegetable/mobile_net_vegetable_02/data/class_indices.json", "r", encoding="utf-8") as f:
    cn_list = list(json.load(f).values())   # 中文列表

en_indices = {str(i): CN_TO_EN[cn] for i, cn in enumerate(cn_list)}
with open("data/class_indices.json", "w", encoding="utf-8") as f:
    json.dump(en_indices, f, ensure_ascii=False, indent=2)

# 2. 生成英文 data_inf_36.py
en_inf = {en: f"{en.replace('_', ' ').title()}，简要描述待补充。" for en in en_indices.values()}
with open("data_inf_36.py", "w", encoding="utf-8") as f:
    f.write("data_inf = " + json.dumps(en_inf, ensure_ascii=False, indent=4))

print("✅ 已生成英文 class_indices.json 和 data_inf_36.py")