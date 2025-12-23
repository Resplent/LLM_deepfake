import os
import pandas as pd
import json
import random

# =================配置区域=================
# 输入的txt文件路径，请修改为您实际的txt路径
txt_file_path = '/home/lu/cxc/DeepFake/Attack/attack.txt' 

# 输出文件保存路径
output_dir = '/home/lu/cxc/DeepFake/Attack'
# =========================================

image_paths = []
captions = []

print(f"正在读取文件: {txt_file_path} ...")

with open(txt_file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # 假设txt格式为: /path/to/img.png 1
        # 使用 split() 默认按空格分割
        parts = line.split()
        
        # 防止路径中含有空格，只取最后一个元素作为label，前面的拼接为路径
        if len(parts) >= 2:
            label = parts[-1]
            img_path = " ".join(parts[:-1]) # 重组路径
            
            image_paths.append(img_path)
            
            # 根据标签设置 Caption
            # 假设 1 代表 Deepfake (假), 0 代表 Real (真)
            if label == '1':
                captions.append("This is a deepfake image!")
            elif label == '0':
                captions.append("This is a real image shoted from real world!")
            else:
                # 如果出现其他标签，可以报错或默认处理，这里暂时默认为Real或者打印警告
                print(f"Warning: 未知标签 {label} for {img_path}")
                captions.append("This is an image.")

# 创建 DataFrame
df = pd.DataFrame({
    'image_path': image_paths,
    'caption': captions
})

print(f"共处理数据: {len(df)} 条")

# (可选) 将中间结果保存为CSV方便查看
csv_save_path = os.path.join(output_dir, 'data_from_txt.csv')
df.to_csv(csv_save_path, index=False)

# =================构造 JSON 格式=================
conversations = []

for i in range(len(df)):
    conversations.append({
        "id": f"identity_{i+1}",
        "conversations": [
            {
                "from": "user",
                # 注意：这里保留了您之前的格式 <|vision_start|>路径<|vision_end|>
                "value": f"<|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>"
            },
            {
                "from": "assistant", 
                "value": df.iloc[i]['caption']
            }
        ]
    })

# 保存完整的 JSON (data_vl3.json)
full_json_path = os.path.join(output_dir, 'data_vl3.json')
with open(full_json_path, 'w', encoding='utf-8') as f:
    json.dump(conversations, f, ensure_ascii=False, indent=2)

print(f"完整 JSON 已保存至: {full_json_path}")

# =================拆分 Train / Test=================
# 读取刚才生成的 json 进行拆分
with open(full_json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 简单的切分逻辑：最后4条做测试，其余做训练
if len(data) > 4:
    train_data = data[:-4]
    test_data = data[-4:]
else:
    train_data = data
    test_data = [] # 数据太少时不切分

train_json_path = os.path.join(output_dir, "data_vl_train3.json")
test_json_path = os.path.join(output_dir, "data_vl_test3.json")

with open(train_json_path, "w", encoding='utf-8') as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open(test_json_path, "w", encoding='utf-8') as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

print("训练集与测试集拆分完成。")