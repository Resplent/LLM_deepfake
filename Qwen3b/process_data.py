import os, glob
import pandas as pd
import json
import random

# vL1XealMl6rBDNZKACpaem    swanlab
# Process Train
fake_list = glob.glob(os.path.join("/data1/cxc/image" , "**", "*.png"), recursive=True)
image_paths = []
captions = []
# fake_list = random.sample(fake_list, 40000)
for img_path in fake_list:
    image_paths.append(img_path)
    captions.append("This is a deepfake image!")
    

real_list = glob.glob(os.path.join("/data1/FF++_c23_3/train_real" , "**", "*.png"), recursive=True)
# real_list = random.sample(real_list, 40000)
real_list += glob.glob(os.path.join("/data1/FF++_c23_3/train_real_augmented" , "**", "*.png"), recursive=True)

for img_path in real_list:
    image_paths.append(img_path)
    captions.append("This is a real image shoted from real world!")

df = pd.DataFrame({
        'image_path': image_paths,
        'caption': captions
    })
    
    # 将数据保存为CSV文件
df.to_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv', index=False)
df = pd.read_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv')
conversations = []

# 添加对话数据
for i in range(len(df)):
    conversations.append({
        "id": f"identity_{i+1}",
        "conversations": [
            {
                "from": "user",
                "value": f"<|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>"
            },
            {
                "from": "assistant", 
                "value": df.iloc[i]['caption']
            }
        ]
    })

# 保存为 Json
with open('/home/lu/cxc/DeepFake/Qwen3b/data_vl3.json', 'w', encoding='utf-8') as f:
    json.dump(conversations, f, ensure_ascii=False, indent=2)


train_json_path = "data_vl3.json"
with open(train_json_path, 'r') as f:
    data = json.load(f)
    train_data = data[:-4]
    test_data = data[-4:]

with open("data_vl_train3.json", "w") as f:
    json.dump(train_data, f)

with open("data_vl_test3.json", "w") as f:
    json.dump(test_data, f)



# # Process Test
# fake_list = glob.glob(os.path.join("/data1/FF++_c23/test_fake" , "**", "*.png"), recursive=True)
# image_paths = []
# captions = []
# # fake_list = random.sample(fake_list, 200)
# for img_path in fake_list:
#     image_paths.append(img_path)
#     captions.append("This is a deepfake image!")
    
# df = pd.DataFrame({
#         'image_path': image_paths,
#         'caption': captions
#     })
    
# # 将数据保存为CSV文件
# df.to_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv', index=False)
# df = pd.read_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv')
# conversations = []

# # 添加对话数据
# for i in range(len(df)):
#     conversations.append({
#         "id": f"identity_{i+1}",
#         "conversations": [
#             {
#                 "from": "user",
#                 "value": f"FF++: <|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>"
#             },
#             {
#                 "from": "assistant", 
#                 "value": df.iloc[i]['caption']
#             }
#         ]
#     })

# # 保存为Json
# with open('/home/lu/cxc/DeepFake/Qwen3b/data_test_fake.json', 'w', encoding='utf-8') as f:
#     json.dump(conversations, f, ensure_ascii=False, indent=2)



# image_paths = []
# captions = []

# real_list = glob.glob(os.path.join("/data1/FF++_c23/test_real" , "**", "*.png"), recursive=True)
# # real_list = random.sample(real_list, 200)

# for img_path in real_list:
#     image_paths.append(img_path)
#     captions.append("This is a real image shoted from real world!")
# df = pd.DataFrame({
#         'image_path': image_paths,
#         'caption': captions
#     })
    
#     # 将数据保存为CSV文件
# df.to_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv', index=False)
# df = pd.read_csv('/home/lu/cxc/DeepFake/Qwen3b/data.csv')
# conversations = []

# # 添加对话数据
# for i in range(len(df)):
#     conversations.append({
#         "id": f"identity_{i+1}",
#         "conversations": [
#             {
#                 "from": "user",
#                 "value": f"FF++: <|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>"
#             },
#             {
#                 "from": "assistant", 
#                 "value": df.iloc[i]['caption']
#             }
#         ]
#     })

# # 保存为Json
# with open('/home/lu/cxc/DeepFake/Qwen3b/data_test_real.json', 'w', encoding='utf-8') as f:
#     json.dump(conversations, f, ensure_ascii=False, indent=2)
