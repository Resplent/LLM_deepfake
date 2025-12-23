from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
import os
import torch
from datasets import Dataset
from modelscope import snapshot_download, AutoTokenizer
from swanlab.integration.transformers import SwanLabCallback
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
)
import swanlab
import json
from tqdm import tqdm

# ================= 配置区域 =================
test_json = "/home/lu/cxc/DeepFake/Attack/data_vl3_attack.json" # 建议确认一下是否使用混合了真假的测试集
model_path = "/data1/cxc/Qwen/qwen2.5_vl_3b"
adapter_path = "/home/lu/cxc/DeepFake/Qwen3b/output_3/checkpoint-2900"
# ===========================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"
tokenizer = AutoTokenizer.from_pretrained(model_path)
processor = AutoProcessor.from_pretrained(model_path, use_fast=True)

def predict(messages, model):
    # 准备推理
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # 生成输出
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    return output_text[0]


# 加载 Qwen2.5-VL-3B
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

val_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=True,
    r=64,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
)

# 加载 LoRA 权重
val_peft_model = PeftModel.from_pretrained(model, model_id=adapter_path, config=val_config)

# 读取测试数据
with open(test_json, "r") as f:
    test_dataset = json.load(f)

# 设置SwanLab回调
swanlab.init(
    project="Qwen2.5-VL-finetune",
    experiment_name="Qwen2.5-vl-FF++_3b_Eval",
    config={
        "model": "Qwen2.5-VL-3B",
        "test_data_count": len(test_dataset),
        "adapter_path": adapter_path
    },
)

test_image_list = []
correct_num = 0  # 预测正确的数量
total_num = 0    # 总数量

print(f"开始推理，共 {len(test_dataset)} 条数据...")

for item in tqdm(test_dataset):
    # 1. 获取输入图片路径
    input_image_prompt = item["conversations"][0]["value"]
    origin_image_path = input_image_prompt.split("<|vision_start|>")[1].split("<|vision_end|>")[0]
    
    # 2. 获取真实标签 (Ground Truth)
    # 训练数据中 assistant 的回答就是真实标签
    ground_truth = item["conversations"][1]["value"]
    
    # 构造推理消息
    messages = [{
        "role": "user", 
        "content": [
            {
                "type": "image", 
                "image": origin_image_path
            },
            {
                "type": "text",
                "text": "You are an expert in identifying forgeries. Please examine the input image and determine whether it is authentic or artificially generated."
            }
        ]}]
    
    # 执行预测
    response = predict(messages, val_peft_model)
    
    # ================= 核心准确率计算逻辑 =================
    # 将文本转为小写，方便匹配
    pred_text = response.lower()
    gt_text = ground_truth.lower()
    
    is_correct = False
    
    # 判定逻辑：检查关键词是否匹配
    # 如果真实标签包含 'fake' 且 预测结果也包含 'fake' -> 正确
    if "fake" in gt_text and "fake" in pred_text:
        is_correct = True
    # 如果真实标签包含 'real' 且 预测结果也包含 'real' -> 正确
    elif "real" in gt_text and "real" in pred_text:
        is_correct = True
        
    if is_correct:
        correct_num += 1
    
    total_num += 1
    # ====================================================

    # 打印单条结果方便调试
    print(f"\n[Img]: {os.path.basename(origin_image_path)}")
    print(f"[GT]  : {ground_truth}")
    print(f"[Pred]: {response}")
    print(f"[Res] : {'✅ Correct' if is_correct else '❌ Wrong'}")

    # 添加到 SwanLab 展示列表 (Caption 显示预测结果和是否正确)
    status_icon = "✅" if is_correct else "❌"
    test_image_list.append(swanlab.Image(origin_image_path, caption=f"{status_icon} Pred: {response}"))

# 计算最终准确率
accuracy = correct_num / total_num if total_num > 0 else 0
print("="*40)
print(f"推理结束")
print(f"总样本数: {total_num}")
print(f"正确样本数: {correct_num}")
print(f"准确率 (Accuracy): {accuracy:.2%}")
print("="*40)

# 上传结果到 SwanLab
swanlab.log({
    "Prediction_Gallery": test_image_list,
    "Test_Accuracy": accuracy
})

swanlab.finish()