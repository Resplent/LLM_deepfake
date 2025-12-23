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


def process_func(example):
    """
    将数据集进行预处理
    """
    MAX_LENGTH = 8192
    input_ids, attention_mask, labels = [], [], []
    conversation = example["conversations"]
    input_content = conversation[0]["value"]
    output_content = conversation[1]["value"]
    file_path = input_content.split("<|vision_start|>")[1].split("<|vision_end|>")[0]  # 获取图像路径
    messages = [
        {
            "role": "user",
            "content":
            [
                {
                    "type": "image",
                    "image": f"{file_path}",
                    "resized_height": 280,
                    "resized_width": 280,
                },
                {"type": "text", "text": "You are an expert in identifying forgeries. Please examine the input image and determine whether it is authentic or artificially generated."},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )  # 获取文本
    image_inputs, video_inputs = process_vision_info(messages)  # 获取数据数据（预处理过）
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.tolist() for key, value in inputs.items()} #tensor -> list,为了方便拼接
    instruction = inputs

    response = tokenizer(f"{output_content}", add_special_tokens=False)


    input_ids = (
            instruction["input_ids"][0] + response["input_ids"] + [tokenizer.pad_token_id]
    )

    attention_mask = instruction["attention_mask"][0] + response["attention_mask"] + [1]
    labels = (
            [-100] * len(instruction["input_ids"][0])
            + response["input_ids"]
            + [tokenizer.pad_token_id]
    )
    if len(input_ids) > MAX_LENGTH:  # 做一个截断
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)
    inputs['pixel_values'] = torch.tensor(inputs['pixel_values'])
    inputs['image_grid_thw'] = torch.tensor(inputs['image_grid_thw']).squeeze(0)  #由（1,h,w)变换为（h,w）
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
            "pixel_values": inputs['pixel_values'], "image_grid_thw": inputs['image_grid_thw']}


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



# 加载 tokenizer 和 processor
os.environ["TOKENIZERS_PARALLELISM"] = "false"
tokenizer = AutoTokenizer.from_pretrained("/data1/cxc/Qwen/qwen2.5_vl_3b")
processor = AutoProcessor.from_pretrained("/data1/cxc/Qwen/qwen2.5_vl_3b", use_fast=True)
# 加载 Qwen2.5-VL-7B-Instruct
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/data1/cxc/Qwen/qwen2.5_vl_3b",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
print(model)
# 处理数据集：读取json文件

train_ds = Dataset.from_json("data_vl_train2.json")
# ## test code
# train_ds = Dataset.from_json("/home/lu/cxc/DeepFake/Qwen3b/data_vl_test.json")

train_dataset = train_ds.shuffle().map(process_func)

target_modules = [
    "qkv", "proj", # 视觉层
    "q_proj", "k_proj", "v_proj", "o_proj", # 语言层
    "gate_proj", "up_proj", "down_proj" # 视觉和语言层
]

# 2. 配置 LoRA
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=target_modules, # 使用完整的列表，让 peft 自动添加
    inference_mode=False,
    r=64,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
)

# 3. 获取 LoRA 模型
# 这一步会自动添加适配器到所有匹配的层（包括语言模型中的 MLP 层）
peft_model = get_peft_model(model, config)

# 4. 后处理：强制冻结所有非视觉部分的 LoRA 权重 (核心步骤)
# 目标：只保留那些名称以 "visual." 开头的 lora 权重。

# 遍历所有参数
for name, param in peft_model.named_parameters():
    # 检查是否为 LoRA 权重 (以 lora_A 或 lora_B 结尾) 并且不以 'visual.' 开头
    is_lora_weight = "lora_" in name
    is_in_language_model = not name.startswith("base_model.model.visual.") 
    
    # PEFT 封装后，权重名称以 base_model.model. 开头，我们只需检查 visual.
    # 路径：base_model.model.visual.blocks.X... 或 base_model.model.model.layers.X...
    
    # 准确检查逻辑：如果它是 LoRA 权重 AND 它的路径不包含 visual.
    if is_lora_weight and "visual." not in name:
        param.requires_grad = False
        
    # 确保 visual 内部的 LoRA 权重是可训练的 (get_peft_model默认设置)
    elif is_lora_weight and "visual." in name:
        param.requires_grad = True # 确保视觉部分的 LoRA 权重可训练
    
    # 确保基础模型权重（非 LoRA）是冻结的 (get_peft_model默认设置)
    elif not is_lora_weight:
        param.requires_grad = False

# 5. 验证可训练参数
print("="*50)
peft_model.print_trainable_parameters()
print("验证结果：所有可训练参数应仅包含 'visual.' 前缀和 'lora_' 后缀。")
print("="*50)

# ===============================================
# 6. 配置 Trainer (保持不变)
# ===============================================

# 配置训练参数
args = TrainingArguments(
    output_dir="/home/lu/cxc/DeepFake/Qwen3b/output",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=4,
    logging_steps=10,
    logging_first_step=5,
    num_train_epochs=3,
    save_steps=100,
    learning_rate=1e-3,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)
        
# 设置SwanLab回调
swanlab_callback = SwanLabCallback(
    project="Qwen2.5-VL-finetune",
    experiment_name="Qwen2.5-vl-FF++",
    config={
        "model": "Qwen2.5",
        "prompt": "You are a deep forgery expert, please help me judge whether the picture given is fake or not.",
        "train_data_number": len(train_dataset),
        "lora_rank": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    },
)

# 配置Trainer
trainer = Trainer(
    model=peft_model,
    args=args,
    train_dataset=train_dataset,
    # 确保你的 tokenizer 变量在此处是可用的
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback],
)

# 开启模型训练
trainer.train()