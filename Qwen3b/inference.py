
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

test_josn = "/home/lu/cxc/DeepFake/Qwen3b/data_test_fake.json"

os.environ["TOKENIZERS_PARALLELISM"] = "false"
tokenizer = AutoTokenizer.from_pretrained("/data1/cxc/Qwen/qwen2.5_vl_3b")
processor = AutoProcessor.from_pretrained("/data1/cxc/Qwen/qwen2.5_vl_3b", use_fast=True)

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


# 加载 Qwen2.5-VL-7B-Instruct
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/data1/cxc/Qwen/qwen2.5_vl_3b",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

val_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=True,  # 训练模式
    r=64,  # Lora 秩
    lora_alpha=16,  # Lora alaph，具体作用参见 Lora 原理  W' = W + alpha/r * BA
    lora_dropout=0.05,  # Dropout 比例
    bias="none",
)

# 获取测试模型
val_peft_model = PeftModel.from_pretrained(model, model_id="/home/lu/cxc/DeepFake/Qwen3b/output_3/91+", config=val_config)

# 读取测试数据
with open(test_josn, "r") as f:
    test_dataset = json.load(f)



# 设置SwanLab回调
swanlab_callback = SwanLabCallback(
    project="Qwen2.5-VL-finetune",
    experiment_name="Qwen2.5-vl-FF++_3b",
    config={
        "model": "Qwen2.5",
        
        "prompt": "You are a deep forgery expert, please help me judge whether the picture given is fake or not. Further, can you tell me the level of confidence in your judgment and the basis for your judgment",
        "test_data_number": len(test_dataset),
        "lora_rank": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
    },
)
swanlab.init()

test_image_list = []
fake_num = 0
real_num = 0
for item in tqdm(test_dataset):
    input_image_prompt = item["conversations"][0]["value"]
    # 去掉前后的<|vision_start|>和<|vision_end|>
    origin_image_path = input_image_prompt.split("<|vision_start|>")[1].split("<|vision_end|>")[0]
    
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
    
    response = predict(messages, val_peft_model)
    messages.append({"role": "assistant", "content": f"{response}"})
    print(messages[-1])
    if 'fake' in messages[-1]['content']:
        fake_num += 1
    if 'real' in messages[-1]['content']:
        real_num += 1

    test_image_list.append(swanlab.Image(origin_image_path, caption=response))
print(real_num, " , " , fake_num)
swanlab.log({"Prediction": test_image_list})

# 在Jupyter Notebook中运行时要停止SwanLab记录，需要调用swanlab.finish()
swanlab.finish()
