import torch, os
# 检查环境变量是否生效
print("CUDA_VISIBLE_DEVICES:", os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set'))

# 检查PyTorch看到的设备数量
print("Torch sees", torch.cuda.device_count(), "devices")

# 您的代码中是否有如下覆盖环境变量的语句？
# torch.cuda.set_device(0)  # 这会强制使用GPU 0，覆盖环境变量！