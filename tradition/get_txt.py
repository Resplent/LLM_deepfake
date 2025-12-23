import os

# 定义路径和标签
fake_dir = '/data1/FF++_c23_3/train_fake'
real_dir = '/data1/FF++_c23_3/train_real'
real_dir2 = '/data1/FF++_c23_3/train_real_augmented'
output_file = 'train3.txt'

# 支持的图像文件扩展名
image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']

# # 收集fake图像路径 (标签为1)
fake_images = []
for root, dirs, files in os.walk(fake_dir):
    for file in files:
        if any(file.lower().endswith(ext) for ext in image_extensions):
            fake_images.append(os.path.join(root, file) + ' 1')

# 收集real图像路径 (标签为0)
real_images = []
for root, dirs, files in os.walk(real_dir):
    for file in files:
        if any(file.lower().endswith(ext) for ext in image_extensions):
            real_images.append(os.path.join(root, file) + ' 0')

for root, dirs, files in os.walk(real_dir2):
    for file in files:
        if any(file.lower().endswith(ext) for ext in image_extensions):
            real_images.append(os.path.join(root, file) + ' 0')

# 合并并打乱顺序（如果需要）
all_images = fake_images + real_images

# 写入文本文件
with open(output_file, 'w') as f:
    f.write('\n'.join(all_images))

print(f"成功生成标签文件: {output_file}, 共 {len(all_images)} 个图像")