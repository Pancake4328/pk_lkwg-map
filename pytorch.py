import torch

# 1. 查看是否支持 CUDA（GPU）
print("CUDA 是否可用：", torch.cuda.is_available())

# 2. 查看当前 PyTorch 使用的设备
print("当前计算设备：", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# 3. 查看 CUDA 版本
print("CUDA 版本：", torch.version.cuda if torch.cuda.is_available() else "无")

# 4. 查看 torch 完整版本
print("Torch 版本：", torch.__version__)