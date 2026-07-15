import torch

# GPU 部分（你原来的）
print(f"当前GPU是否可用:{torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"设备名:{torch.cuda.get_device_name(0)}")

# CPU 对应测试
print(f"CPU线程数:{torch.get_num_threads()}")
print(f"CPU是否支持MKL:{torch.backends.mkl.is_available()}")
print(f"PyTorch版本:{torch.__version__}")
print(f"默认设备:{'cuda' if torch.cuda.is_available() else 'cpu'}")

print(f"当前使用设备:{'GPU' if torch.cuda.is_available() else 'CPU'}")