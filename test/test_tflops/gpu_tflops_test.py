import torch
import time

start_time_ = time.time()
torch.cuda.synchronize()
torch.cuda.set_device(0)
typ = torch.bfloat16  #数据精度
n = 1024 * 32
a = torch.randn(n, n).type(typ).cuda()
b = torch.randn(n, n).type(typ).cuda()

start_time = time.time()
torch.cuda.synchronize()
for _ in range(10):
    torch.matmul(a, b)
torch.cuda.synchronize()
end_time = time.time()

print(f"TFLOPs : {2 * n * n * n * 10 / (end_time - start_time) / 1e12}")
print(f"totol compute time (s) = {(end_time - start_time)}")
torch.cuda.synchronize()
end_time_ = time.time()

print(f"totol time (s) = {(end_time_ - start_time_)}")