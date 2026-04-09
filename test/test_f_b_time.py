import torch
import torch_npu
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import time
torch.npu.set_device("npu:0")
class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()
        self.fc = nn.Linear(1024, 1024)

    def forward(self, x):
        x = self.fc(x)
        return x


net = Net()

input = Variable(torch.randn(1024, 1024),requires_grad=True)

forward_sum = 0
backward_sum = 0
for i in range(0,50):
    out = net(input)
    backward_start = time.time()
    net.zero_grad()
    out.backward(torch.randn(1024, 1024))
    backward_end = time.time()

for j in range(0,100):
    torch.npu.synchronize()
    forward_start = time.time()
    out = net(input)
    torch.npu.synchronize()
    backward_start = time.time()

    net.zero_grad()
    out.backward(torch.randn(1024, 1024))
    torch.npu.synchronize()
    backward_end = time.time()
    forward_sum += backward_start-forward_start
    backward_sum += backward_end-backward_start

print(f'forward: {forward_sum/100}')
print(f'backward: {backward_sum/100}')
time.sleep(100)