import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def reduce(rank, size):
    """ Perform reduce operation. """
    tensor = torch.tensor([rank + 1.0]).cuda(rank)
    dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
    
    if rank == 0:
        print(f'Rank {rank} has reduced data {tensor}')

def run(rank, size):
    """ Run the reduce operation across multiple GPUs. """
    for i in range(size):
        if rank == i:
            reduce(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
