import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def gather(rank, size):
    """ Perform gather operation. """
    tensor = torch.tensor([rank + 1]).cuda(rank)
    print(f'Rank {rank} has data {tensor}')
    print("torch.dytype:", tensor.dtype)
    gather_list = [torch.zeros(1, dtype=torch.int64).cuda(rank) for _ in range(size)] if rank == 0 else None
    dist.gather(tensor, gather_list, dst=0)
    if rank == 0:
        print(f'Rank {rank} has gathered data {gather_list}')

def run(rank, size):
    """ Run the gather operation across multiple GPUs. """
    gather(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, 2)