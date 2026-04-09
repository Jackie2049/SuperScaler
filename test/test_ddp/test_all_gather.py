import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def all_gather(rank, size):
    """ Perform all-gather operation. """
    tensor = torch.tensor([rank + 1]).cuda(rank)
    gather_list = [torch.zeros(1,dtype=torch.int64).cuda(rank) for _ in range(size)]
    dist.all_gather(gather_list, tensor)
    
    print(f'Rank {rank} has gathered data {gather_list}')

def run(rank, size):
    """ Run the all-gather operation across multiple GPUs. """
    for i in range(size):
        if rank == i:
            all_gather(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, 2)
