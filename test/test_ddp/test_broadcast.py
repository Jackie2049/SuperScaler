import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def broadcast(rank, size):
    """ Perform broadcast operation. """
    tensor = torch.zeros(10).cuda(rank)
    if rank == 0:
        tensor += 1  # Initialize tensor on rank 0
    dist.broadcast(tensor, src=0)
    print(f'Rank {rank} has data {tensor}')

def run(rank, size):
    """ Run the broadcast operation across multiple GPUs. """
    for i in range(size):
        if rank == i:
            broadcast(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, 2)