import torch
import torch.distributed as dist
import os

# def init_process(rank, size, fn, backend='nccl'):
#     """ Initialize the distributed environment. """
#     os.environ['MASTER_ADDR'] = 'localhost'
#     os.environ['MASTER_PORT'] = '12355'
#     dist.init_process_group(backend, rank=rank, world_size=size)
#     fn(rank, size)

def all_reduce(rank):
    """ Perform all-reduce operation. """
    tensor = torch.ones(10).cuda(rank)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f'Rank {rank} has data {tensor}')
    print("Result: ", tensor)

def run(rank, size):
    """ Run the all-reduce operation across multiple GPUs. """
    for i in range(size):
        if rank == i:
            all_reduce(rank)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    world_size = int(os.getenv('WORLD_SIZE', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, world_size)