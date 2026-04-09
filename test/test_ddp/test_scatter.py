import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def scatter(rank, size):
    tensor = torch.arange(2, dtype=torch.int64) + 1 + 2 * rank
    tensor=tensor.to(rank)
    print('before scatter',' Rank ', rank, ' has data ', tensor)
    if rank == 0:
        scatter_list = [torch.tensor([0,0]).cuda(rank), torch.tensor([1,1]).cuda(rank)]
        print('scater list:', scatter_list)
        dist.scatter(tensor, src = 0, scatter_list=scatter_list)
    else:
        dist.scatter(tensor, src = 0)
    print('after scatter',' Rank ', rank, ' has data ', tensor)

def run(rank, size):
    """ Run the scatter operation across multiple GPUs. """
    for i in range(size):
        if rank == i:
            scatter(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, 2)