import torch
import torch.distributed as dist
import os

def init_process(rank, size, fn, backend='nccl'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)

def reduce_scatter(rank, size):
    """ Perform reduce-scatter operation. """
    input_tensor = torch.tensor([rank + 1.0] * size,dtype=torch.int64).cuda(rank)
    print(f'Rank {rank} has data {input_tensor}')
    output_tensor = torch.zeros(size // size,dtype=torch.int64).cuda(rank)
    print(f'Rank {rank} has output data {output_tensor}')
    dist.reduce_scatter_tensor(output_tensor, input_tensor, op=dist.ReduceOp.SUM)
    print(f'Rank {rank} has reduced-scattered data {output_tensor}')

def run(rank, size):
    """ Run the reduce-scatter operation across multiple GPUs. """
    reduce_scatter(rank, size)

if __name__ == "__main__":
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    print(local_rank)
    # DDP：DDP backend初始化
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')  # nccl是GPU设备上最快、最推荐的后端
    run(local_rank, 2)