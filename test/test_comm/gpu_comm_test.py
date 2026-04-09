import os
import torch
import torch.distributed as dist
import time

def run(rank, world_size):
    #两个数据都需要测
    # datasize = 805306368 
    datasize = 655427633

    dist.init_process_group(backend='nccl')

    torch.cuda.set_device(rank)
    if(rank == 0):
        print(f" datasize (MB): {datasize*2/1024/1024} ")     
    send_tensor = torch.ones(datasize , dtype=torch.bfloat16).cuda(rank) #可改成torch.half
    tensor_list = [torch.zeros(datasize , dtype=torch.bfloat16).cuda(rank) for _ in range(world_size)] #可改成torch.half
    max_memory_allocated = torch.cuda.max_memory_allocated(device=rank)
    torch.cuda.synchronize()
    if(rank == 0):
        print(f"rank { rank } : before all_gather max_memory_allocated (MB): {max_memory_allocated/1024/1204}")

    dist.all_gather(tensor_list, send_tensor)
    torch.cuda.synchronize()
    if(rank == 0):
        max_memory_allocated = torch.cuda.max_memory_allocated(device=rank)
        print(f"rank { rank } : after all_gather max_memory_allocated (MB): {max_memory_allocated/1024/1204}")

def run_profile():
    local_rank = int(os.getenv('LOCAL_RANK', 0))
    world_size = int (os.getenv("WORLD_SIZE",0))
    run(local_rank,world_size)
if __name__ == "__main__":

    start_profiling_time = time.time()
    run_profile()