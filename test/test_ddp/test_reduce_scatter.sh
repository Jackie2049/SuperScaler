nnodes=1
master_addr="192.168.0.20"
# master_addr="localhost"
node_rank=0

NCCL_SOCKET_IFNAME=eno12399np0  python -m torch.distributed.launch  --master_port 12355 \
    --nproc_per_node=2 \
    --nnodes=${nnodes} --node_rank=${node_rank}  \
    --master_addr=${master_addr} \
    test_reduce_scatter.py