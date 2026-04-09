import torch
import time
import torch.distributed as dist


# NCCL_SOCKET_IFNAME=bond0 NCCL_IB_DISABLE=1 python test_all_gather_time.py
# NCCL_SOCKET_IFNAME=enp177s0f0np0 NCCL_IB_DISABLE=1 python test_all_gather_time.py
if __name__ == '__main__':
	torch.cuda.set_device(0)
	dist.init_process_group(backend='nccl', world_size=2, rank=1, init_method='tcp://10.119.46.62:19426')
	print('rank: ', dist.get_rank())
    # dist.init_process_group(backend='nccl', world_size=2, rank=1, init_method='tcp://192.168.0.25:19426')
	device = torch.device("cuda:0")
	batch_size = 10
	d_model = 512
	
	time_cost = []
	for seq_len in range(10, 300, 10):
		print('seq_len: ', seq_len)
		data = torch.randn([batch_size, seq_len, 3, d_model], dtype=torch.float16, device=device)
		data_list = [torch.zeros_like(data, device=device) for _ in range(dist.get_world_size())]
		
		_time_cost_ = []
		for _ in range(10):
			torch.cuda.synchronize(device)
			start = time.monotonic()
			# print("start")
			dist.all_gather(data_list, data)
			# dist.send(data, dst=1)
			# print("end")
			torch.cuda.synchronize(device)
			end = time.monotonic()
			_time_cost_.append(end-start)
		time_cost.append([seq_len, sum(_time_cost_[-5: ])/len(_time_cost_[-5: ]), _time_cost_[-5: ]])
		print('seq_len: {}, avg time: {}'.format(seq_len, sum(_time_cost_[-5: ])/len(_time_cost_[-5: ])))
		# raise

	# with open('test_all_gather_time_bond0_IBDISABLE_sned=seqlen.txt', 'w') as file:
	# 	file.write('seq_len\ttime\tlast 5 time\n')
	# 	for item in time_cost:
	# 		file.write(f"{item[0]}\t{item[1]}\t{item[2]}\n")
