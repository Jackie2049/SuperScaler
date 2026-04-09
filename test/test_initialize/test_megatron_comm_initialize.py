# a simple python to test the mechanism of initialize_model_parallel


def initialize_model_parallel(tensor_model_parallel_size_=1,
                              pipeline_model_parallel_size_=1,
                              virtual_pipeline_model_parallel_size_=None,world_size=16):
    """
    Initialize model data parallel groups.

    Arguments:
        tensor_model_parallel_size: number of GPUs used to parallelize model tensor.
        pipeline_model_parallel_size: number of GPUs used to parallelize model pipeline.

    Let's say we have a total of 16 GPUs denoted by g0 ... g15 and we
    use 2 GPUs to parallelize the model tensor, and 4 GPUs to parallelize
    the model pipeline. The present function will
    create 8 tensor model-parallel groups, 4 pipeline model-parallel groups
    and 8 data-parallel groups as:
        8 data_parallel groups:
            [g0, g2], [g1, g3], [g4, g6], [g5, g7], [g8, g10], [g9, g11], [g12, g14], [g13, g15]
        8 tensor model-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7], [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        4 pipeline model-parallel groups:
            [g0, g4, g8, g12], [g1, g5, g9, g13], [g2, g6, g10, g14], [g3, g7, g11, g15]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """

    tensor_model_parallel_size = min(tensor_model_parallel_size_, world_size) # in example ,this is 2
    pipeline_model_parallel_size = min(pipeline_model_parallel_size_, world_size)# in example ,this is 4
    assert world_size % (tensor_model_parallel_size * pipeline_model_parallel_size) == 0
    data_parallel_size = world_size // (tensor_model_parallel_size * # in example ,this is 2
                                        pipeline_model_parallel_size)

    num_tensor_model_parallel_groups = world_size // tensor_model_parallel_size # in example ,this is 8
    num_pipeline_model_parallel_groups = world_size // pipeline_model_parallel_size # in example ,this is 4
    num_data_parallel_groups = world_size // data_parallel_size # in example ,this is 8



    # rank = torch.distributed.get_rank()

    # Build the data-parallel groups.
    # global _DATA_PARALLEL_GROUP
    # assert _DATA_PARALLEL_GROUP is None, \
        # 'data parallel group is already initialized'
    all_data_parallel_group_ranks = []
    for i in range(pipeline_model_parallel_size): # 4
        start_rank = i * num_pipeline_model_parallel_groups # [0, 4, 8, 12]
        end_rank = (i + 1) * num_pipeline_model_parallel_groups # [4, 8, 12, 16]
        for j in range(tensor_model_parallel_size):# 2
            ranks = range(start_rank + j, end_rank,
                          tensor_model_parallel_size)# [0, 2], [1, 3], [4, 6], [5, 7], [8, 10], [9, 11], [12, 14] [13, 15]
            all_data_parallel_group_ranks.append(list(ranks))#
            # group = torch.distributed.new_group(ranks)
            # if rank in ranks:
            #     _DATA_PARALLEL_GROUP = group

    # Build the model-parallel groups.
    # global _MODEL_PARALLEL_GROUP
    # assert _MODEL_PARALLEL_GROUP is None, \
    #     'model parallel group is already initialized'
    for i in range(data_parallel_size): # 2
        ranks = [data_parallel_group_ranks[i]
                 for data_parallel_group_ranks in all_data_parallel_group_ranks] # rank = 0, 1, 4, 5, 8, 9, 12, 13 ,  2, 3, 6, 7, 10, 11, 14, 15 
        print(f"model_parallel_group_{i}:", list(ranks))
        # group = torch.distributed.new_group(ranks) #[ 0, 1, 4, 5, 8, 9, 12, 13] , [2, 3, 6, 7, 10, 11, 14, 15]
        # if rank in ranks:
        #     _MODEL_PARALLEL_GROUP = group

    # Build the tensor model-parallel groups.
    # global _TENSOR_MODEL_PARALLEL_GROUP
    # assert _TENSOR_MODEL_PARALLEL_GROUP is None, \
    #     'tensor model parallel group is already initialized'
    for i in range(num_tensor_model_parallel_groups): # 8
        ranks = range(i * tensor_model_parallel_size, 
                      (i + 1) * tensor_model_parallel_size) # [0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13], [14, 15]

        print(f"tensor_model_parallel_group_{i}:", list(ranks))
        # group = torch.distributed.new_group(ranks)
        # if rank in ranks:
        #     _TENSOR_MODEL_PARALLEL_GROUP = group

    # Build the pipeline model-parallel groups and embedding groups
    # (first and last rank in each pipeline model-parallel group).
    # global _PIPELINE_MODEL_PARALLEL_GROUP
    # global _PIPELINE_GLOBAL_RANKS
    # assert _PIPELINE_MODEL_PARALLEL_GROUP is None, \
    #     'pipeline model parallel group is already initialized'
    # global _EMBEDDING_GROUP
    # assert _EMBEDDING_GROUP is None, \
    #     'embedding group is already initialized'
    for i in range(num_pipeline_model_parallel_groups): # 4
        ranks = range(i, world_size,
                      num_pipeline_model_parallel_groups) # [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
        print(f"pipeline_model_parallel_group_{i}:", list(ranks))
        # group = torch.distributed.new_group(ranks)
        # if rank in ranks:
            # _PIPELINE_MODEL_PARALLEL_GROUP = group
            # _PIPELINE_GLOBAL_RANKS = ranks
        # Setup embedding group (to exchange gradients between
        # first and last stages).
        if len(ranks) > 1:
            embedding_ranks = [ranks[0], ranks[-1]] # [0, 12], [1, 13], [2, 14], [3, 15]
        else:
            embedding_ranks = ranks
        print(f"embedding_group_{i}:", embedding_ranks)
        # group = torch.distributed.new_group(embedding_ranks)
        # if rank in embedding_ranks:
        #     _EMBEDDING_GROUP = group

if __name__ == "__main__":
    initialize_model_parallel(tensor_model_parallel_size_=2,
                              pipeline_model_parallel_size_=4,
                              world_size=16)
