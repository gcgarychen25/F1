import os, time, torch, torch.distributed as dist
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
r = dist.get_rank()
t0 = time.perf_counter()
x = torch.ones(1024 * 1024, dtype=torch.bfloat16, device="cuda") * (r + 1)
dist.broadcast(x, src=0)
dist.all_reduce(x)
torch.cuda.synchronize()
if r in (0, 4):
    print(f"NCCL_PASS rank={r} val={x[0].item()} elapsed={time.perf_counter()-t0:.3f}s", flush=True)
dist.destroy_process_group()
