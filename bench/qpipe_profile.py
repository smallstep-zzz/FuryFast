"""Where does quantization time go: network vs CPU? usage: python qpipe_profile.py   (no NPU needed)"""
import sys, time, threading, os
sys.path.insert(0, "/root/dongjin/fastbench")
import torch
import qwen4_port as P
import qwen4_native as N
LM = P.LM
name = f"{LM}layers.20.mlp.experts.gate_up_proj"      # 1 GiB bf16
# 1) network: same tensor fetched in N parallel ranges
n, h = P._header(P._idx[name]); hh = h[name]; a, b = hh["data_offsets"]; shard = P._idx[name]
for threads in (1, 4, 16):
    part = (b - a) // threads
    t0 = time.time()
    ths = [threading.Thread(target=lambda i=i: P._get(shard, f"bytes={8 + n + a + i * part}-{8 + n + a + (i + 1) * part - 1}")) for i in range(threads)]
    [t.start() for t in ths]; [t.join() for t in ths]
    dt = time.time() - t0
    print(f"network {threads:2d} threads: {part * threads / dt / 2**20:.0f} MiB/s", flush=True)
# 2) quantize CPU: int8 per-channel on that tensor, 1/4/10 torch threads; report cpu-time/wall (utilisation)
w = P.fetch(name)
for th in (1, 4, 10, 24):
    torch.set_num_threads(th)
    t0, c0 = time.time(), time.process_time()
    N.q8c(w)
    wall, cpu = time.time() - t0, time.process_time() - c0
    print(f"quantize {th:2d} torch threads: {wall:.2f}s wall, cpu/wall={cpu / wall:.1f}", flush=True)
# 3) several quantizations on Python threads at once (GIL check)
torch.set_num_threads(2)
t0, c0 = time.time(), time.process_time()
ths = [threading.Thread(target=lambda: N.q8c(w)) for _ in range(8)]
[t.start() for t in ths]; [t.join() for t in ths]
wall, cpu = time.time() - t0, time.process_time() - c0
print(f"8 python threads x 2 torch threads: {wall:.2f}s wall (8 jobs), cpu/wall={cpu / wall:.1f}", flush=True)
