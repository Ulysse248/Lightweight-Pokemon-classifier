import argparse
from statistics import median
from time import perf_counter_ns
import torch
from model import build, freeze, load

p = argparse.ArgumentParser()
p.add_argument("--checkpoint")
p.add_argument("--classes", type=int, default=1024)
p.add_argument("--arch", choices=["small", "large"], default="small")
p.add_argument("--sizes", type=int, nargs="+", default=[128, 160, 192, 224])
p.add_argument("--threads", type=int, default=1)
p.add_argument("--runs", type=int, default=200)
a = p.parse_args()
torch.set_num_threads(a.threads)
if a.checkpoint:
    net, labels, size = load(a.checkpoint)
    a.sizes = [size]
else:
    net = build(a.classes, a.arch)
print(sum(t.numel() for t in net.parameters()), "parameters")
with torch.inference_mode():
    for s in a.sizes:
        model = freeze(net, s)
        x = torch.randn(1, 3, s, s).contiguous(memory_format=torch.channels_last)
        for _ in range(25):
            model(x)
        times = []
        for _ in range(a.runs):
            start = perf_counter_ns()
            model(x)
            times.append((perf_counter_ns() - start) / 1e6)
        print(f"{s}px CPU median {median(times):.2f} ms p95 {sorted(times)[int(.95*len(times))]:.2f} ms")
