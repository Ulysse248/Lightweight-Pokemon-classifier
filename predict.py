import argparse
import json
import torch
from model import load, freeze, transform, rgb

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("images", nargs="*")
p.add_argument("--export", help="write frozen CPU model with metadata")
p.add_argument("--threshold", type=float, default=0)
a = p.parse_args()
torch.set_num_threads(1)
if not 0 <= a.threshold <= 1 or not (a.images or a.export):
    p.error("provide images or --export and use a threshold in [0,1]")
if a.checkpoint.endswith(".ts"):
    extra = {"metadata.json": ""}
    net = torch.jit.load(a.checkpoint, map_location="cpu", _extra_files=extra)
    meta = json.loads(extra["metadata.json"])
    labels, size = meta["labels"], meta["size"]
else:
    net, labels, size = load(a.checkpoint)
    if a.export:
        net = freeze(net, size)
if a.export:
    torch.jit.save(net, a.export, _extra_files={"metadata.json": json.dumps(dict(labels=labels, size=size))})
prepare = transform(size)
with torch.inference_mode():
    for path in a.images:
        x = prepare(rgb(path)).unsqueeze(0).contiguous(memory_format=torch.channels_last)
        scores, ids = net(x)[0].softmax(0).topk(min(5, len(labels)))
        ranked = {labels[i]: round(v, 6) for i, v in zip(ids.tolist(), scores.tolist())}
        print(json.dumps(dict(image=path, prediction=labels[ids[0]] if scores[0] >= a.threshold else "unknown", scores=ranked)))
