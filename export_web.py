"""Rebuild the browser model with PyTorch 2.8 and onnx==1.17.0."""
import json
from pathlib import Path
import onnx
import torch
from model import load

root = Path(__file__).resolve().parent
docs = root / "docs"
net, labels, size = load(root / "best.pt")
tiles = json.loads((docs / "tiles.json").read_text())
if labels != tiles:
    raise ValueError("Update the thumbnail sheet and tiles.json to match the checkpoint first.")
torch.set_num_threads(1)
target = docs / "model.onnx"
torch.onnx.export(net, torch.zeros(1, 3, size, size), str(target),
                  input_names=["image"], output_names=["logits"],
                  opset_version=17, dynamo=False)
onnx.checker.check_model(str(target))
print(f"Verified {target.name} with {len(labels)} classes at {size}px")
