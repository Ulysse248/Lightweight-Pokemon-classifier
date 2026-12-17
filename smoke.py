"""Exercise the CLI without any downloads or Pokémon data."""
from pathlib import Path
import tempfile
import runpy
import sys
import torch
from PIL import Image

torch.set_num_threads(1)


def run(script, *args):
    sys.argv = [script, *map(str, args)]
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for split in ["train", "val", "test"]:
        for color in ["red", "blue"]:
            d = root / split / color
            d.mkdir(parents=True)
            img = d / "example.png"
            Image.new("RGBA", (90, 50), color).save(img)
    pt, ts = root / "best.pt", root / "net.ts"
    args = [] if "--pretrained" in sys.argv else ["--scratch"]
    run("train.py", root, "--device", "cpu", "--epochs", 1, "--out", pt, *args)
    run("train.py", root, "--device", "cpu", "--evaluate", pt)
    run("predict.py", pt, img)
    run("predict.py", pt, "--export", ts)
    run("predict.py", ts, img)
    from model import load, transform, rgb
    x = transform(160)(rgb(img))[None]
    with torch.inference_mode():
        torch.testing.assert_close(load(pt)[0](x), torch.jit.load(str(ts))(x), atol=1e-4, rtol=1e-4)
