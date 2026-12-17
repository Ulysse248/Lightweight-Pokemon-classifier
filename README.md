# Pokémon ID

Identify one Pokémon in a picture with a compact PyTorch classifier. Drop a file into the browser or paste a screenshot to see the five most likely species, their reference images, predicted probabilities and CPU inference time.

**1,010 species** · **5.9 MiB checkpoint** · **160 × 160 RGB input** · **Runs locally on CPU**

## Quick start

Download and extract the repository or clone it with Git. Open a terminal in the folder containing `best.pt`. Use Python 3.11 or 3.12 with standard library LZMA support.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

The app opens [localhost:8765](http://127.0.0.1:8765/). Keep the terminal open while you use it. Press **Ctrl+C** to stop. If the browser doesn't open, visit the link manually.

- **Choose**, **drop** or **paste** an image with ⌘V or Ctrl+V. Copy the image itself, not its URL.
- Use JPEG, PNG or WebP up to 20 MiB and 32 megapixels. Crop busy scenes around one Pokémon.
- The timer measures the CPU forward pass. It excludes decoding, resizing and browser rendering.

The included weights and reference thumbnails work offline after installation. The local Python server processes images in memory. Opening `index.html` alone won't start the classifier.

## Command line

Run these commands in the activated environment. On Windows you can replace `python` with `.\.venv\Scripts\python.exe`. Substitute your own image paths.

```bash
python predict.py best.pt photo.png
python predict.py best.pt first.jpg second.png --threshold 0.5
```

Each image produces one JSON object. Example from a Mienfoo image:

```json
{
  "image": "photo.png",
  "prediction": "0619_Mienfoo",
  "scores": {
    "0619_Mienfoo": 0.974533,
    "0296_Makuhita": 0.002617,
    "0840_Applin": 0.001547,
    "0107_Hitmonchan": 0.000707,
    "0611_Fraxure": 0.000558
  }
}
```

Scores are softmax probabilities across all 1,010 classes. Only the top five are shown. The optional threshold returns `unknown` when the highest score is below the cutoff. The model has no background class, so unrelated images can still receive confident predictions.

## Model and evaluation

MobileNetV3-Small uses global average pooling followed by dropout and a 576-to-1,010 linear layer. The model has **1,509,778 parameters**. Preprocessing applies EXIF orientation, composites transparency onto white, pads to a square while preserving aspect ratio, and normalizes RGB channels with ImageNet statistics.

| Held-out test metric | Score | Interpretation |
| --- | ---: | --- |
| Top-1 accuracy | **75.3%** | First prediction is correct |
| Top-5 accuracy | **87.2%** | Correct species appears among the five displayed |
| Macro recall | **74.3%** | Mean per-species recall, weighting each species equally |

The split uses 42,307 training images, 5,305 validation images and 5,305 test images. Exact RGB duplicates were removed and images with conflicting species labels were excluded. Related artwork may still appear across splits. Species with few examples have less reliable recall estimates.

### Benchmark or export

```bash
python benchmark.py --checkpoint best.pt --threads 1 --runs 200
python predict.py best.pt --export species.ts
python predict.py species.ts photo.png
```

The benchmark reports median and 95th-percentile latency for single-image inference using a frozen CPU model after 25 warm-up passes. Hardware and runtime affect these numbers. The export includes labels and input size. Only load trusted checkpoints.

## Optional training

Bring your own images in `Training/<species>/<filename>`, with at least three distinct images per class. Keep folder names such as `0619_Mienfoo` to match the bundled thumbnails. Files with the same stem and different extensions are compared by decoded pixels. Keep the source folder alongside the generated splits because preparation uses symbolic links. On Windows, creating links may require Developer Mode.

```bash
python prepare.py Training data
python train.py data --epochs 25 --batch 32
python train.py data --evaluate runs/best.pt
```

Training downloads ImageNet weights on the first run unless you use `--scratch`. The trainer saves the highest validation macro recall to `runs/best.pt`, leaving the bundled checkpoint intact. To use your own checkpoint in the interface, change the checkpoint path in `app.py` and restart the server.

## Project files

| File | Purpose |
| --- | --- |
| `best.pt` | Trained weights, ordered labels, architecture and input size |
| `app.py` · `index.html` | Local server, browser interface and embedded reference thumbnails |
| `model.py` · `predict.py` | Model definition, preprocessing, prediction and export |
| `benchmark.py` | CPU latency measurement |
| `prepare.py` · `train.py` · `smoke.py` | Dataset preparation, training and synthetic pipeline check |

## Credits

An independent fan project unaffiliated with Nintendo, Game Freak, Creatures or The Pokémon Company. Pokémon names and artwork belong to their respective owners. Reference images are drawn from the training collection. The full dataset is not included.
