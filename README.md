# Pokémon ID

Identify one Pokémon in a picture with a compact PyTorch classifier. Drop a file into the browser or paste a screenshot to see the five most likely species, their reference images, predicted probabilities and CPU inference time.

**1,010 species** · **5.9 MiB checkpoint** · **160 × 160 RGB input** · **Runs locally on CPU**

## [Try Pokémon ID in your browser](https://ulysse248.github.io/Lightweight-Pokemon-classifier/)

Drop, paste or choose an image. Drag a rectangle around one Pokémon, then press **Identify crop**. Move the rectangle or resize it by its corners. To use the whole image, press **Use full image**. **Reset** removes the selection. On the results screen, **Edit crop** returns to the same image. The site downloads the model and ONNX Runtime Web automatically. Images stay on your device. Use a current browser with WebAssembly SIMD support. No Python installation is needed for the hosted version.

The timer measures the model run only. Browser resizing can produce slightly different scores and rankings from Pillow. The test metrics below refer to the PyTorch pipeline.

## Run locally with Python

### Clone the repository

Open a terminal in the directory where you want to keep the project. Run these commands on macOS, Linux or Windows:

```bash
git clone https://github.com/Ulysse248/Lightweight-Pokemon-classifier.git
cd Lightweight-Pokemon-classifier
```

The trained model (`best.pt`) is included. Continue with the setup for your operating system from this folder.

### macOS and Linux

Use [pyenv](https://github.com/pyenv/pyenv#installation) with [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv#installation). If you already have both configured, skip to the project setup.

On macOS with Homebrew and zsh, run these commands once in a new terminal:

```bash
brew install pyenv pyenv-virtualenv xz
echo 'eval "$(pyenv init - zsh)"' >> ~/.zshrc
echo 'eval "$(pyenv virtualenv-init -)"' >> ~/.zshrc
exec zsh
```

On Linux, follow the installation links above and install the Python build dependencies first, including `liblzma-dev` on Debian or Ubuntu.

**Project setup** — run once from the repository root.

```bash
pyenv install -s 3.12.11
pyenv virtualenv 3.12.11 pokemon-classifier
pyenv local pokemon-classifier
python -c "import lzma; print('LZMA ready')"
python -m pip install -r requirements.txt
python app.py
```

The local selection is saved in `.python-version`, which Git ignores. Next time, open the project folder in your terminal and run `python app.py`.

If the LZMA check fails, install the XZ development libraries before building Python. Use a fresh Python version and environment name in the setup commands. An existing Python build will be reused by `pyenv install -s`.

### Windows PowerShell

Install [pyenv-win](https://github.com/pyenv-win/pyenv-win#installation), reopen PowerShell and run the following in the project folder. This installs packages directly into the selected Python version, so other projects using that version will share them.

```powershell
pyenv install 3.12.10
pyenv local 3.12.10
python -m pip install -r requirements.txt
python app.py
```

### Using the app

Both interfaces follow **Choose image → Crop → Results**. The app waits for **Identify crop** or **Use full image** before running the classifier.

The app uses port 8765 by default and automatically selects a free port if needed. Keep the terminal open while you use it. Press **Ctrl+C** to stop. If the browser doesn't open, open the URL printed in your terminal.

- **Choose**, **drop** or **paste** an image with ⌘V or Ctrl+V. Copy the image itself, not its URL.
- Use JPEG, PNG or WebP up to 20 MiB and 32 megapixels. Crop busy scenes around one Pokémon.
- The timer measures the CPU forward pass. It excludes decoding, resizing and browser rendering.

The included weights and reference thumbnails work offline after installation. The local Python server processes images in memory. Opening `index.html` alone won't start the classifier.

## Command line

Run these commands from the repository root after setup. Substitute your own image paths.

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
| `app.py` · `docs/` | Local PyTorch server and shared three-step browser interface |
| `model.py` · `predict.py` | Model definition, preprocessing, prediction and export |
| `benchmark.py` | CPU latency measurement |
| `prepare.py` · `train.py` · `smoke.py` | Dataset preparation, training and synthetic pipeline check |

## Browser deployment

The static site lives in `docs/`. To preview it locally, run `python -m http.server 8080 --bind 127.0.0.1 --directory docs` and open [localhost:8080](http://127.0.0.1:8080/).

In GitHub Settings → Pages, select **Deploy from a branch**, choose **main** and **/docs**, then save. Future pushes to this folder publish updates. No build step or Python server is needed on GitHub.

To regenerate the ONNX file after replacing `best.pt` with a checkpoint using the same ordered labels, run the following in the Python environment:

```bash
python -m pip install onnx==1.17.0
python export_web.py
```

Commit the resulting `docs/model.onnx`. The app uses single-threaded WebAssembly. ONNX Runtime Web 1.22.0 and its license and third-party notices are bundled under `docs/vendor/`.

## Credits

An independent fan project unaffiliated with Nintendo, Game Freak, Creatures or The Pokémon Company. Pokémon names and artwork belong to their respective owners. Reference images are drawn from the training collection. The full dataset is not included.
