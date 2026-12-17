"""Run python app.py alongside best.pt and model.py."""
import errno
import io
import json
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image
from model import load, rgb, transform

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
net, labels, size = load(ROOT / "best.pt")
prepare = transform(size)


@torch.inference_mode()
def classify(raw, crop=None):
    stream = io.BytesIO(raw)
    with Image.open(stream) as im:
        if im.width * im.height > 32_000_000:
            raise ValueError("Too many pixels")
    stream.seek(0)
    image = rgb(stream)
    if crop:
        left, top, width, height = map(int, crop.split(","))
        if not (0 <= left < left + width <= image.width and
                0 <= top < top + height <= image.height):
            raise ValueError("Invalid crop")
        image = image.crop((left, top, left + width, top + height))
    x = prepare(image).unsqueeze(0)
    start = time.perf_counter_ns()
    logits = net(x)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    scores, ids = logits[0].softmax(0).topk(min(5, len(labels)))
    return dict(ms=elapsed, predictions=[[labels[i], p] for i, p in zip(ids.tolist(), scores.tolist())])


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        docs = ROOT / "docs"
        path = self.path.partition("?")[0]
        if path in ("/", "/index.html"):
            page = (docs / "index.html").read_text(encoding="utf-8")
            page = page.replace('<html lang="en">', '<html lang="en" data-pytorch>')
            page = page.replace('<script src="vendor/ort.wasm.min.js"></script>', '')
            return self.send(page.encode(), "text/html; charset=utf-8")
        types = {"/inference.js": "text/javascript; charset=utf-8",
                 "/tiles.json": "application/json", "/tiles.webp": "image/webp"}
        if path not in types:
            return self.send_error(404)
        self.send((docs / path[1:]).read_bytes(), types[path])

    def do_POST(self):
        if self.path != "/predict" or self.headers.get("X-Local") != "1":
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 20 * 1024**2:
                raise ValueError()
            data = classify(self.rfile.read(n), self.headers.get("X-Crop"))
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            return self.send(b'{"error":"Choose a readable image under 20 MB and 32 megapixels."}', status=400)
        self.send(json.dumps(data).encode())


if __name__ == "__main__":
    with torch.inference_mode():
        net(torch.zeros(1, 3, size, size))
    try:
        server = HTTPServer(("127.0.0.1", 8765), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        server = HTTPServer(("127.0.0.1", 0), Handler)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, "  Press Ctrl+C to stop.", flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
