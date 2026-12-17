"""Run python prepare.py Training data. Keep Training alongside data."""
import argparse
import csv
import hashlib
import os
import random
from collections import defaultdict, Counter
from multiprocessing import Pool
from pathlib import Path
from model import rgb


def identify(path):
    im = rgb(path)
    return path, hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root, dest = args.source.resolve(), args.destination.resolve()
    if dest.exists():
        parser.error("Choose an unused destination")
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    paths = sorted(p for c in classes for p in (root/c).iterdir()
                   if p.is_file() and not p.name.startswith("."))
    if not paths:
        parser.error("Expected one subfolder per species")
    groups = defaultdict(list)
    with Pool(args.workers) as pool:
        for path, digest in pool.imap(identify, paths, chunksize=40):
            groups[digest].append(path)
    by_class = defaultdict(list)
    rows = []
    for digest, files in groups.items():
        if len({p.parent for p in files}) > 1:
            rows.extend(("conflict", p, digest) for p in files)
        else:
            by_class[files[0].parent.name].append((files[0], digest))
            rows.extend(("duplicate", p, digest) for p in files[1:])
    rng = random.Random(args.seed)
    for name in classes:
        items = by_class[name]
        if len(items) < 3:
            parser.error(f"Too few distinct images for {name}")
        rng.shuffle(items)
        n = max(1, round(.1 * len(items)))
        for split, subset in [("test", items[:n]), ("val", items[n:2*n]), ("train", items[2*n:])]:
            rows.extend((split, path, digest) for path, digest in subset)
    dest.mkdir(parents=True)
    with (dest/"manifest.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["status", "source", "prepared", "rgb_sha256"])
        for split, path, digest in rows:
            relative = path.relative_to(root)
            output = ""
            if split in ("train", "val", "test"):
                target = dest/split/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    target.symlink_to(os.path.relpath(path, target.parent))
                else:
                    target = target.with_name(path.name + ".png")
                    rgb(path).save(target)
                output = target.relative_to(dest)
            writer.writerow([split, relative, output, digest])
    print(len(classes), "classes", Counter(row[0] for row in rows))


if __name__ == "__main__":
    main()
