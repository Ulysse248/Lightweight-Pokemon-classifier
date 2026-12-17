import argparse
from time import monotonic
from pathlib import Path
import torch
from tqdm import tqdm
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from model import build, load, rgb, transform


@torch.inference_mode()
def evaluate(net, batches, device):
    net.eval()
    truth, predictions = [], []
    for x, y in tqdm(batches, desc="Evaluating", leave=False, dynamic_ncols=True):
        truth.append(y)
        predictions.append(net(x.to(device)).cpu().topk(min(5, len(batches.dataset.classes))).indices)
    y, pred = torch.cat(truth), torch.cat(predictions)
    hits = pred.eq(y[:, None])
    recall = torch.bincount(y, weights=hits[:, 0].float()) / torch.bincount(y)
    print(f"top1={hits[:,0].float().mean():.3f} top{pred.size(1)}={hits.any(1).float().mean():.3f} macro_recall={recall.mean():.3f}")
    return recall.mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--arch", choices=["small", "large"], default="small")
    p.add_argument("--size", type=int, default=160)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/best.pt"))
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--evaluate", help="checkpoint to evaluate on data/test")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    def batches(split):
        data = ImageFolder(a.data / split, transform(a.size, split == "train"), loader=rgb)
        return DataLoader(data, batch_size=a.batch, shuffle=split == "train", num_workers=a.workers)

    if a.evaluate:
        net, labels, a.size = load(a.evaluate)
        test = batches("test")
        if labels != test.dataset.classes:
            p.error("test labels differ from checkpoint")
        evaluate(net.to(a.device), test, a.device)
        return
    train, val = batches("train"), batches("val")
    labels = train.dataset.classes
    if len(labels) < 2 or labels != val.dataset.classes:
        p.error("train and val need the same two or more class folders")
    net = build(len(labels), a.arch, not a.scratch).to(a.device)
    opt = torch.optim.AdamW([
        dict(params=net.features.parameters(), lr=.001 if a.scratch else .0003),
        dict(params=net.classifier.parameters(), lr=.003)])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    best = -1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        net.train()
        total_loss = torch.zeros((), device=a.device)
        seen = 0
        next_display = 0
        with tqdm(total=len(train), desc=f"Epoch {epoch+1}/{a.epochs}",
                  dynamic_ncols=True, unit="batch", mininterval=0.3,
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}{postfix} [{elapsed} ETA {remaining}]") as bar:
            for x, y in train:
                opt.zero_grad(set_to_none=True)
                loss = criterion(net(x.to(a.device)), y.to(a.device))
                loss.backward()
                opt.step()
                seen += len(y)
                total_loss += loss.detach() * len(y)
                if bar.n + 1 == bar.total or monotonic() >= next_display:
                    next_display = monotonic() + bar.mininterval
                    bar.set_postfix_str(f"loss={total_loss.item()/seen:.4f}", refresh=False)
                bar.update()
        scheduler.step()
        print(f"epoch {epoch+1}/{a.epochs}", end=" ")
        score = evaluate(net, val, a.device)
        if score > best:
            best = score
            torch.save(dict(state=net.state_dict(), labels=labels, arch=a.arch,
                            size=a.size, macro_recall=best), a.out)


if __name__ == "__main__":
    main()
