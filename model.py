import torch
from torch import nn
from torchvision import models, transforms as T
from PIL import Image, ImageOps


def build(classes, arch="small", pretrained=False):
    factory = {"small": models.mobilenet_v3_small, "large": models.mobilenet_v3_large}[arch]
    net = factory(weights="DEFAULT" if pretrained else None)
    width = net.classifier[0].in_features
    net.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(width, classes))
    return net


def load(path):
    info = torch.load(path, map_location="cpu", weights_only=True)
    net = build(len(info["labels"]), info["arch"])
    net.load_state_dict(info["state"])
    return net.eval(), info["labels"], info["size"]


def rgb(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A"))
        return bg


class Square:
    def __init__(self, size):
        self.size = size

    def __call__(self, im):
        return ImageOps.pad(im, (self.size, self.size), color="white")


def transform(size, train=False):
    steps = [Square(size)]
    if train:
        steps += [T.RandomHorizontalFlip(), T.RandomAffine(
            10, translate=(.06, .06), scale=(.8, 1.05),
            interpolation=T.InterpolationMode.BILINEAR, fill=255),
            T.ColorJitter(.15, .15, .12)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(
        [.485, .456, .406], [.229, .224, .225])])


@torch.inference_mode()
def freeze(net, size):
    net.eval().to(memory_format=torch.channels_last)
    x = torch.zeros(1, 3, size, size).contiguous(memory_format=torch.channels_last)
    frozen = torch.jit.freeze(torch.jit.trace(net, x))
    torch.testing.assert_close(frozen(x), net(x), atol=1e-4, rtol=1e-4)
    return frozen
