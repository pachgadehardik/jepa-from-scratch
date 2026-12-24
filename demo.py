"""See what the trained model learned, without training anything: which pictures does it think look alike?

    python demo.py                         # one test image of each kind
    python demo.py --image my_photo.jpg    # your own photos
    python demo.py --ckpt runs/cifar10_vit_tiny/ckpt.pt    # a model you trained on CIFAR-10

The encoder turns every picture into 192 numbers. Pictures with similar numbers look alike to the model. Nobody told it
what a cat or a truck is: the names printed below come from CIFAR-10 and are only used to check it.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import datasets
from torchvision.transforms.functional import normalize, pil_to_tensor

from jepa.data import STATS
from train import best_device, build_models

MODEL = "https://github.com/pachgadehardik/jepa-from-scratch/releases/download/v1.0.0/cifar10_vit_tiny-a57482c8.pt"
CLASSES = "airplane car bird cat deer dog frog horse ship truck".split()


def load_photo(path):
    """The middle square of a photo, shrunk to CIFAR-10's 32 x 32 pixels."""
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return pil_to_tensor(ImageOps.fit(photo, (32, 32), Image.LANCZOS))


@torch.no_grad()
def embed(encoder, images, device):
    """Images (N, 3, 32, 32) in, one vector of length 1 each out."""
    encoder = encoder.to(device).eval()
    vectors = [encoder(normalize(batch.float() / 255, *STATS["cifar10"]).to(device)).mean(dim=1).float().cpu()
               for batch in images.split(500)]
    return F.normalize(torch.cat(vectors), dim=1)


def draw(pictures, gallery, found, out):
    fig = plt.figure(figsize=(9.6, 0.76 * len(pictures) + 0.5))
    grid = fig.add_gridspec(len(pictures), 13, left=.01, right=.99, bottom=.01, top=1 - .42 / fig.get_figheight(),
                            wspace=.06, hspace=.06, width_ratios=[1, .4] + [1] * 5 + [.4] + [1] * 5)
    for row, picture in enumerate(pictures):
        cells = [(0, picture, "Picture")]
        for start, name in ((2, "Before training"), (8, "After training")):
            cells += [(start + k, gallery[i], name if k == 0 else "") for k, i in enumerate(found[name][row].tolist())]
        for column, image, title in cells:
            ax = fig.add_subplot(grid[row, column])
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.axis("off")
            if row == 0:
                ax.set_title(title, loc="left", size=12, weight="bold")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", nargs="+", metavar="PHOTO", help="your own photos")
    ap.add_argument("--ckpt", help="a model you trained on CIFAR-10 (default: download the trained one, 21 MB)")
    ap.add_argument("--data", default="data", help="folder for CIFAR-10, downloaded once (170 MB)")
    ap.add_argument("--out", default="demo.png")
    args = ap.parse_args(argv)

    if args.ckpt:
        saved = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    else:
        saved = torch.hub.load_state_dict_from_url(MODEL, map_location="cpu", check_hash=True, weights_only=True)
    if saved["config"]["data"]["name"] != "cifar10":
        raise SystemExit("The demo needs a model trained on CIFAR-10.")

    train = datasets.CIFAR10(args.data, train=True, download=True)
    gallery, kinds = torch.from_numpy(train.data[:10000]).permute(0, 3, 1, 2), train.targets
    if args.image:
        pictures, names = torch.stack([load_photo(path) for path in args.image]), [Path(path).name for path in args.image]
    else:
        test = datasets.CIFAR10(args.data, train=False)
        pictures = torch.from_numpy(test.data[[test.targets.index(kind) for kind in range(10)]]).permute(0, 3, 1, 2)
        names = CLASSES

    device, found = best_device(), {}
    print(f"Comparing {len(pictures)} pictures with {len(gallery):,} others on {device} ...")
    for name in ("Before training", "After training"):
        torch.manual_seed(0)
        encoder, _ = build_models(saved["config"])  # random numbers, until the trained ones are loaded
        if name == "After training":
            encoder.load_state_dict(saved["target_encoder"])
        similarity = embed(encoder, pictures, device) @ embed(encoder, gallery, device).T
        found[name] = similarity.topk(5, dim=1).indices
    width = max(map(len, names))
    for name, near in zip(names, found["After training"].tolist()):
        print(f"{name:>{width}}  looks like  " + ", ".join(CLASSES[kinds[i]] for i in near))
    draw(pictures, gallery, found, args.out)
    print(f"The pictures are in {args.out}")


if __name__ == "__main__":
    main()
