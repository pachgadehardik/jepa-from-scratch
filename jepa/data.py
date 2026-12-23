"""Datasets. Pretraining uses only random-resized-crop (+ flip): JEPA does not
rely on the heavy colour/blur augmentations that contrastive methods need."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "stl10": ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    "imagefolder": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "digits": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "shapes": ((0.5, 0.5, 0.5), (0.3, 0.3, 0.3)),
}

SHAPES = ("circle", "ring", "square", "triangle", "plus")


def make_shapes(n, img_size=32, seed=0):
    """Procedural 5-class dataset: one shape per image with random size, position,
    foreground and background colour, plus pixel noise. The class is the shape, so
    raw pixels are a weak feature (colour and position vary), while a model that
    understands layout should do well. Generated locally: no download."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    images = np.empty((n, 3, img_size, img_size), dtype=np.float32)
    labels = rng.randint(0, len(SHAPES), size=n)
    for i in range(n):
        r = rng.uniform(0.2, 0.38) * img_size
        cx, cy = rng.uniform(r, img_size - r, size=2)
        dx, dy = np.abs(xx - cx), np.abs(yy - cy)
        dist = np.sqrt(dx ** 2 + dy ** 2)
        k = labels[i]
        if k == 0:
            m = dist <= r
        elif k == 1:
            m = (dist <= r) & (dist >= 0.55 * r)
        elif k == 2:
            m = (dx <= 0.8 * r) & (dy <= 0.8 * r)
        elif k == 3:
            m = (yy >= cy - r) & (yy <= cy + r) & (dx <= 0.5 * (yy - (cy - r)))
        else:
            m = ((dx <= r / 3) & (dy <= r)) | ((dy <= r / 3) & (dx <= r))
        while True:
            fg, bg = rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)
            if np.abs(fg - bg).mean() > 0.3:
                break
        img = np.where(m[None], fg[:, None, None], bg[:, None, None])
        img = img + rng.normal(0, 0.05, img.shape)
        images[i] = np.clip(img, 0, 1)
    return torch.from_numpy(images), torch.from_numpy(labels)


def _transforms(name, img_size, train, crop_scale):
    mean, std = STATS[name]
    if train:
        t = [transforms.RandomResizedCrop(img_size, scale=tuple(crop_scale), antialias=True)]
        if name != "digits":  # flipping digits changes their meaning
            t.append(transforms.RandomHorizontalFlip())
    else:
        t = [transforms.Resize(img_size, antialias=True), transforms.CenterCrop(img_size)]
    return transforms.Compose(t + [transforms.Normalize(mean, std)])


class TensorImages(Dataset):
    """Images already held as a float tensor in [0, 1], shape (N, C, H, W)."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


class TorchvisionWrap(Dataset):
    def __init__(self, base, transform):
        self.base, self.transform = base, transform
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        return self.transform(self.to_tensor(img)), int(y)


def _digits(train, img_size):
    """scikit-learn's bundled 8x8 handwritten digits (1,797 images, no download).
    Upsampled to img_size and repeated to 3 channels. Fixed 80/20 split."""
    from sklearn.datasets import load_digits
    d = load_digits()
    x = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16.0
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    y = torch.tensor(d.target)
    perm = torch.from_numpy(np.random.RandomState(0).permutation(len(x)))
    cut = int(0.8 * len(x))
    idx = perm[:cut] if train else perm[cut:]
    return x[idx], y[idx]


def build_dataset(name, root, split, img_size, crop_scale=(0.3, 1.0)):
    """split: 'pretrain' (augmented train), 'train' (clean train, for probes), 'test'."""
    train = split in ("pretrain", "train")
    tf = _transforms(name, img_size, split == "pretrain", crop_scale)
    if name == "digits":
        x, y = _digits(train, img_size)
        return TensorImages(x, y, tf)
    if name == "shapes":
        x, y = make_shapes(8000 if train else 2000, img_size, seed=0 if train else 1)
        return TensorImages(x, y, tf)
    if name == "cifar10":
        return TorchvisionWrap(datasets.CIFAR10(root, train=train, download=True), tf)
    if name == "stl10":
        # Pretraining can use the 100k unlabeled images; probes use the labeled 5k/8k.
        s = "unlabeled" if split == "pretrain" else ("train" if train else "test")
        return TorchvisionWrap(datasets.STL10(root, split=s, download=True), tf)
    if name == "imagefolder":
        # e.g. ImageNet-100 laid out as root/train/<class>/*.JPEG and root/val/<class>/*.JPEG
        sub = "train" if train else "val"
        return TorchvisionWrap(datasets.ImageFolder(f"{root}/{sub}"), tf)
    raise ValueError(f"unknown dataset {name}")
