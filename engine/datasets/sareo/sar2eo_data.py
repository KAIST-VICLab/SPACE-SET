"""Paired, native-resolution E3Diff SAR2EO images in GeoSET manifest order."""

from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


EO_PATH = re.compile(r"SAR-EO/EO/(train|validation)/Gotcha[0-9]+\.png")


def read_manifest(path):
    """Return validated EO paths relative to the directory containing SAR-EO."""
    paths = Path(path).read_text(encoding="utf-8").splitlines()
    if not paths:
        raise ValueError(f"Empty SAR2EO manifest: {path}")
    for i, entry in enumerate(paths, start=1):
        if not EO_PATH.fullmatch(entry):
            raise ValueError(f"{path}:{i}: invalid SAR2EO EO path {entry!r}")
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate EO paths in {path}")
    if len({p.split("/")[2] for p in paths}) != 1:
        raise ValueError(f"A SAR2EO manifest mixes train and validation: {path}")
    return paths


def sar_path_for(eo_path):
    return eo_path.replace("/EO/", "/SAR/", 1)


def read_gray_tile(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L" or image.size != (256, 256):
            raise ValueError(f"{path}: expected 8-bit grayscale 256x256 PNG, "
                             f"found {image.format}/{image.mode}/{image.size}")
        return np.array(image)


class Sar2eoDataset(Dataset):
    """Return a dict with 'sar', 'eo' (RGB-replicated float32) and original 'name'.

    Set the epoch before constructing each training iterator. Geometry is a
    function of seed, epoch and sample index, independent of worker scheduling.
    Setting train=False also supports deterministic monitoring on the train set.
    """

    def __init__(self, root, list_file, train=False, seed=2024, *,
                 hflip=True, vflip=True, rot=True):
        root = Path(root).expanduser().resolve()
        paths = read_manifest(list_file)
        self.split = "train" if paths[0].split("/")[2] == "train" else "test"
        if train and self.split != "train":
            raise ValueError("Training requires a SAR-EO/EO/train manifest")
        self.eo_paths = [str(root / p) for p in paths]
        self.sar_paths = [str(root / sar_path_for(p)) for p in paths]
        self.train = train
        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        self.seed = seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self._epoch.fill_(int(epoch))

    def __len__(self):
        return len(self.eo_paths)

    def __getitem__(self, index):
        # The latent sampler can pack the end of one epoch and the start of the
        # next in the same batch. Other loaders supply standalone integer indices.
        if isinstance(index, tuple):
            epoch, index = index
        else:
            epoch = self._epoch.item()
        pair = np.stack((read_gray_tile(self.sar_paths[index]),
                         read_gray_tile(self.eo_paths[index])))
        if self.train:
            rng = random if self.seed is None else random.Random(f"{self.seed}/{epoch}/{index}")
            if self.hflip and rng.random() < 0.5:
                pair = np.flip(pair, axis=2)
            if self.vflip and rng.random() < 0.5:
                pair = np.flip(pair, axis=1)
            if self.rot:
                pair = np.rot90(pair, k=rng.randrange(4), axes=(1, 2))
        normalized = torch.from_numpy(np.ascontiguousarray(pair)).float().div_(127.5).sub_(1)
        sar, eo = normalized.unsqueeze(1).expand(-1, 3, -1, -1).unbind()
        return {"sar": sar, "eo": eo, "name": Path(self.eo_paths[index]).name}


class Sar2eoFeeder(Sar2eoDataset):
    """SAR-EO pixel-stage pairs with the native QXS augmentation and worker RNG."""

    def __init__(self, dataroot, listroot, load_size=256, crop_size=256,
                 hflip=False, vflip=False, rot=False, center_crop=False,
                 seeded_augmentation=False, seed=2024, train=None):
        if (load_size, crop_size) != (256, 256):
            raise ValueError("SAR2EO uses native 256 x 256 tiles")
        super().__init__(dataroot, listroot, seed=seed if seeded_augmentation else None,
                         hflip=hflip, vflip=vflip, rot=rot)
        if train is None:
            train = self.split == "train" and Path(listroot).name != "monitor_train256.txt"
        if train and self.split == "test":
            raise ValueError("Training requires a SAR-EO/EO/train manifest")
        self.train = train
        self.split = "train" if train else "test"
        self.load_size, self.crop_size = load_size, crop_size
        self.center_crop = bool(center_crop)
        self.seeded_augmentation = seeded_augmentation

    def __getitem__(self, index):
        from feeders.feeder import _build_transform

        transform = _build_transform(self.split, self.crop_size, self.hflip, self.vflip,
                                     self.rot, center_crop=self.center_crop)
        if self.train and self.seeded_augmentation:
            transform.set_random_seed(int(np.random.randint(0, 2 ** 32, dtype=np.uint32)))
        sar = np.repeat(read_gray_tile(self.sar_paths[index])[..., None], 3, axis=-1)
        eo = np.repeat(read_gray_tile(self.eo_paths[index])[..., None], 3, axis=-1)
        augmented = transform(image=sar, image2=eo)
        return augmented["image"], augmented["image2"]
