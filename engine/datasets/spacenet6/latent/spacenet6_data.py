"""Deterministic, resumable sampling of native SpaceNet6 SAR/EO pairs."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def paired_geometry(sar, eo, crop, seed, epoch, index):
    """Apply one reproducible, uniformly sampled dihedral transform to both images."""
    rng = np.random.default_rng([seed, epoch, index])
    y, x = rng.integers(0, sar.shape[0] - crop + 1, size=2)
    horizontal, vertical = rng.random(2) < .5
    turns = int(rng.integers(4))
    pair = []
    for array in (sar, eo):
        array = array[y:y + crop, x:x + crop]
        if horizontal:
            array = array[:, ::-1]
        if vertical:
            array = array[::-1]
        array = np.rot90(array, turns, axes=(0, 1))
        channels = np.ascontiguousarray(array.transpose(2, 0, 1), dtype=np.float32)
        pair.append(torch.from_numpy(channels).div_(127.5).sub_(1))
    return tuple(pair)


class GeoSETChipPairs(Dataset):
    def __init__(self, root, listing, split, seed):
        chips = Path(root) / "chips"
        self.names = [Path(line).stem.replace("_PS-RGB", "") + ".png"
                      for line in Path(listing).read_text().splitlines()]
        self.dirs = (chips / f"{split}A", chips / f"{split}B")
        expected = set(self.names)
        if len(self.names) != len(expected):
            raise ValueError(f"Duplicate GeoSET chip name in {listing}")
        for directory in self.dirs:
            if {p.name for p in directory.glob("*.png")} != expected:
                raise ValueError(f"GeoSET chips in {directory} differ from {listing}")
        self.seed = seed

    def __len__(self):
        return len(self.names)

    def load_pair(self, index):
        pair = []
        for side, directory in enumerate(self.dirs):
            path = directory / self.names[index]
            with Image.open(path) as image:
                if (image.format, image.mode, image.size) != ("PNG", "RGB", (256, 256)):
                    raise ValueError(f"Expected a 256x256 RGB PNG at {path}")
                raster = image.convert("L").convert("RGB") if side == 0 else image
                pair.append(np.array(raster))
        return tuple(pair)

    def __getitem__(self, key):
        epoch, index = key
        sar, eo = self.load_pair(index)
        return paired_geometry(sar, eo, 256, self.seed, epoch, index)


class RankBatches:
    """The completed microbatch count fully identifies the next shuffled rank shard."""
    def __init__(self, size, batch, world, rank, seed, cursor, *, pad_epoch=False):
        self.size, self.batch, self.world, self.rank = size, batch, world, rank
        self.seed, self.cursor = seed, cursor
        self.pad_epoch = pad_epoch
        self.per_epoch = (size + (world * batch - 1 if pad_epoch else 0)) // (world * batch)
        if not self.per_epoch:
            raise ValueError("The training split must yield at least one full distributed microbatch")

    def __iter__(self):
        epoch, first = divmod(self.cursor, self.per_epoch)
        while True:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
            if self.pad_epoch:
                missing = self.per_epoch * self.world * self.batch - len(order)
                if missing:
                    order.extend(torch.randperm(self.size, generator=generator).tolist()[:missing])
            for microstep in range(first, self.per_epoch):
                start = (microstep * self.world + self.rank) * self.batch
                yield [(epoch, index) for index in order[start:start + self.batch]]
            epoch += 1
            first = 0


def data_stream(cfg, rank, cursor):
    data, train = cfg["data"], cfg["train"]
    dataset = GeoSETChipPairs(data["root"], data["train_list"], "train", train["seed"])
    sampler = RankBatches(len(dataset), train["micro_batch_size"], 2, rank, train["seed"], cursor,
                          pad_epoch=train.get("pad_training_epoch", False))
    # Worker initialization and prefetch cannot consume the model or bridge random streams.
    worker_generator = torch.Generator().manual_seed(train["seed"] + rank)
    return iter(DataLoader(dataset, batch_sampler=sampler, num_workers=data["num_workers"],
                           pin_memory=True, generator=worker_generator,
                           persistent_workers=data["num_workers"] > 0))
