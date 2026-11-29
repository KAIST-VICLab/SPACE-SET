"""Dataset feeders for SAR-to-EO image translation.

Each feeder loads paired (SAR, EO) images, applies optional augmentation, and
returns two tensors normalized to the [-1, 1] range expected by the Stable
Diffusion VAE encoder.

Supported datasets:
    * SEN1-2         (``SENMSFeeder``)   -- https://arxiv.org/abs/1906.07789
    * SpaceNet6      (``SpaceNetFeeder``) -- https://arxiv.org/abs/2004.06500
    * QXS-SAROPT     (``QXSFeeder``)      -- https://arxiv.org/abs/2103.08259
    * SAR2Opt        (``SAROptFeeder``)   -- https://ieeexplore.ieee.org/document/9779739
    * Stellar-Vision (``StellarFeeder``)  -- proprietary
"""

import os
import pickle
from pathlib import Path

import albumentations as Alb
import numpy as np
import PIL.Image
import tifffile
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

try:
    import pyspng
except ImportError:
    pyspng = None


def _read_path_list(listroot):
    """Read a list of relative EO image paths from a ``.txt`` or ``.pkl`` file."""
    if listroot.endswith('.txt'):
        with open(listroot, 'r') as f:
            return f.read().splitlines()
    if listroot.endswith('.pkl'):
        with open(listroot, 'rb') as f:
            return pickle.load(f)
    raise ValueError(f"Unsupported list file format: {listroot}")


def _split_from_listroot(listroot):
    """Infer the data split ('train' / 'test') from the list-file name."""
    # Some older manifests are named after the dataset inside a train/test
    # directory. Prefer the filename, then look at the nearest parent first.
    for component in reversed(Path(listroot).parts):
        for split in ('train', 'test'):
            if split in component:
                return split
    raise ValueError(f"Cannot infer split (train/test) from: {listroot}")


def _paired_paths(dataroot, entries, eo_directory, sar_directory):
    """Change the modality directory while preserving the data root and filename."""
    eo_paths, sar_paths = [], []
    for entry in entries:
        # The frozen lists are relative. Older pickle lists may contain absolute paths.
        relative = os.path.relpath(entry, dataroot) if os.path.isabs(entry) else entry
        parts = list(Path(relative).parts)
        if eo_directory not in parts[:-1]:
            raise ValueError(f"Expected an EO path under {eo_directory!r}, got {entry!r}")
        eo_paths.append(os.path.join(dataroot, entry))
        parts[parts.index(eo_directory)] = sar_directory
        sar_paths.append(os.path.normpath(os.path.join(dataroot, *parts)))
    return eo_paths, sar_paths


def _build_transform(
        split, crop_size, hflip, vflip, rot, deterministic_crop=False,
        center_crop=False, uniform_dihedral=False):
    """Compose an Albumentations pipeline shared by all paired feeders.

    Training normally uses random cropping and optional flips/rotations;
    testing uses a deterministic center crop. ``center_crop=True`` changes
    only the training crop policy, so paired flips/rotations still run after
    the center crop. ``deterministic_crop=True`` forces the center-crop path
    and disables all stochastic augmentation, which is useful for small-set
    overfitting diagnostics. Both branches normalize to [-1, 1] via
    ``mean=std=0.5`` and convert to a CHW tensor.
    """
    transform = []
    if split == 'train' and not deterministic_crop:
        crop = Alb.CenterCrop if center_crop else Alb.RandomCrop
        transform.append(crop(width=crop_size, height=crop_size))
        if uniform_dihedral:
            transform.append(Alb.D4(p=1.0))
        else:
            if hflip:
                transform.append(Alb.HorizontalFlip(p=0.5))
            if vflip:
                transform.append(Alb.VerticalFlip(p=0.5))
            if rot:
                transform.append(Alb.RandomRotate90(p=0.5))
    else:
        transform.append(Alb.CenterCrop(width=crop_size, height=crop_size))

    transform.append(Alb.Normalize(mean=(0.5,), std=(0.5,), max_pixel_value=255.0))
    transform.append(ToTensorV2())
    return Alb.Compose(transform, additional_targets={'image2': 'image'})


class SENMSFeeder(Dataset):
    """SEN1-2 dataset (https://arxiv.org/abs/1906.07789)."""

    def __init__(self, dataroot, listroot, load_size=256, crop_size=256,
                 hflip=False, vflip=False, rot=False):
        eo_paths = _read_path_list(listroot)
        self.eo_paths = [os.path.join(dataroot, p) for p in eo_paths]
        # SAR / EO paths differ only by the ``s1_`` / ``s2_`` prefix.
        self.sar_paths = [p.replace('s2_', 's1_') for p in self.eo_paths]

        self.load_size = load_size
        self.crop_size = crop_size
        assert self.load_size >= self.crop_size

        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        self.split = _split_from_listroot(listroot)

    def __getitem__(self, index):
        EO = np.array(Image.open(self.eo_paths[index]).convert('RGB'))
        SAR = np.array(Image.open(self.sar_paths[index]).convert('RGB'))

        transform = _build_transform(self.split, self.crop_size,
                                     self.hflip, self.vflip, self.rot)
        augmented = transform(image=SAR, image2=EO)
        return augmented['image'], augmented['image2']

    def __len__(self):
        return len(self.eo_paths)


def spacenet_dihedral_pair(sar, eo, crop_size, seed, epoch, index):
    """Draw the same spatial transform for both models from a stable tile key."""
    if sar.shape != eo.shape or sar.ndim != 3 or sar.shape[-1] != 3:
        raise ValueError(f"Unaligned SpaceNet SAR/EO pair: {sar.shape}, {eo.shape}")
    height, width = sar.shape[:2]
    if not 0 < crop_size <= min(height, width):
        raise ValueError(f"SpaceNet crop {crop_size} exceeds raster dimensions {height}x{width}")
    rng = np.random.default_rng([seed, epoch, index])
    top, left = rng.integers(0, (height - crop_size + 1, width - crop_size + 1))
    horizontal, vertical = rng.random(2) < .5
    turns = int(rng.integers(4))
    pair = []
    for array in (sar, eo):
        crop = array[top:top + crop_size, left:left + crop_size]
        if horizontal:
            crop = crop[:, ::-1]
        if vertical:
            crop = crop[::-1]
        crop = np.rot90(crop, turns, axes=(0, 1))
        tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.float32))
        pair.append(tensor.div(127.5).sub_(1.))
    return tuple(pair)


class SpaceNetFeeder(Dataset):
    """SpaceNet6 dataset (https://arxiv.org/abs/2004.06500).

    SAR intensity is stored as multi-channel TIFF; we percentile-normalize each
    channel and map the four polarizations to a 3-channel image using
    ``HH / (HV + VH) / 2 / VV`` (see paper, Table VI).
    Set ``uniform_dihedral`` to draw one of all eight square symmetries after
    the training crop. This supersedes the individual flip and rotation flags.
    With ``seeded_augmentation`` the paired transform uses the worker's NumPy RNG.
    A ``stateless_augmentation_seed`` instead keys that transform by epoch and
    tile so prefetched items can be reproduced even on a mid-epoch restart.
    """

    def __init__(self, dataroot, listroot, load_size=900, crop_size=512,
                 hflip=False, vflip=False, rot=False,
                 deterministic_crop=False, crop_left=None, crop_top=None,
                 seeded_augmentation=False, uniform_dihedral=False, stateless_augmentation_seed=None):
        if not isinstance(seeded_augmentation, bool) or not isinstance(uniform_dihedral, bool):
            raise ValueError("seeded_augmentation and uniform_dihedral must be booleans")
        self.seeded_augmentation = seeded_augmentation
        self.uniform_dihedral = uniform_dihedral
        self.stateless_augmentation_seed = stateless_augmentation_seed
        if stateless_augmentation_seed is not None:
            if type(stateless_augmentation_seed) is not int or stateless_augmentation_seed < 0 or not uniform_dihedral:
                raise ValueError("A stateless seed must be a nonnegative integer and requires uniform_dihedral")
            self._augmentation_epoch = torch.zeros((), dtype=torch.long).share_memory_()
        eo_paths = _read_path_list(listroot)
        self.eo_paths = [os.path.join(dataroot, p) for p in eo_paths]
        self.sar_paths = [p.replace('PS-RGB', 'SAR-Intensity') for p in self.eo_paths]

        self.load_size = load_size
        self.crop_size = crop_size
        assert self.load_size >= self.crop_size

        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        self.deterministic_crop = bool(deterministic_crop)
        if (crop_left is None) != (crop_top is None):
            raise ValueError(
                "crop_left and crop_top must either both be set or both be None"
            )
        if crop_left is not None and (crop_left < 0 or crop_top < 0):
            raise ValueError("crop_left and crop_top must be non-negative")
        self.crop_left = crop_left
        self.crop_top = crop_top
        self.split = _split_from_listroot(listroot)

    def set_augmentation_epoch(self, epoch):
        if self.stateless_augmentation_seed is not None:
            self._augmentation_epoch.fill_(epoch)

    def im_percent_norm(self, x, p=(1, 99), eps=1 / (2 ** 10)):
        """Clip each channel to its [p_low, p_high] percentiles and rescale to [0, 255]."""
        pv = np.percentile(x, p, axis=(0, 1))
        y = x.astype(np.float32)
        pmin, pmax = pv[0, ...], pv[1, ...]
        y = np.clip(y, pmin, pmax)
        y = (y - pmin) / np.maximum((pmax - pmin), eps) * 255.0
        return y

    def load_pair(self, index):
        """Load a full-resolution pair before cropping/augmentation.

        Synthetic-data generation uses this method so its canonical SAR crop
        receives exactly the same full-tile percentile normalization and
        polarization mapping as ordinary C-DiffSET training.
        """
        EO = np.array(Image.open(self.eo_paths[index]).convert('RGB')).astype(np.float32)
        SAR = tifffile.imread(self.sar_paths[index]).astype(np.float32)
        SAR = self.im_percent_norm(SAR)
        # Map (HH, HV, VH, VV) -> (HH, mean(HV, VH), VV).
        SAR = np.stack((SAR[:, :, 0], (SAR[:, :, 1] + SAR[:, :, 2]) / 2, SAR[:, :, 3]), axis=-1)
        return SAR, EO

    def __getitem__(self, index):
        SAR, EO = self.load_pair(index)

        if self.crop_left is not None:
            left, top = self.crop_left, self.crop_top
            right, bottom = left + self.crop_size, top + self.crop_size
            if (
                bottom > SAR.shape[0]
                or right > SAR.shape[1]
                or bottom > EO.shape[0]
                or right > EO.shape[1]
            ):
                raise ValueError(
                    "Fixed crop "
                    f"(left={left}, top={top}, size={self.crop_size}) exceeds "
                    f"SAR shape {SAR.shape[:2]} or EO shape {EO.shape[:2]}"
                )
            SAR = SAR[top:bottom, left:right]
            EO = EO[top:bottom, left:right]
            # The requested crop is already exactly crop_size. Use the test
            # path solely for normalization/tensor conversion so a manifest
            # containing "train" cannot introduce random augmentation.
            transform = _build_transform(
                "test", self.crop_size, False, False, False
            )
            augmented = transform(image=SAR, image2=EO)
            return augmented['image'], augmented['image2']

        if self.stateless_augmentation_seed is not None and self.split == 'train' and not self.deterministic_crop:
            return spacenet_dihedral_pair(SAR, EO, self.crop_size, self.stateless_augmentation_seed,
                                          self._augmentation_epoch.item(), index)

        transform = _build_transform(
            self.split,
            self.crop_size,
            self.hflip,
            self.vflip,
            self.rot,
            deterministic_crop=self.deterministic_crop,
            uniform_dihedral=self.uniform_dihedral,
        )
        if self.seeded_augmentation and self.split == 'train' and not self.deterministic_crop:
            transform.set_random_seed(int(np.random.randint(0, 2 ** 32, dtype=np.uint32)))
        augmented = transform(image=SAR, image2=EO)
        return augmented['image'], augmented['image2']

    def __len__(self):
        return len(self.eo_paths)


class QXSFeeder(Dataset):
    """QXS-SAROPT dataset (https://arxiv.org/abs/2103.08259).

    Native grayscale SAR is repeated into RGB channels for the pretrained
    condition encoder. Optional seeded geometry follows ``SAROptFeeder`` so
    DataLoader worker seeds reproduce paired crops, flips, and rotations.
    """

    def __init__(self, dataroot, listroot, load_size=256, crop_size=256,
                 hflip=False, vflip=False, rot=False, center_crop=False,
                 seeded_augmentation=False):
        if not isinstance(seeded_augmentation, bool):
            raise ValueError("seeded_augmentation must be a boolean")
        self.seeded_augmentation = seeded_augmentation
        self.eo_paths, self.sar_paths = _paired_paths(
            dataroot, _read_path_list(listroot), 'opt_256_oc_0.2', 'sar_256_oc_0.2',
        )

        self.load_size = load_size
        self.crop_size = crop_size
        assert self.load_size >= self.crop_size

        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        self.center_crop = bool(center_crop)
        self.split = _split_from_listroot(listroot)

    def __getitem__(self, index):
        EO = np.array(Image.open(self.eo_paths[index]).convert('RGB'))
        SAR = np.array(Image.open(self.sar_paths[index]).convert('RGB'))

        transform = _build_transform(
            self.split,
            self.crop_size,
            self.hflip,
            self.vflip,
            self.rot,
            center_crop=self.center_crop,
        )
        if self.seeded_augmentation and self.split == 'train':
            transform.set_random_seed(
                int(np.random.randint(0, 2 ** 32, dtype=np.uint32))
            )
        augmented = transform(image=SAR, image2=EO)
        return augmented['image'], augmented['image2']

    def __len__(self):
        return len(self.eo_paths)


class SAROptFeeder(Dataset):
    """SAR2Opt dataset (https://ieeexplore.ieee.org/document/9779739).

    ``seeded_augmentation`` connects training geometry to the NumPy RNG seeded
    by the DataLoader worker. The default retains existing augmentation behavior.
    """

    def __init__(self, dataroot, listroot, load_size=600, crop_size=512,
                 hflip=False, vflip=False, rot=False, center_crop=False,
                 seeded_augmentation=False):
        if not isinstance(seeded_augmentation, bool):
            raise ValueError("seeded_augmentation must be a boolean")
        self.seeded_augmentation = seeded_augmentation
        self.split = _split_from_listroot(listroot)
        self.eo_paths, self.sar_paths = _paired_paths(
            dataroot, _read_path_list(listroot), self.split + 'B', self.split + 'A',
        )

        self.load_size = load_size
        self.crop_size = crop_size
        assert self.load_size >= self.crop_size

        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        self.center_crop = bool(center_crop)

    def __getitem__(self, index):
        EO = np.array(Image.open(self.eo_paths[index]).convert('RGB'))
        SAR = np.array(Image.open(self.sar_paths[index]).convert('RGB'))

        transform = _build_transform(
            self.split,
            self.crop_size,
            self.hflip,
            self.vflip,
            self.rot,
            center_crop=self.center_crop,
        )
        if self.seeded_augmentation and self.split == 'train':
            # Albumentations 2 keeps its own RNGs. Seed each new paired
            # transform from the worker's NumPy stream without fixing one
            # geometry for every visit to an image.
            transform.set_random_seed(
                int(np.random.randint(0, 2 ** 32, dtype=np.uint32))
            )
        augmented = transform(image=SAR, image2=EO)
        return augmented['image'], augmented['image2']

    def __len__(self):
        return len(self.eo_paths)


def _build_sarmae_paired_geometry(
        split, crop_size, hflip, vflip, rot, center_crop=False):
    """Build geometry-only augmentation for checkpoint-matched SARMAE input.

    Keeping radiometry out of this composed transform is intentional: SAR is
    percentile-normalized after the crop, while the registered EO target keeps
    the ordinary uint8-to-[-1, 1] affine mapping.
    """
    transform = []
    if split == 'train':
        crop = Alb.CenterCrop if center_crop else Alb.RandomCrop
        transform.append(crop(width=crop_size, height=crop_size))
        if hflip:
            transform.append(Alb.HorizontalFlip(p=0.5))
        if vflip:
            transform.append(Alb.VerticalFlip(p=0.5))
        if rot:
            transform.append(Alb.RandomRotate90(p=0.5))
    else:
        transform.append(Alb.CenterCrop(width=crop_size, height=crop_size))
    return Alb.Compose(transform, additional_targets={'image2': 'image'})


def _percentile_normalize_sar(sar, percentiles=(1.0, 99.0)):
    """Normalize each SAR channel over the transformed crop to ``[-1, 1]``."""
    if len(percentiles) != 2:
        raise ValueError("sar_percentiles must contain exactly [low, high]")
    p_low, p_high = (float(percentiles[0]), float(percentiles[1]))
    if not 0.0 <= p_low < p_high <= 100.0:
        raise ValueError(
            f"sar_percentiles must satisfy 0 <= low < high <= 100, got "
            f"{(p_low, p_high)}"
        )

    array = np.asarray(sar)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3 or array.shape[-1] not in {1, 3}:
        raise ValueError(
            "SAR crop must have shape HxW, HxWx1, or HxWx3, got "
            f"{array.shape}"
        )
    array = array.astype(np.float32, copy=False)
    finite = np.isfinite(array)
    if not finite.any():
        raise ValueError("SAR crop has no finite pixels")
    safe = np.where(finite, array, np.nan)
    low = np.asarray(
        np.nanpercentile(
            safe, p_low, axis=(0, 1), keepdims=True
        ),
        dtype=np.float32,
    )
    high = np.asarray(
        np.nanpercentile(
            safe, p_high, axis=(0, 1), keepdims=True
        ),
        dtype=np.float32,
    )
    scale = np.maximum(high - low, np.finfo(np.float32).eps)
    array = np.nan_to_num(
        array,
        nan=float(low.mean()),
        posinf=float(high.mean()),
        neginf=float(low.mean()),
    )
    array = np.clip((array - low) / scale, 0.0, 1.0)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    tensor = torch.from_numpy(
        np.ascontiguousarray(array.transpose(2, 0, 1))
    )
    return tensor.mul(2.0).sub(1.0)


class SAROptSARMAEFeeder(SAROptFeeder):
    """SAR2Opt pairs with the adapted-SARMAE checkpoint's SAR radiometry.

    Geometry is paired and applied first.  The resulting SAR crop is clipped
    and scaled independently per channel using its 1st and 99th percentiles,
    then mapped to ``[-1, 1]``.  EO remains an RGB uint8 affine conversion to
    ``[-1, 1]``.  The existing :class:`SAROptFeeder` deliberately remains
    unchanged for experiments that depend on its fixed uint8 normalization.
    """

    def __init__(
            self, dataroot, listroot, load_size=600, crop_size=512,
            hflip=False, vflip=False, rot=False, center_crop=False,
            sar_percentiles=(1.0, 99.0)):
        super().__init__(
            dataroot=dataroot,
            listroot=listroot,
            load_size=load_size,
            crop_size=crop_size,
            hflip=hflip,
            vflip=vflip,
            rot=rot,
            center_crop=center_crop,
        )
        if len(sar_percentiles) != 2:
            raise ValueError("sar_percentiles must contain exactly [low, high]")
        self.sar_percentiles = tuple(float(value) for value in sar_percentiles)
        if not 0.0 <= self.sar_percentiles[0] < self.sar_percentiles[1] <= 100.0:
            raise ValueError(
                "sar_percentiles must satisfy 0 <= low < high <= 100, got "
                f"{self.sar_percentiles}"
            )

    def __getitem__(self, index):
        eo = np.asarray(Image.open(self.eo_paths[index]).convert('RGB'))
        # Preserve a genuinely single-channel SAR until after percentile
        # scaling so grayscale is repeated only at the model boundary.
        sar = np.asarray(Image.open(self.sar_paths[index]))

        transform = _build_sarmae_paired_geometry(
            self.split,
            self.crop_size,
            self.hflip,
            self.vflip,
            self.rot,
            center_crop=self.center_crop,
        )
        augmented = transform(image=sar, image2=eo)
        sar_tensor = _percentile_normalize_sar(
            augmented['image'], self.sar_percentiles
        )
        eo_array = np.asarray(augmented['image2'], dtype=np.float32)
        eo_tensor = torch.from_numpy(
            np.ascontiguousarray(eo_array.transpose(2, 0, 1))
        ).div(127.5).sub(1.0)
        return sar_tensor, eo_tensor


class StellarFeeder(Dataset):
    """Stellar-Vision dataset (proprietary).

    Expects the directory layout::

        data_dir/
            SAR/image/*.png|*.npy
            EO/image/*.png|*.npy

    SAR and EO frames are matched by sorted file name. Images are returned in
    the [-1, 1] range without additional augmentation.
    """

    def __init__(self, data_dir):
        PIL.Image.init()
        supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}

        self.sar_images_dir = os.path.join(data_dir, 'SAR/image')
        self.eo_images_dir = os.path.join(data_dir, 'EO/image')

        self.eo_image_fnames = self._get_fnames(self.eo_images_dir, supported_ext)
        self.sar_image_fnames = self._get_fnames(self.sar_images_dir, supported_ext)

    def _get_fnames(self, directory, supported_ext):
        fnames = {
            os.path.relpath(os.path.join(root, fname), start=directory)
            for root, _dirs, files in os.walk(directory) for fname in files
        }
        return sorted(fname for fname in fnames if self._file_ext(fname) in supported_ext)

    def _file_ext(self, fname):
        return os.path.splitext(fname)[1].lower()

    def _load_image(self, directory, fname):
        path = os.path.join(directory, fname)
        ext = self._file_ext(fname)
        if ext == '.npy':
            img = np.load(path)
            img = img.reshape(-1, *img.shape[-2:])
        elif ext == '.png' and pyspng is not None:
            with open(path, 'rb') as f:
                img = pyspng.load(f.read())
            img = img.reshape(*img.shape[:2], -1).transpose(2, 0, 1)
        else:
            img = np.array(PIL.Image.open(path).convert('RGB'))
            img = img.reshape(*img.shape[:2], -1).transpose(2, 0, 1)
        return torch.from_numpy(img)

    def __len__(self):
        assert len(self.eo_image_fnames) == len(self.sar_image_fnames), \
            "Number of EO files and SAR files should be the same"
        return len(self.eo_image_fnames)

    def __getitem__(self, idx):
        eo_image = self._load_image(self.eo_images_dir, self.eo_image_fnames[idx])
        sar_image = self._load_image(self.sar_images_dir, self.sar_image_fnames[idx])
        # Normalize uint8 [0, 255] -> float [-1, 1].
        return sar_image / 255.0 * 2 - 1, eo_image / 255.0 * 2 - 1


class SyntheticPairFeeder(Dataset):
    """Load offline C-DiffSET-generated SAR/EO crop pairs.

    The manifest is tab-separated.  Its first two columns are paths relative
    to ``dataroot`` for the canonical SAR crop and synthetic EO target.  Extra
    provenance columns are allowed and ignored by this loader.
    """

    def __init__(self, dataroot, listroot, crop_size=512,
                 hflip=False, vflip=False, rot=False, split='train'):
        self.dataroot = dataroot
        self.crop_size = crop_size
        self.hflip, self.vflip, self.rot = hflip, vflip, rot
        if split not in {'train', 'test'}:
            raise ValueError("split must be 'train' or 'test'")
        self.split = split
        self.pairs = []
        with open(listroot, 'r') as manifest:
            for line_number, line in enumerate(manifest, start=1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                fields = line.split('\t')
                if len(fields) < 2:
                    raise ValueError(
                        f"Malformed synthetic manifest line {line_number}: {line}"
                    )
                self.pairs.append((fields[0], fields[1]))
        if not self.pairs:
            raise ValueError(f"Synthetic manifest is empty: {listroot}")

    def _resolve(self, path):
        return path if os.path.isabs(path) else os.path.join(self.dataroot, path)

    def __getitem__(self, index):
        sar_path, eo_path = self.pairs[index]
        SAR = np.array(Image.open(self._resolve(sar_path)).convert('RGB'))
        EO = np.array(Image.open(self._resolve(eo_path)).convert('RGB'))
        if SAR.shape != EO.shape:
            raise ValueError(
                f"Synthetic SAR/EO shapes differ: {SAR.shape} vs {EO.shape}"
            )
        transform = _build_transform(
            self.split, self.crop_size, self.hflip, self.vflip, self.rot
        )
        augmented = transform(image=SAR, image2=EO)
        return augmented['image'], augmented['image2']

    def __len__(self):
        return len(self.pairs)


class MixedSpaceNetFeeder(Dataset):
    """Mix real SpaceNet6 pairs with offline C-DiffSET pseudo-pairs.

    ``synthetic_ratio`` is the requested fraction of synthetic samples in one
    shuffled epoch.  At 0.5, every real example appears once and an equal
    number of synthetic examples is selected. A short preview manifest is
    rejected unless replacement is explicitly enabled. Validation should use
    :class:`SpaceNetFeeder`, never this mixed feeder.
    """

    def __init__(self, dataroot, listroot, synthetic_root,
                 synthetic_listroot, synthetic_ratio=0.5,
                 allow_synthetic_replacement=False,
                 load_size=900, crop_size=512,
                 hflip=False, vflip=False, rot=False):
        if not 0.0 <= synthetic_ratio <= 1.0:
            raise ValueError("synthetic_ratio must lie in [0, 1]")
        if 'train' not in os.path.basename(listroot).lower():
            raise ValueError(
                "MixedSpaceNetFeeder may only use a train split; synthetic "
                "training on validation/test SAR would leak evaluation data"
            )

        self.real = SpaceNetFeeder(
            dataroot=dataroot,
            listroot=listroot,
            load_size=load_size,
            crop_size=crop_size,
            hflip=hflip,
            vflip=vflip,
            rot=rot,
        )
        self.synthetic = SyntheticPairFeeder(
            dataroot=synthetic_root,
            listroot=synthetic_listroot,
            crop_size=crop_size,
            hflip=hflip,
            vflip=vflip,
            rot=rot,
            split='train',
        )
        self.synthetic_ratio = float(synthetic_ratio)

        if self.synthetic_ratio == 0:
            self.real_count = len(self.real)
            self.synthetic_count = 0
        elif self.synthetic_ratio == 1:
            self.real_count = 0
            self.synthetic_count = len(self.synthetic)
        else:
            self.real_count = len(self.real)
            self.synthetic_count = round(
                self.real_count
                * self.synthetic_ratio
                / (1.0 - self.synthetic_ratio)
            )
        if (self.synthetic_count > len(self.synthetic)
                and not allow_synthetic_replacement):
            raise ValueError(
                f"The requested mix needs {self.synthetic_count} synthetic "
                f"pairs, but the manifest contains only {len(self.synthetic)}. "
                "Finish full synthetic generation before training, or set "
                "allow_synthetic_replacement=True explicitly."
            )

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index < self.real_count:
            return self.real[index]
        synthetic_index = (index - self.real_count) % len(self.synthetic)
        return self.synthetic[synthetic_index]

    def __len__(self):
        return self.real_count + self.synthetic_count


class GeoSetSpaceNetFeeder(SpaceNetFeeder):
    """Official GeoSET-rendered SpaceNet6 chips with grayscale SAR conditioning."""

    def __init__(self, dataroot, listroot, load_size=256, crop_size=256, **kwargs):
        if (load_size, crop_size) != (256, 256):
            raise ValueError("GeoSET SpaceNet6 uses the complete 256x256 chip")
        super().__init__(str(dataroot), str(listroot), load_size=load_size, crop_size=crop_size, **kwargs)
        self.split = Path(listroot).stem
        if self.split not in ("train", "test"):
            raise ValueError("Use the official train.txt or test.txt GeoSET manifest")
        names = [Path(path).stem.replace("_PS-RGB", "") + ".png" for path in self.eo_paths]
        chips = Path(dataroot) / "chips"
        self.sar_paths = [chips / (self.split + "A") / name for name in names]
        self.eo_paths = [chips / (self.split + "B") / name for name in names]

    def load_pair(self, index):
        with Image.open(self.sar_paths[index]) as sar, Image.open(self.eo_paths[index]) as eo:
            if sar.size != (256, 256) or eo.size != (256, 256) or eo.mode != "RGB" or sar.mode != "RGB":
                raise ValueError(f"Expected native RGB 256x256 GeoSET chips for row {index}")
            return np.array(sar.convert("L").convert("RGB")), np.array(eo)
