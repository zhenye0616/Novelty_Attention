"""
DVSGesture dataloader utilities for novelty_attention.

The implementation relies on the `tonic` dataset collection to download and
cache the DVS Gesture dataset. A thin wrapper around `torch.utils.data.DataLoader`
allows downstream code to obtain ready-to-use train/validation loaders with a
configurable representation (default: binned frames).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


def _import_tonic():
    """Import tonic lazily to provide a nice error message when missing."""
    try:
        import tonic  # type: ignore
        from tonic import transforms as tonic_transforms  # type: ignore
    except ImportError as exc:  # pragma: no cover - import error path
        raise ImportError(
            "The DVS Gesture dataloader requires the `tonic` package.\n"
            "Install it via `pip install tonic`. "
            "See https://github.com/neuromorphs/tonic for details."
        ) from exc

    return tonic, tonic_transforms


class _ToTensor:
    """Convert numpy arrays returned by tonic transforms into torch tensors."""

    def __init__(self, dtype: torch.dtype = torch.float32):
        self.dtype = dtype

    def __call__(self, array):  # type: ignore[override]
        if isinstance(array, torch.Tensor):
            return array.to(self.dtype)
        return torch.as_tensor(array, dtype=self.dtype)


@dataclass
class DVSGestureLoaderConfig:
    """
    Configuration container for the DVSGesture dataloaders.

    Attributes:
        data_dir: Directory on disk where the dataset will be downloaded/cached.
        batch_size: Batch size used for the DataLoaders.
        num_workers: Worker processes for data loading.
        drop_last: Drop incomplete batches (useful for training).
        pin_memory: Pin tensors to CUDA pinned memory when using GPUs.
        persistent_workers: Keep workers alive between epochs.
        shuffle: Shuffle batches for the training loader.
        n_time_bins: Number of temporal bins for ToFrame. Set to None to skip.
        transform: Optional override for the sample transform.
        target_transform: Optional override for the label transform.
    """

    data_dir: str
    batch_size: int = 32
    num_workers: int = 4
    drop_last: bool = False
    pin_memory: bool = True
    persistent_workers: bool = True
    shuffle: bool = True
    n_time_bins: Optional[int] = 5
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None

    def dataloader_kwargs(self, train: bool) -> dict:
        """Return DataLoader keyword arguments."""
        shuffle = self.shuffle if train else False
        persistence = self.persistent_workers and self.num_workers > 0
        return {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "drop_last": self.drop_last if train else False,
            "pin_memory": self.pin_memory,
            "persistent_workers": persistence,
            "shuffle": shuffle,
        }


def _default_transform(sensor_size: Tuple[int, int, int], n_time_bins: Optional[int]):
    tonic, tonic_transforms = _import_tonic()

    if n_time_bins is None:
        # Return raw events as (N, 4) arrays (x, y, polarity, t).
        return torch.as_tensor

    return tonic_transforms.Compose(
        [
            tonic_transforms.ToFrame(
                sensor_size=sensor_size,
                n_time_bins=n_time_bins,
            ),
            _ToTensor(),
        ]
    )


def _build_dataset(train: bool, config: DVSGestureLoaderConfig) -> Dataset:
    tonic, _ = _import_tonic()
    sensor_size = tonic.datasets.DVSGesture.sensor_size
    transform = config.transform or _default_transform(sensor_size, config.n_time_bins)
    target_transform = config.target_transform

    dataset = tonic.datasets.DVSGesture(
        save_to=config.data_dir,
        train=train,
        transform=transform,
        target_transform=target_transform,
    )
    return dataset


def build_dvsgesture_dataloaders(
    config: DVSGestureLoaderConfig,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and test DataLoaders for the DVSGesture dataset.

    Returns:
        A tuple of (train_loader, test_loader).
    """

    train_ds = _build_dataset(train=True, config=config)
    test_ds = _build_dataset(train=False, config=config)

    train_loader = DataLoader(train_ds, **config.dataloader_kwargs(train=True))
    test_loader = DataLoader(test_ds, **config.dataloader_kwargs(train=False))

    return train_loader, test_loader


def build_dvsgesture_dataloader(
    config: DVSGestureLoaderConfig,
    train: bool = True,
) -> DataLoader:
    """Build a single DataLoader for the requested split."""

    dataset = _build_dataset(train=train, config=config)
    return DataLoader(dataset, **config.dataloader_kwargs(train=train))


__all__ = [
    "DVSGestureLoaderConfig",
    "build_dvsgesture_dataloader",
    "build_dvsgesture_dataloaders",
]
