"""Appearance views for AMB (Appearance-Diverse Multi-Branch) on BraTS.

view 'nc'    : the normal volume (DMFNet-style normalisation, identical to brats_data.datasets)
view 'clahe' : CLAHE applied slice by slice (axial, last axis) on the brain voxels BEFORE the same
               normalisation. clip limit 2.0, 8x8 tiles, as in the 2D pipeline.

Both dataset classes load ONLY the target modality (the other 3 channels stay 0), because
tt_sfuda_3d only ever reads x[:, tgt_num]. This is ~4x less disk I/O than loading all 4 modalities.
"""
import os

import cv2
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import MODALITIES, CLIP_PCT, SingleData, _find, normalize_volume

CLIP_LIMIT = 2.0
TILE = (8, 8)


def clahe_volume(v, clip_limit=CLIP_LIMIT, tile=TILE):
    """v: (H, W, D) raw intensities, background == 0. Returns float32 (H, W, D), background kept at 0."""
    v = v.astype(np.float32, copy=True)
    mask = v > 0
    if not mask.any():
        return v
    lo, hi = np.percentile(v[mask], CLIP_PCT)
    if hi <= lo:
        return v
    u16 = (np.clip((v - lo) / (hi - lo), 0.0, 1.0) * 65535.0).astype(np.uint16)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    out = np.zeros_like(u16)
    for k in range(v.shape[2]):
        sl = np.ascontiguousarray(u16[:, :, k])
        if sl.any():
            out[:, :, k] = clahe.apply(sl)
    w = (out.astype(np.float32) / 65535.0 * (hi - lo) + lo).astype(np.float32)
    w[~mask] = 0.0
    return w


def _load_target(root, name, tgt_num):
    d = os.path.join(root, name)
    return np.asarray(nib.load(_find(d, name, MODALITIES[tgt_num])).dataobj, dtype=np.float32)


def make_view(arr, view):
    if view == "clahe":
        arr = clahe_volume(arr)
    elif view != "nc":
        raise ValueError(view)
    return normalize_volume(arr)


class ViewData(SingleData):
    """Drop-in for SingleData (same item format: x (4,H,W,D), y (H,W,D)) that serves one appearance view."""

    def __init__(self, list_file, root="", for_train=False, return_target=True, transforms=None,
                 tgt_num=0, view="nc"):
        super().__init__(list_file, root, for_train, return_target, transforms)
        self.tgt_num, self.view = tgt_num, view

    def load_case(self, name):
        arr = make_view(_load_target(self.root, name, self.tgt_num), self.view)
        x = np.zeros(arr.shape + (4,), dtype=np.float32)
        x[..., self.tgt_num] = arr
        y = None
        if self.return_target:
            y = np.asarray(nib.load(_find(os.path.join(self.root, name), name, "seg")).dataobj).astype(np.int64)
        return x, y


class PairEvalData(Dataset):
    """Evaluation item: (x_nc (H,W,D), x_clahe (H,W,D), y (H,W,D), index). The file is read once for both views."""

    def __init__(self, names, root, tgt_num):
        self.names, self.root, self.tgt_num = list(names), root, tgt_num

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        arr = _load_target(self.root, name, self.tgt_num)
        y = np.asarray(nib.load(_find(os.path.join(self.root, name), name, "seg")).dataobj).astype(np.int64)
        return (torch.from_numpy(make_view(arr, "nc")), torch.from_numpy(make_view(arr, "clahe")),
                torch.from_numpy(y), i)