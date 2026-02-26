import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalize a volume to [0, 1]."""
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def extract_patches(vol: np.ndarray, patch: tuple, stride: tuple) -> list:
    """
    Extract all overlapping 3-D patches from a volume.

    Args:
        vol:    3-D numpy array (D, H, W).
        patch:  Patch size as (pd, ph, pw).
        stride: Stride as (sd, sh, sw).

    Returns:
        List of numpy arrays, each of shape (pd, ph, pw).
    """
    D, H, W = vol.shape
    pd, ph, pw = patch
    sd, sh, sw = stride

    patches = []
    for z in range(0, D - pd + 1, sd):
        for y in range(0, H - ph + 1, sh):
            for x in range(0, W - pw + 1, sw):
                patches.append(vol[z:z+pd, y:y+ph, x:x+pw])
    return patches


def reconstruct_volume(
    patches: list,
    vol_shape: tuple,
    patch: tuple,
    stride: tuple,
) -> np.ndarray:
    """
    Average-stitch patches back into a full volume.

    Args:
        patches:   List of numpy arrays returned by extract_patches.
        vol_shape: Shape of the original volume (D, H, W).
        patch:     Patch size as (pd, ph, pw).
        stride:    Stride as (sd, sh, sw).

    Returns:
        Reconstructed volume as a float32 numpy array.
    """
    D, H, W = vol_shape
    pd, ph, pw = patch
    sd, sh, sw = stride

    out = np.zeros(vol_shape, dtype=np.float32)
    cnt = np.zeros(vol_shape, dtype=np.float32)

    idx = 0
    for z in range(0, D - pd + 1, sd):
        for y in range(0, H - ph + 1, sh):
            for x in range(0, W - pw + 1, sw):
                out[z:z+pd, y:y+ph, x:x+pw] += patches[idx]
                cnt[z:z+pd, y:y+ph, x:x+pw] += 1
                idx += 1

    return out / (cnt + 1e-8)
