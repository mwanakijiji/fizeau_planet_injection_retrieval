"""
NaN-aware array operations: rotation, sub-pixel shifts, smoothing and frame combination.

NaNs mark pixels with no data (off the detector, bad, saturated). These helpers keep every
finite value they can, and never let a NaN spread through an interpolation kernel.
"""

import warnings

import numpy as np
from scipy import ndimage


def rotate_with_nans(array, angle, order=3):
    '''
    Rotate a 2D array that contains NaNs (from ``ab_aur/modules/adi/frames.py``). NaNs are
    filled with 0 for the spline rotation and put back where the nearest-neighbour-rotated NaN
    mask is set; pixels rotated in from outside the array are NaN.

    For a fixed NaN mask the operation is linear in the finite values, which the sweep relies on.

    INPUTS:
    - array (numpy array): 2D array
    - angle (float): Rotation angle (degrees; ``scipy.ndimage.rotate`` convention)
    - order (int): Spline order

    OUTPUTS:
    - rotated (numpy array): Rotated array, same shape, with NaNs preserved
    '''
    nan_mask = np.isnan(array)
    filled = np.where(nan_mask, 0, array)
    rotated = ndimage.rotate(filled, angle, order=order, mode="constant", cval=np.nan, reshape=False)
    if nan_mask.any():
        rotated_mask = ndimage.rotate(nan_mask.astype(np.float32), angle, order=0, reshape=False) > 0.5
        rotated[rotated_mask] = np.nan
    return rotated


def shift_with_nans(array, dy, dx, order=3, nan_out=True):
    '''
    Sub-pixel shift of a 2D array with NaNs. NaNs are 0 for the spline shift; with ``nan_out``
    the NaN mask is shifted by the rounded offset and put back, otherwise the result has no
    NaNs (NaN input pixels and pixels shifted in from outside count as 0).

    INPUTS:
    - array (numpy array): 2D array
    - dy, dx (float): Shift along rows, columns (pix)
    - order (int): Spline order
    - nan_out (bool): Put the shifted NaN mask back (False: NaN -> 0 everywhere)

    OUTPUTS:
    - shifted (numpy array): Shifted array, same shape
    '''
    nan_mask = np.isnan(array)
    filled = np.where(nan_mask, 0, array)
    shifted = ndimage.shift(filled, (dy, dx), order=order, mode="constant", cval=0.)
    if nan_out and nan_mask.any():
        moved = ndimage.shift(nan_mask.astype(np.float32), (round(dy), round(dx)), order=0,
                              mode="constant", cval=0.) > 0.5
        shifted[moved] = np.nan
    return shifted


def nan_combine(cube, method="median", min_frames=1):
    '''
    Combine a cube along its first axis, ignoring NaNs.

    INPUTS:
    - cube (numpy array): (n_frames, ...) array
    - method (str): ``median`` or ``mean``
    - min_frames (int): Pixels with fewer finite values than this are NaN in the output

    OUTPUTS:
    - combined (numpy array): Combined image
    - n_finite (numpy array): Number of finite values per pixel (int32)
    '''
    n_finite = np.isfinite(cube).sum(axis=0).astype(np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN pixels
        if method == "median":
            combined = np.nanmedian(cube, axis=0)
        elif method == "mean":
            combined = np.nanmean(cube, axis=0)
        else:
            raise ValueError(f"Unknown combine method {method!r}; use median or mean")
    combined = np.asarray(combined, dtype=np.float32)
    combined[n_finite < max(int(min_frames), 1)] = np.nan
    return combined, n_finite


def nan_gaussian_smooth(image, sigma, min_weight=0.25):
    '''
    Gaussian smoothing that ignores NaNs (normalized convolution): ``G*(image*w) / G*w`` with
    ``w`` = 1 on finite pixels. Output pixels whose kernel weight on finite pixels is below
    ``min_weight`` are NaN.

    INPUTS:
    - image (numpy array): 2D image
    - sigma (float): Gaussian sigma (pix); 0 returns a copy
    - min_weight (float): Minimum fraction of the kernel weight on finite pixels

    OUTPUTS:
    - smoothed (numpy array): Smoothed image
    '''
    if sigma <= 0:
        return np.array(image, dtype=np.float32)
    finite = np.isfinite(image)
    num = ndimage.gaussian_filter(np.where(finite, image, 0.).astype(np.float64), sigma, mode="constant")
    den = ndimage.gaussian_filter(finite.astype(np.float64), sigma, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < min_weight] = np.nan
    return out.astype(np.float32)
