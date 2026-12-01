"""
Pixel masks for the host-star PCA fit.

Each frame gets a boolean *fit mask* (True = pixel used in the least-squares fit), built from
the frame itself and fixed after that, so that the fit stays linear when fake planets are
added later:

    fit = finite(frame) & finite(basis) & ~saturated(frame) & static_mask & in_fit_annulus

Saturated pixels (above ``SAT_THRESHOLD``, grown by ``SAT_DILATE_PIX``) are left out of the fit,
and the PCA reconstruction fills them in from the unsaturated pixels around them.
"""

import numpy as np
from astropy.io import fits
from scipy import ndimage


def saturation_mask(frame, threshold, dilate_pix=0):
    '''
    Pixels at or above a saturation threshold, grown by a disk of radius ``dilate_pix``.

    INPUTS:
    - frame (numpy array): 2D frame (NaNs are never saturated)
    - threshold (float or None): Saturation level; None or inf gives an empty mask
    - dilate_pix (float): Radius (pix) of the disk the mask is grown by (0: no growth)

    OUTPUTS:
    - mask (numpy array): bool, True = saturated
    '''
    if threshold is None or not np.isfinite(threshold):
        return np.zeros(frame.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        mask = np.nan_to_num(frame, nan=-np.inf) >= threshold
    if dilate_pix > 0 and mask.any():
        r = int(np.ceil(dilate_pix))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mask = ndimage.binary_dilation(mask, structure=(yy ** 2 + xx ** 2) <= dilate_pix ** 2)
    return mask


def annulus_mask(shape, r_min=0., r_max=np.inf, center=None):
    '''
    Pixels with ``r_min <= r <= r_max`` from ``center``.

    INPUTS:
    - shape (tuple): (ny, nx)
    - r_min, r_max (float): Radii (pix)
    - center (tuple or None): (y, x); None is the array center ((n-1)/2)

    OUTPUTS:
    - mask (numpy array): bool
    '''
    ny, nx = shape
    cy, cx = ((ny - 1) / 2., (nx - 1) / 2.) if center is None else center
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(yy - cy, xx - cx)
    return (r >= r_min) & (r <= r_max)


def read_static_mask(path, shape):
    '''
    Read a static mask file (nonzero finite = use, 0 or NaN = exclude).

    INPUTS:
    - path (str): FITS file (2D, same shape as the frames)
    - shape (tuple): Expected shape

    OUTPUTS:
    - mask (numpy array): bool, True = use
    '''
    data = fits.getdata(path)
    if data.shape != tuple(shape):
        raise ValueError(f"Static mask {path} has shape {data.shape}, frames have {shape}")
    return np.isfinite(data) & (data != 0)


def read_region_masks(path, shape):
    '''
    Read a cube of fit regions (one slice per region; nonzero finite = in the region). Each
    region gets its own PCA fit. Regions must not overlap (so every pixel's residual comes from
    exactly one fit, which keeps the fit linear in the data).

    INPUTS:
    - path (str): FITS cube (n_regions, ny, nx)
    - shape (tuple): Frame shape

    OUTPUTS:
    - regions (numpy array): bool (n_regions, ny, nx)
    '''
    data = fits.getdata(path)
    if data.ndim == 2:
        data = data[None]
    if data.shape[1:] != tuple(shape):
        raise ValueError(f"Region mask cube {path} has frames of shape {data.shape[1:]}, frames have {shape}")
    regions = np.isfinite(data) & (data != 0)
    if (regions.sum(axis=0) > 1).any():
        raise ValueError(f"Regions in {path} overlap; each pixel may belong to at most one region")
    return regions


def fit_mask(frame, basis_finite, sat_threshold=None, sat_dilate_pix=0, static=None):
    '''
    Fit mask of one frame (see the module docstring).

    INPUTS:
    - frame (numpy array): 2D frame
    - basis_finite (numpy array): bool, pixels where the PCA basis is defined
    - sat_threshold (float or None): Saturation level
    - sat_dilate_pix (float): Growth radius of the saturation mask
    - static (numpy array or None): bool, True = pixel may be used (e.g. fit annulus, bad areas)

    OUTPUTS:
    - mask (numpy array): bool, True = used in the fit
    - saturated (numpy array): bool, the (grown) saturation mask
    '''
    saturated = saturation_mask(frame, sat_threshold, sat_dilate_pix)
    mask = np.isfinite(frame) & basis_finite & ~saturated
    if static is not None:
        mask &= static
    return mask, saturated
