"""
Signal-to-noise of a companion at a known position in an ADI image.

Ported from ``Detection`` (``noise_option = 'necklace'``) in
``lbti_altair_fizeau/modules/detection.py`` and the small-sample correction of
``one_d_modern_contrast`` in ``modules/sensitivity.py`` (branch ``convert_contrast_to_masses_dev``):

1. Smooth the image with a Gaussian of sigma ``smooth_sigma_fwhm * FWHM`` (NaN-aware).
2. Signal = maximum of the smoothed image within ``signal_radius`` of the companion position
   (``stat = 'max'``), or the smoothed value at the position (``stat = 'center'``).
3. Noise: a "necklace" of beads at the same radius, one FWHM apart, leaving out those within
   ``exclude_fwhm * FWHM`` of the companion. Each bead is measured with the same statistic as
   the signal. Beads with no finite pixels are dropped.
4. S/N = signal / std(beads) (classical, as in the old ``detection.py``), or, with
   ``mawet = True``, the two-sample t statistic of Mawet et al. (2014):
   ``(signal - mean(beads)) / (std(beads, ddof=1) * sqrt(1 + 1/n_beads))``.

If fewer than ``min_beads`` beads are left, S/N is NaN.
"""

import numpy as np

from modules.shared.nan_utils import nan_gaussian_smooth


def _measure(smoothed, y, x, radius, stat, yy, xx):
    '''
    Signal statistic at (y, x) in a smoothed image (NaN if no finite pixels).

    INPUTS:
    - smoothed (numpy array): 2D image
    - y, x (float): Position (array indices)
    - radius (float): Aperture radius (pix), for ``stat = 'max'``
    - stat (str): ``max`` or ``center``
    - yy, xx (numpy arrays): Index grids of the image

    OUTPUTS:
    - value (float)
    '''
    if stat == "center":
        iy, ix = int(round(y)), int(round(x))
        if 0 <= iy < smoothed.shape[0] and 0 <= ix < smoothed.shape[1]:
            return float(smoothed[iy, ix])
        return np.nan
    sel = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    vals = smoothed[sel]
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if vals.size else np.nan


def necklace_snr(image, x_sky, y_sky, fwhm, center=None, smooth_sigma_fwhm=0.5, signal_radius=2.,
                 stat="max", exclude_fwhm=1.5, mawet=True, min_beads=3, smoothed=None):
    '''
    S/N of a companion at a known sky offset (see the module docstring).

    INPUTS:
    - image (numpy array): Derotated, combined image (North up, star at ``center``)
    - x_sky, y_sky (float): Companion offset from the star (pix; columns, rows)
    - fwhm (float): PSF FWHM (pix): bead spacing and smoothing scale
    - center (tuple or None): Star (y, x); None = array center ((n-1)/2)
    - smooth_sigma_fwhm (float): Smoothing sigma in units of FWHM (0 = no smoothing)
    - signal_radius (float): Radius (pix) of the aperture for ``stat = 'max'``
    - stat (str): ``max`` or ``center``
    - exclude_fwhm (float): Beads closer than this many FWHM to the companion are left out
    - mawet (bool): Use the Mawet et al. (2014) small-sample statistic
    - min_beads (int): Minimum number of beads for a valid S/N
    - smoothed (numpy array or None): Pre-smoothed image (skips step 1)

    OUTPUTS:
    - result (dict): ``signal``, ``noise`` (std of beads, ddof=1), ``bead_mean``, ``n_beads``,
      ``s2n``, ``bead_x``, ``bead_y`` (sky offsets of the beads used)
    '''
    ny, nx = image.shape
    cy, cx = ((ny - 1) / 2., (nx - 1) / 2.) if center is None else center
    if smoothed is None:
        smoothed = nan_gaussian_smooth(image, smooth_sigma_fwhm * fwhm)
    yy, xx = np.mgrid[:ny, :nx]

    signal = _measure(smoothed, cy + y_sky, cx + x_sky, signal_radius, stat, yy, xx)

    r = float(np.hypot(x_sky, y_sky))
    phi0 = np.arctan2(y_sky, x_sky)
    n_slots = int(np.floor(2 * np.pi * r / fwhm)) if r > 0 else 0
    beads, bx, by = [], [], []
    for k in range(1, n_slots):
        phi = phi0 + 2 * np.pi * k / n_slots
        x, y = r * np.cos(phi), r * np.sin(phi)
        if np.hypot(x - x_sky, y - y_sky) < exclude_fwhm * fwhm:
            continue
        v = _measure(smoothed, cy + y, cx + x, signal_radius, stat, yy, xx)
        if np.isfinite(v):
            beads.append(v)
            bx.append(x)
            by.append(y)
    beads = np.asarray(beads)
    n = beads.size
    out = {"signal": signal, "noise": np.nan, "bead_mean": np.nan, "n_beads": int(n), "s2n": np.nan,
           "bead_x": np.asarray(bx), "bead_y": np.asarray(by)}
    if n < max(min_beads, 2) or not np.isfinite(signal):
        return out
    noise = float(np.std(beads, ddof=1))
    out["noise"] = noise
    out["bead_mean"] = float(beads.mean())
    if noise > 0:
        if mawet:
            out["s2n"] = (signal - beads.mean()) / (noise * np.sqrt(1. + 1. / n))
        else:
            out["s2n"] = signal / noise
    return out


def ring_mask(shape, r, half_width, center=None):
    '''
    Pixels within ``half_width`` of radius ``r`` (the pixels the S/N of a companion at radius
    ``r`` depends on, if ``half_width`` covers the apertures plus the smoothing kernel).

    INPUTS:
    - shape (tuple): (ny, nx)
    - r (float): Radius (pix)
    - half_width (float): Half-width (pix)
    - center (tuple or None): (y, x); None = array center

    OUTPUTS:
    - mask (numpy array): bool
    '''
    ny, nx = shape
    cy, cx = ((ny - 1) / 2., (nx - 1) / 2.) if center is None else center
    yy, xx = np.mgrid[:ny, :nx]
    return np.abs(np.hypot(yy - cy, xx - cx) - r) <= half_width
