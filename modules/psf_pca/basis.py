"""
PCA basis of the host star.

Ported from ``PCA_basis`` in ``lbti_altair_fizeau/modules/__init__.py`` (branch
``convert_contrast_to_masses_dev``) and ``PSFPCACubeMaker`` in ``modules/psf_pca_bases.py``, with
these changes:

* NaNs: a pixel is part of the basis if it is finite in at least ``min_finite_frac`` of the
  training frames (not only "finite in the first frame"); the remaining NaNs of each training
  frame are filled with the median training frame, so no frame is dropped for a few NaNs.
  Only frames with no finite pixels at all are dropped.
* The median training frame is kept as the first *mode* of the basis (mode 0), followed by the
  principal components of the median-subtracted frames. Fitting a free amplitude to mode 0
  lets a basis trained on unsaturated frames (e.g. through a neutral-density filter) fit the
  brighter saturated frames.
* Optionally each training frame is first normalized to unit sum over the basis pixels, so the
  components describe changes of PSF shape rather than of brightness.

The basis is written as a FITS cube (``write_basis``): slice 0 = median mode, slices 1..K = the
principal components, NaN outside the basis pixels; plus a ``FRAMES`` table of the training
frames and an ``EXPLVAR`` table of explained-variance ratios.
"""

import logging

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from sklearn.decomposition import PCA

from modules.shared.nan_utils import nan_combine

logger = logging.getLogger(__name__)


def build_basis(cube, n_modes, min_finite_frac=0.9, normalize=True, random_state=0):
    '''
    Build the host-star PCA basis from a cube of training frames.

    INPUTS:
    - cube (numpy array): (n_frames, ny, nx) training frames (star centered, may contain NaNs)
    - n_modes (int): Number of principal components (capped at n_frames - 1)
    - min_finite_frac (float): A pixel is in the basis if finite in at least this fraction of
      the (kept) training frames
    - normalize (bool): Normalize each frame to unit sum over the basis pixels first
    - random_state (int): Seed of the randomized SVD

    OUTPUTS:
    - modes (numpy array): float32 (1 + n_components, ny, nx); slice 0 is the median frame,
      the rest are the principal components; NaN outside the basis pixels
    - info (dict): ``kept`` (bool per input frame), ``basis_finite`` (bool (ny, nx)),
      ``explained_variance_ratio`` (array), ``norms`` (per kept frame; 1 if not normalized)
    '''
    cube = np.asarray(cube, dtype=np.float32)
    n_in = cube.shape[0]
    kept = np.isfinite(cube).reshape(n_in, -1).any(axis=1)
    if (~kept).any():
        logger.warning("Dropping %d of %d training frames with no finite pixels", (~kept).sum(), n_in)
    frames = cube[kept]
    n = frames.shape[0]
    if n < 2:
        raise ValueError(f"Need at least 2 usable training frames, have {n}")

    frac = np.isfinite(frames).mean(axis=0)
    basis_finite = frac >= min_finite_frac
    if not basis_finite.any():
        raise ValueError(f"No pixel is finite in >= {min_finite_frac:.0%} of the training frames")
    logger.info("Basis pixels: %d of %d (finite in >= %.0f%% of %d frames)",
                basis_finite.sum(), basis_finite.size, 100 * min_finite_frac, n)

    data = frames[:, basis_finite]  # (n, n_pix), may hold NaNs
    norms = np.ones(n)
    if normalize:
        norms = np.nansum(data, axis=1).astype(np.float64)
        bad = ~np.isfinite(norms) | (norms <= 0)
        if bad.any():
            raise ValueError(f"{bad.sum()} training frames have non-positive flux; cannot normalize")
        data = data / norms[:, None].astype(np.float32)

    median, _ = nan_combine(data[:, :], "median")
    n_nan = int(np.isnan(data).sum())
    if n_nan:
        logger.info("Filling %d NaN training pixels (%.2f%%) with the median frame", n_nan,
                    100. * n_nan / data.size)
        data = np.where(np.isnan(data), median[None, :], data)

    n_comp = int(min(n_modes, n - 1))
    if n_comp < n_modes:
        logger.warning("Only %d training frames: using %d principal components instead of %d", n, n_comp, n_modes)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=random_state)
    pca.fit(data - median[None, :])

    modes = np.full((1 + n_comp,) + cube.shape[1:], np.nan, dtype=np.float32)
    modes[0][basis_finite] = median
    modes[1:][:, basis_finite] = pca.components_.astype(np.float32)
    info = {"kept": kept, "basis_finite": basis_finite,
            "explained_variance_ratio": pca.explained_variance_ratio_, "norms": norms}
    return modes, info


def write_basis(path, modes, frames, explained_variance_ratio, extra=None):
    '''
    Write a basis cube with its training-frame and explained-variance tables.

    INPUTS:
    - path (str): Output FITS file
    - modes (numpy array): Output of ``build_basis``
    - frames (DataFrame): Training frames (``frame_num``, ``pa``, ...), one row per kept frame
    - explained_variance_ratio (array): Per principal component
    - extra (dict or None): Primary header keywords
    '''
    hdr = fits.Header()
    hdr["NMODES"] = (modes.shape[0] - 1, "principal components (slices 1..NMODES)")
    hdr["MODE0"] = ("median", "slice 0 is the median training frame")
    for key, value in (extra or {}).items():
        hdr[key] = value
    hdus = [fits.PrimaryHDU(modes.astype(np.float32), header=hdr),
            fits.BinTableHDU(Table.from_pandas(frames.reset_index(drop=True)), name="FRAMES"),
            fits.BinTableHDU(Table({"explained_variance_ratio": np.asarray(explained_variance_ratio)}),
                             name="EXPLVAR")]
    fits.HDUList(hdus).writeto(path, overwrite=True)


def read_basis(path):
    '''
    Read a basis written by ``write_basis``.

    INPUTS:
    - path (str): FITS file

    OUTPUTS:
    - modes (numpy array): float32 (1 + K, ny, nx)
    - frames (DataFrame): Training frames
    - header (Header): Primary header
    '''
    with fits.open(path) as hdul:
        modes = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
        frames = Table(hdul["FRAMES"].data).to_pandas()
    return modes, frames, header


def basis_frame_table(frame_nums, pas, norms):
    '''
    Training-frame table for ``write_basis``.

    INPUTS:
    - frame_nums, pas, norms (sequences): Per kept training frame

    OUTPUTS:
    - frames (DataFrame): ``frame_num``, ``pa``, ``norm``
    '''
    return pd.DataFrame({"frame_num": np.asarray(frame_nums, dtype=np.int64),
                         "pa": np.asarray(pas, dtype=float), "norm": np.asarray(norms, dtype=float)})
