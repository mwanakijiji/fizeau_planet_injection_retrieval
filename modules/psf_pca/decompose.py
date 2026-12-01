"""
Frame-by-frame PCA decomposition of the host star.

Ported from ``fit_pca_star`` in ``lbti_altair_fizeau/modules/__init__.py`` (branch
``convert_contrast_to_masses_dev``): least-squares fit of the basis modes to the pixels of a
frame that are in its fit mask (``masks.fit_mask``), then reconstruction over *all* basis
pixels, so saturated or missing pixels are filled in by the fit to the pixels around them.

Differences from the old code:

* The median training frame is a fitted mode (mode 0; see ``basis.py``) rather than a fixed
  subtraction, so its amplitude is free.
* Optional non-overlapping fit regions (the old "tesselation" mask cube): each region is fit
  separately and every pixel's reconstruction comes from its own region.
* The fit uses the normal equations with a precomputed Gram matrix of the full basis, minus
  the contribution of the excluded pixels, which is much faster than a full least-squares
  solve per frame when only a few thousand pixels are excluded.

For a fixed fit mask the decomposition is linear in the data: the residuals of
``frame + A * planet`` are ``residual(frame) + A * residual(planet)``. The sweep relies on this.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class Decomposer:
    '''
    Fits a basis to frames, for a given number of modes.
    '''

    def __init__(self, modes, n_fit, regions=None, min_pix_per_mode=5):
        '''
        INPUTS:
        - modes (numpy array): (1 + K, ny, nx) basis from ``basis.build_basis`` (mode 0 = median)
        - n_fit (int): Number of principal components used (the median mode is always added)
        - regions (numpy array or None): bool (n_regions, ny, nx) non-overlapping fit regions;
          None = one region covering the whole frame
        - min_pix_per_mode (float): A frame (region) is fit only if it has at least
          ``min_pix_per_mode * (n_fit + 1)`` usable pixels
        '''
        k_avail = modes.shape[0] - 1
        if n_fit > k_avail:
            logger.warning("N_PCA_FIT = %d > %d components in the basis; using %d", n_fit, k_avail, k_avail)
            n_fit = k_avail
        self.n_fit = int(n_fit)
        self.shape = modes.shape[1:]
        self.basis_finite = np.isfinite(modes[:self.n_fit + 1]).all(axis=0)
        if regions is None:
            regions = self.basis_finite[None]
        else:
            regions = regions & self.basis_finite[None]
        self.regions = regions
        self.min_pix = min_pix_per_mode * (self.n_fit + 1)

        # per region: indices of its pixels, the modes there, and their Gram matrix
        self._idx, self._m, self._gram = [], [], []
        # (modes are scaled to unit norm within each region for a well-conditioned solve; the
        # coefficients are scaled back to the units of the input modes)
        self._scale = []
        for reg in regions:
            idx = np.flatnonzero(reg)
            m = modes[:self.n_fit + 1].reshape(self.n_fit + 1, -1)[:, idx].astype(np.float64)
            s = np.linalg.norm(m, axis=1)
            s[s == 0] = 1.
            m = m / s[:, None]
            self._idx.append(idx)
            self._m.append(m)
            self._gram.append(m @ m.T)
            self._scale.append(s)

    def fit(self, frame, mask):
        '''
        Fit one frame.

        INPUTS:
        - frame (numpy array): 2D frame
        - mask (numpy array): bool fit mask (True = use)

        OUTPUTS:
        - recon (numpy array): float32 reconstruction (NaN outside the basis / regions, and in
          regions that could not be fit)
        - coeffs (numpy array): (n_regions, n_fit + 1) coefficients (NaN where not fit)
        - n_used (numpy array): Pixels used per region
        '''
        flat = frame.reshape(-1)
        mflat = mask.reshape(-1)
        recon = np.full(flat.size, np.nan, dtype=np.float32)
        coeffs = np.full((len(self._idx), self.n_fit + 1), np.nan)
        n_used = np.zeros(len(self._idx), dtype=np.int64)
        for r, (idx, m, gram, s) in enumerate(zip(self._idx, self._m, self._gram, self._scale)):
            use = mflat[idx]
            n = int(use.sum())
            n_used[r] = n
            if n < self.min_pix:
                continue
            vals = flat[idx].astype(np.float64)
            vals_use = np.where(use, vals, 0.)
            rhs = m @ vals_use
            excl = ~use
            if excl.sum() < n:
                # Gram matrix of the used pixels = full Gram minus the excluded pixels
                m_ex = m[:, excl]
                g = gram - m_ex @ m_ex.T
            else:
                m_use = m[:, use]
                g = m_use @ m_use.T
            try:
                c = np.linalg.solve(g, rhs)
            except np.linalg.LinAlgError:
                c = np.linalg.lstsq(m[:, use].T, vals[use], rcond=None)[0]
            coeffs[r] = c / s
            recon[idx] = (c @ m).astype(np.float32)
        return recon.reshape(self.shape), coeffs, n_used

    def residual(self, frame, mask, resid_valid):
        '''
        Residual of one frame (frame - reconstruction), NaN where not valid.

        INPUTS:
        - frame (numpy array): 2D frame
        - mask (numpy array): bool fit mask
        - resid_valid (numpy array): bool, where the residual is kept (see ``residual_valid``)

        OUTPUTS:
        - resid (numpy array): float32 residual
        - recon (numpy array): float32 reconstruction
        - coeffs (numpy array): Coefficients
        '''
        recon, coeffs, _ = self.fit(frame, mask)
        resid = (frame - recon).astype(np.float32)
        resid[~resid_valid] = np.nan
        return resid, recon, coeffs


def residual_valid(frame, saturated, basis_finite):
    '''
    Pixels where a residual is meaningful: finite data, inside the basis, not saturated.

    INPUTS:
    - frame (numpy array): 2D frame (the original, before any injection)
    - saturated (numpy array): bool saturation mask
    - basis_finite (numpy array): bool basis pixels

    OUTPUTS:
    - valid (numpy array): bool
    '''
    return np.isfinite(frame) & basis_finite & ~saturated
