"""Host-star PCA basis and frame-by-frame decomposition: saturated cores are filled in, NaNs
are tolerated, and the fit is linear in the data for fixed masks."""
import numpy as np

from modules.injection.inject import planet_frame
from modules.psf_pca.basis import build_basis
from modules.psf_pca.decompose import Decomposer, residual_valid
from modules.psf_pca.masks import fit_mask, saturation_mask
from modules.retrieval.adi import derotate_frame
from tests.synth import psf, random_psf

SHAPE = (61, 61)


def _training(rng, n=40, amp=1000.):
    return np.stack([random_psf(rng, SHAPE, amp) for _ in range(n)])


def test_saturation_mask_dilation():
    img = np.zeros((11, 11))
    img[5, 5] = 10
    img[0, 0] = np.nan
    assert saturation_mask(img, 5, 0).sum() == 1
    assert saturation_mask(img, 5, 1).sum() == 5
    assert saturation_mask(img, None).sum() == 0


def test_basis_shapes_and_median_mode():
    rng = np.random.default_rng(1)
    modes, info = build_basis(_training(rng), 10)
    assert modes.shape == (11,) + SHAPE
    assert info["kept"].all() and info["basis_finite"].all()
    # mode 0 is the (normalized) median frame: positive, peaked at the center
    assert np.nanargmax(modes[0]) == SHAPE[0] * SHAPE[1] // 2


def test_basis_tolerates_scattered_nans_and_empty_frames():
    rng = np.random.default_rng(2)
    cube = _training(rng)
    cube[rng.random(cube.shape) < 0.02] = np.nan  # 2% scattered NaNs
    cube[3] = np.nan                               # one frame with no data
    cube[:, :2, :] = np.nan                        # two rows missing everywhere
    # (with 2% random NaNs, some pixels are NaN in > 10% of 39 frames by chance; 80% is safe)
    modes, info = build_basis(cube, 10, min_finite_frac=0.8)
    assert info["kept"].sum() == 39
    assert np.isnan(modes[:, :2, :]).all()
    assert np.isfinite(modes[:, 2:, :]).all()


def test_saturated_core_is_reconstructed():
    rng = np.random.default_rng(3)
    modes, _ = build_basis(_training(rng, 60), 15)
    dec = Decomposer(modes, 15)
    true = random_psf(rng, SHAPE, amp=10000.)  # 10x brighter than the training frames
    sat_level = 3000.
    frame = np.minimum(true, sat_level) + rng.normal(0, 1., SHAPE).astype(np.float32)
    fmask, sat = fit_mask(frame, dec.basis_finite, sat_threshold=sat_level * 0.99, sat_dilate_pix=1)
    assert sat.sum() > 10
    recon, coeffs, n_used = dec.fit(frame, fmask)
    core = true > sat_level
    # the reconstruction recovers the unseen core to a few percent
    assert np.abs(recon[core] - true[core]).max() / true.max() < 0.05
    assert abs(recon.sum() / true.sum() - 1) < 0.02


def test_fit_with_nan_quadrant():
    rng = np.random.default_rng(4)
    modes, _ = build_basis(_training(rng, 60), 15)
    dec = Decomposer(modes, 15)
    true = random_psf(rng, SHAPE)
    frame = true + rng.normal(0, 1., SHAPE).astype(np.float32)
    frame[:30, :30] = np.nan
    fmask, sat = fit_mask(frame, dec.basis_finite)
    recon, _, _ = dec.fit(frame, fmask)
    assert np.isfinite(recon).all()  # filled in under the NaN quadrant too
    assert np.abs(recon - true).max() / true.max() < 0.05
    resid, _, _ = dec.residual(frame, fmask, residual_valid(frame, sat, dec.basis_finite))
    assert np.isnan(resid[:30, :30]).all() and np.isfinite(resid[30:, 30:]).all()


def test_too_few_pixels_gives_nan_not_error():
    rng = np.random.default_rng(5)
    modes, _ = build_basis(_training(rng), 10)
    dec = Decomposer(modes, 10, min_pix_per_mode=5)
    frame = np.full(SHAPE, np.nan, np.float32)
    frame[30, 30:40] = 1.
    recon, coeffs, n_used = dec.fit(frame, np.isfinite(frame))
    assert np.isnan(recon).all() and np.isnan(coeffs).all() and n_used[0] == 10


def test_regions_fit_separately():
    rng = np.random.default_rng(6)
    modes, _ = build_basis(_training(rng, 60), 15)
    regions = np.zeros((2,) + SHAPE, bool)
    regions[0, :, :30] = True
    regions[1, :, 30:] = True
    dec = Decomposer(modes, 15, regions=regions)
    frame = random_psf(rng, SHAPE)
    recon, coeffs, n_used = dec.fit(frame, np.ones(SHAPE, bool))
    assert coeffs.shape == (2, 16) and np.isfinite(recon).all()


def test_decomposition_and_derotation_are_linear():
    """residual(frame + A*planet) == residual(frame) + A*residual(planet) for fixed masks, and
    the same after derotation; the sweep relies on this."""
    rng = np.random.default_rng(7)
    modes, _ = build_basis(_training(rng, 60), 15)
    dec = Decomposer(modes, 15)
    frame = np.minimum(random_psf(rng, SHAPE, 10000.), 3000.) + rng.normal(0, 1, SHAPE).astype(np.float32)
    frame[:5, :] = np.nan
    fmask, sat = fit_mask(frame, dec.basis_finite, 2900., 1)
    valid = residual_valid(frame, sat, dec.basis_finite)
    host_recon, _, _ = dec.fit(frame, fmask)
    planet = planet_frame(host_recon, -12.3, 8.7, 1.)
    a, pa = 3e-3, 17.
    r_full = dec.residual(frame + a * planet, fmask, valid)[0]
    r_host = dec.residual(frame, fmask, valid)[0]
    r_pl = dec.residual(planet, fmask, valid)[0]
    assert np.array_equal(np.isnan(r_full), np.isnan(r_host + a * r_pl))
    ok = np.isfinite(r_full)
    assert np.allclose(r_full[ok], (r_host + a * r_pl)[ok], atol=1e-3 * np.nanmax(np.abs(r_full)))
    d_full = derotate_frame(r_full, pa)
    d_sum = derotate_frame(r_host, pa) + a * derotate_frame(r_pl, pa)
    ok = np.isfinite(d_full)
    assert np.array_equal(ok, np.isfinite(d_sum))
    assert np.allclose(d_full[ok], d_sum[ok], atol=1e-3 * np.nanmax(np.abs(d_full)))
