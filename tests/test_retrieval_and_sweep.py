"""NaN utilities, S/N measurement, and the contrast search."""
import numpy as np
import pytest

from modules.retrieval.snr import necklace_snr, ring_mask
from modules.shared.nan_utils import nan_combine, nan_gaussian_smooth, rotate_with_nans, shift_with_nans
from modules.sweep.bisect import log_bisect
from tests.synth import psf


def test_rotate_with_nans_keeps_nans_local():
    a = np.ones((41, 41), np.float32)
    a[20, 30] = np.nan
    r = rotate_with_nans(a, 90.)
    assert 0 < np.isnan(r[5:-5, 5:-5]).sum() <= 2  # the NaN moved, did not spread
    assert np.isfinite(r[20, 20])


def test_shift_with_nans_modes():
    a = np.zeros((21, 21), np.float32)
    a[10, 10] = 1.
    a[5, 5] = np.nan  # shifted to (7, 2)
    s = shift_with_nans(a, 2., -3., nan_out=False)
    assert np.isfinite(s).all() and np.unravel_index(np.argmax(s), s.shape) == (12, 7)
    s = shift_with_nans(a, 2., -3., nan_out=True)
    assert np.isnan(s).sum() == 1


def test_nan_combine_counts_and_min_frames():
    cube = np.ones((5, 3, 3), np.float32)
    cube[:4, 0, 0] = np.nan
    cube[:, 1, 1] = np.nan
    img, n = nan_combine(cube, "median", min_frames=2)
    assert n[0, 0] == 1 and np.isnan(img[0, 0]) and np.isnan(img[1, 1]) and img[2, 2] == 1
    img, _ = nan_combine(cube, "mean", min_frames=1)
    assert img[0, 0] == 1


def test_nan_smooth_ignores_nans():
    a = np.ones((31, 31), np.float32)
    a[10:20, 10:20] = np.nan
    s = nan_gaussian_smooth(a, 2.)
    assert np.allclose(s[np.isfinite(s)], 1.)
    assert np.isfinite(s[15, 9])  # next to the NaN block, still defined


def _planet_image(amp, r=25., theta=60., noise=1., size=101, seed=0):
    rng = np.random.default_rng(seed)
    x = -r * np.sin(np.radians(theta))
    y = r * np.cos(np.radians(theta))
    img = psf((size, size), amp=amp, sigma=2.5, fringe=0., dx=x, dy=y) + rng.normal(0, noise, (size, size))
    return img.astype(np.float32), x, y


def test_snr_scales_with_amplitude():
    s = []
    for amp in (0., 5., 20.):
        img, x, y = _planet_image(amp)
        s.append(necklace_snr(img, x, y, fwhm=6.)["s2n"])
    assert abs(s[0]) < 4 and s[1] < s[2] and s[2] > 10


def test_snr_classical_vs_mawet():
    img, x, y = _planet_image(20.)
    a = necklace_snr(img, x, y, fwhm=6., mawet=False)
    b = necklace_snr(img, x, y, fwhm=6., mawet=True)
    assert a["n_beads"] == b["n_beads"] > 10 and a["s2n"] > b["s2n"] > 0


def test_snr_beads_off_frame_are_dropped():
    img, x, y = _planet_image(20., r=25.)
    full = necklace_snr(img, x, y, fwhm=6.)
    img[:, 70:] = np.nan  # remove the right part of the ring (the planet is on the left)
    part = necklace_snr(img, x, y, fwhm=6.)
    assert 3 <= part["n_beads"] < full["n_beads"] and np.isfinite(part["s2n"])


def test_snr_too_few_beads_is_nan():
    img, x, y = _planet_image(20., r=6.)
    res = necklace_snr(img, x, y, fwhm=6., min_beads=10)
    assert np.isnan(res["s2n"])


def test_ring_mask():
    m = ring_mask((51, 51), 10., 2.)
    assert m[25, 35] and not m[25, 25] and not m[25, 45]


@pytest.mark.parametrize("a0", [1e-6, 1e-3, 0.5])
def test_bisect_converges(a0):
    a_true = 2.3e-4  # S/N = 5 at this contrast
    hist, res = log_bisect(lambda a: {"s2n": 5. * a / a_true}, a0, target=5., tol=0.05, a_min=1e-9, a_max=1.)
    assert res["status"] == "converged"
    assert abs(res["s2n_final"] - 5.) <= 0.05 and abs(res["ampl_final"] / a_true - 1) < 0.02
    assert all(h["ampl"] > 0 for h in hist)


def test_bisect_no_bracket_and_nan():
    _, res = log_bisect(lambda a: {"s2n": 1.}, 1e-3, target=5., a_max=1.)
    assert res["status"] == "no_bracket_high"
    _, res = log_bisect(lambda a: {"s2n": 10.}, 1e-3, target=5., a_min=1e-6)
    assert res["status"] == "no_bracket_low"
    _, res = log_bisect(lambda a: {"s2n": np.nan}, 1e-3, target=5.)
    assert res["status"] == "snr_nan"


def test_bisect_max_trials_interpolates():
    hist, res = log_bisect(lambda a: {"s2n": 5. * a / 3e-4}, 1e-3, target=5., tol=1e-9, max_trials=6)
    assert res["status"] == "max_trials" and len(hist) == 6
    assert res["ampl_lo"] < 3e-4 < res["ampl_hi"] and abs(res["ampl_final"] / 3e-4 - 1) < 0.2
