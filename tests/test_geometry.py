"""Sky <-> detector geometry, and the closed loop: a planet injected with the injection
geometry lands at its requested sky position after the ab_aur derotation."""
import numpy as np
import pytest

from modules.injection.inject import planet_cube, positions_table
from modules.retrieval.adi import adi_image, derotate_frame
from modules.shared import geometry
from tests.synth import psf


def test_polar_xy_round_trip():
    r, th = 10., np.array([0., 45., 90., 200., 359.])
    x, y = geometry.sky_xy_from_polar(r, th)
    r2, th2 = geometry.polar_from_sky_xy(x, y)
    assert np.allclose(r2, r) and np.allclose(th2, th)


def test_north_up_east_left():
    x, y = geometry.sky_xy_from_polar(1., 0.)
    assert np.isclose(x, 0) and np.isclose(y, 1)   # North = +y
    x, y = geometry.sky_xy_from_polar(1., 90.)
    assert np.isclose(x, -1) and np.isclose(y, 0)  # East = -x


@pytest.mark.parametrize("sign", [-1, 1])
def test_sky_detector_inverse(sign):
    x, y, pa = 3., -7., 33.
    xd, yd = geometry.sky_to_detector(x, y, pa, sign)
    assert np.allclose(geometry.detector_to_sky(xd, yd, pa, sign), (x, y))
    assert np.isclose(np.hypot(xd, yd), np.hypot(x, y))


def test_ab_aur_legacy_north_formula():
    # with DEROTATE_SIGN = -1, the injection offset equals the north=True branch of the legacy
    # polar_to_xy in ab_aur/modules/__init__.py: x = R sin(-theta + PA), y = R cos(-theta + PA)
    r, th, pa = 12., 40., 25.
    xd, yd = geometry.sky_to_detector(*geometry.sky_xy_from_polar(r, th), pa, -1)
    assert np.isclose(xd, r * np.sin(np.radians(-th + pa)))
    assert np.isclose(yd, r * np.cos(np.radians(-th + pa)))


def _peak(img, half=3):
    '''Centroid (x, y offsets from the center) in a box around the brightest pixel.'''
    ny, nx = img.shape
    j = np.nanargmax(img)
    py, px = j // nx, j % nx
    box = np.nan_to_num(img[py - half:py + half + 1, px - half:px + half + 1])
    box = np.clip(box, 0, None)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    cx = px + (box * xx).sum() / box.sum()
    cy = py + (box * yy).sum() / box.sum()
    return cx - (nx - 1) / 2., cy - (ny - 1) / 2.


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("pa", [-60., -10., 0., 25., 80.])
def test_closed_loop_single_frame(pa, sign):
    shape = (81, 81)
    recon = psf(shape, amp=1., sigma=2.0, fringe=0.)
    x_sky, y_sky = geometry.sky_xy_from_polar(20., 40.)
    planet = planet_cube(recon[None], [pa], x_sky, y_sky, 1., derotate_sign=sign)[0]
    derot = derotate_frame(planet, pa, derotate_sign=sign)
    px, py = _peak(derot)
    assert np.hypot(px - x_sky, py - y_sky) <= 0.75


def test_closed_loop_adi_median():
    shape = (81, 81)
    pas = np.linspace(-50, 50, 21)
    recon = np.repeat(psf(shape, amp=1., sigma=2.0, fringe=0.)[None], len(pas), axis=0)
    x_sky, y_sky = geometry.sky_xy_from_polar(25., 300.)
    planets = planet_cube(recon, pas, x_sky, y_sky, 1.)
    img, nfin = adi_image(planets, pas)
    px, py = _peak(img)
    assert np.hypot(px - x_sky, py - y_sky) <= 0.5


def test_positions_table_units():
    t = positions_table("polar", "asec", positions=[(0.107, 90.)], plate_scale_asec=0.0107, lod_pix=9.)
    assert np.isclose(t["rad_pix"].iat[0], 10.) and np.isclose(t["x_sky_pix"].iat[0], -10.)
    t = positions_table("xy", "pix", positions=[(3., 4.)])
    assert np.isclose(t["rad_pix"].iat[0], 5.)
    t = positions_table("polar", "lambda_over_D", radii=[1, 2], angles=[0, 90, 180], lod_pix=9.)
    assert len(t) == 6 and np.isclose(t["rad_pix"].max(), 18.)
