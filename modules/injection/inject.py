"""
Fake-planet injection.

Ported from ``FakePlanetInjectorCube`` in ``lbti_altair_fizeau/modules/injection_ADI.py``
(branch ``convert_contrast_to_masses_dev``): the planet in each frame is a copy of that frame's
own PCA reconstruction of the host star (``psf_pca.decompose``), which is unsaturated even
where the host is saturated, shifted to the planet's detector position for the frame's
parallactic angle and scaled by the contrast ``ampl``. So ``ampl`` is the planet/host flux
ratio, measured on the same PSF.

Positions are given on the sky (North up, East left; ``shared.geometry``), and converted to a
detector offset per frame with ``geometry.sky_to_detector``.
"""

import numpy as np
import pandas as pd

from modules.shared import geometry
from modules.shared.nan_utils import shift_with_nans


def planet_frame(recon, x_det, y_det, ampl=1., order=3):
    '''
    A planet image: the host reconstruction shifted by a detector offset and scaled. NaNs of
    the reconstruction (outside the basis) count as zero flux, so the planet has no NaNs.

    INPUTS:
    - recon (numpy array): 2D host reconstruction, star at the array center
    - x_det, y_det (float): Detector offset of the planet from the star (pix; columns, rows)
    - ampl (float): Contrast (planet / host flux)
    - order (int): Spline order of the shift

    OUTPUTS:
    - planet (numpy array): float32 2D planet image
    '''
    return (ampl * shift_with_nans(recon, y_det, x_det, order=order, nan_out=False)).astype(np.float32)


def planet_cube(recon_cube, pas, x_sky, y_sky, ampl=1., derotate_sign=-1, order=3):
    '''
    Planet images for a whole cube.

    INPUTS:
    - recon_cube (numpy array): (n, ny, nx) host reconstructions
    - pas (array): Parallactic angles (deg), one per frame
    - x_sky, y_sky (float): Sky offset of the planet (pix)
    - ampl (float): Contrast
    - derotate_sign (int): See ``geometry.derotation_angle``
    - order (int): Spline order

    OUTPUTS:
    - planets (numpy array): float32 (n, ny, nx)
    '''
    x_det, y_det = geometry.sky_to_detector(x_sky, y_sky, np.asarray(pas), derotate_sign)
    out = np.empty(recon_cube.shape, dtype=np.float32)
    for i in range(recon_cube.shape[0]):
        out[i] = planet_frame(recon_cube[i], x_det[i], y_det[i], ampl, order)
    return out


def inject_cube(cube, recon_cube, pas, x_sky, y_sky, ampl, derotate_sign=-1, order=3):
    '''
    Add a planet to every frame of a cube (NaN pixels of the data stay NaN).

    INPUTS:
    - cube (numpy array): (n, ny, nx) science frames
    - recon_cube, pas, x_sky, y_sky, ampl, derotate_sign, order: As in ``planet_cube``

    OUTPUTS:
    - injected (numpy array): float32 (n, ny, nx)
    '''
    return (cube + planet_cube(recon_cube, pas, x_sky, y_sky, ampl, derotate_sign, order)).astype(np.float32)


def parse_pairs(text):
    '''
    Parse ``"a,b; c,d; ..."`` into a list of float pairs.

    INPUTS:
    - text (str): Semicolon-separated pairs

    OUTPUTS:
    - pairs (list of tuple): ``[(a, b), (c, d), ...]``
    '''
    pairs = []
    for tok in text.replace("\n", ";").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Position must be a pair 'a, b', got {tok!r}")
        pairs.append((float(parts[0]), float(parts[1])))
    return pairs


def parse_list(text):
    '''
    Parse ``"a, b, c"`` into a list of floats (blank -> empty list).

    INPUTS:
    - text (str): Comma-separated numbers

    OUTPUTS:
    - values (list of float)
    '''
    return [float(t) for t in (text or "").replace(";", ",").split(",") if t.strip()]


def positions_table(coords, units, positions=None, radii=None, angles=None, plate_scale_asec=None,
                    lod_pix=None):
    '''
    Table of injection positions on the sky.

    INPUTS:
    - coords (str): ``polar`` (pairs are radius, angle E of N in deg) or ``xy`` (pairs are sky
      offsets x, y: East is -x, North is +y)
    - units (str): Unit of radii / offsets: ``pix``, ``asec`` or ``lambda_over_D``
    - positions (list of tuple or None): Explicit pairs
    - radii, angles (list of float or None): Grid (every radius at every angle; polar only),
      used in addition to ``positions``
    - plate_scale_asec (float): Plate scale (arcsec/pix)
    - lod_pix (float): lambda/D (pix)

    OUTPUTS:
    - table (DataFrame): One row per position: ``pos_id``, ``x_sky_pix``, ``y_sky_pix``,
      ``rad_pix``, ``angle_deg`` (E of N), ``rad_asec``, ``rad_lod``
    '''
    coords = coords.strip().lower()
    rows = []
    pairs = list(positions or [])
    if radii and angles:
        if coords != "polar":
            raise ValueError("RADII x ANGLES grids need COORDS = polar")
        pairs += [(r, a) for r in radii for a in angles]
    if not pairs:
        raise ValueError("No injection positions: set [injection_positions] RADII and ANGLES, or EXTRA_POSITIONS")
    for a, b in pairs:
        if coords == "polar":
            r_pix = float(geometry.to_pixels(a, units, plate_scale_asec, lod_pix))
            x, y = geometry.sky_xy_from_polar(r_pix, b)
        elif coords == "xy":
            x = float(geometry.to_pixels(a, units, plate_scale_asec, lod_pix))
            y = float(geometry.to_pixels(b, units, plate_scale_asec, lod_pix))
        else:
            raise ValueError(f"COORDS must be polar or xy, got {coords!r}")
        r_pix, theta = geometry.polar_from_sky_xy(x, y)
        rows.append({"x_sky_pix": float(x), "y_sky_pix": float(y), "rad_pix": float(r_pix),
                     "angle_deg": float(theta)})
    table = pd.DataFrame(rows)
    table.insert(0, "pos_id", np.arange(len(table)))
    table["rad_asec"] = table["rad_pix"] * plate_scale_asec if plate_scale_asec else np.nan
    table["rad_lod"] = table["rad_pix"] / lod_pix if lod_pix else np.nan
    return table
