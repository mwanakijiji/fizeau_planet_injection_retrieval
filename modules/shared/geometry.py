"""
Sky <-> detector geometry, and unit conversions.

Convention (the derotation of the ``ab_aur`` pipeline, ``ab_aur/modules/adi/frames.py``):

* A detector frame is derotated to North up, East left with
  ``rotate_with_nans(frame, angle=DEROTATE_SIGN * PA)``, where ``PA`` is the parallactic angle
  (header ``LBT_PARA``) and ``DEROTATE_SIGN = -1`` (ab_aur: ``angle=-LBT_PARA``).
  ``rotate_with_nans`` wraps ``scipy.ndimage.rotate``.

* Positions on the sky are offsets from the star in the derotated image, in pixels:
  ``x`` along columns (increasing to the right), ``y`` along rows (increasing upward when the
  image is displayed with ``origin='lower'``). North is +y and East is -x, so a companion at
  radius ``r`` and position angle ``theta`` (degrees East of North) is at
  ``(x, y) = (-r sin(theta), r cos(theta))``.

* The detector offset where a companion must be *injected* in a frame with parallactic angle
  ``PA`` is the exact inverse of the derotation (``sky_to_detector``), so derotating the
  injected frame puts it back at its sky position (checked in ``tests/test_geometry.py``).

  ``scipy.ndimage.rotate(a, angle)`` moves a point at math angle ``phi`` (counter-clockwise
  from +x, with +y up) to ``phi - angle``. Derotation by ``angle = s * PA`` therefore maps a
  detector offset at ``phi_det`` to ``phi_sky = phi_det - s * PA``, and injection rotates the
  sky offset by ``+s * PA``. For ``s = -1`` this gives
  ``x_det = r sin(-theta + PA)``, ``y_det = r cos(-theta + PA)``, which is the ``north=True``
  branch of the legacy ``polar_to_xy`` in ``ab_aur/modules/__init__.py``.
"""

import numpy as np

ASEC_PER_RAD = 180. / np.pi * 3600.


def sky_xy_from_polar(r, theta_deg):
    '''
    Sky offset (derotated, North up, East left) from radius and position angle.

    INPUTS:
    - r (float or array): Radius (any unit; the output has the same unit)
    - theta_deg (float or array): Position angle, degrees East of North

    OUTPUTS:
    - x (float or array): Offset along columns
    - y (float or array): Offset along rows
    '''
    t = np.radians(theta_deg)
    return -np.asarray(r) * np.sin(t), np.asarray(r) * np.cos(t)


def polar_from_sky_xy(x, y):
    '''
    Radius and position angle (degrees East of North, in [0, 360)) from a sky offset.

    INPUTS:
    - x (float or array): Offset along columns (East is -x)
    - y (float or array): Offset along rows (North is +y)

    OUTPUTS:
    - r (float or array): Radius
    - theta_deg (float or array): Position angle, degrees East of North
    '''
    r = np.hypot(x, y)
    theta = np.degrees(np.arctan2(-np.asarray(x, dtype=float), np.asarray(y, dtype=float))) % 360.
    return r, theta


def derotation_angle(pa, derotate_sign=-1):
    '''
    Angle (deg) passed to ``rotate_with_nans`` to derotate a frame to North up.

    INPUTS:
    - pa (float or array): Parallactic angle (deg)
    - derotate_sign (int): +1 or -1 (ab_aur: -1)

    OUTPUTS:
    - angle (float or array): Rotation angle (deg)
    '''
    return derotate_sign * np.asarray(pa, dtype=float)


def sky_to_detector(x_sky, y_sky, pa, derotate_sign=-1):
    '''
    Detector offset (from the star) of a sky offset in a frame with parallactic angle ``pa``;
    the inverse of derotating that frame by ``derotation_angle(pa, derotate_sign)``.

    INPUTS:
    - x_sky, y_sky (float or array): Sky offset (pix), as in ``sky_xy_from_polar``
    - pa (float or array): Parallactic angle (deg)
    - derotate_sign (int): +1 or -1 (ab_aur: -1)

    OUTPUTS:
    - x_det, y_det (float or array): Detector offset (pix): columns, rows
    '''
    # derotation moves phi_det -> phi_det - angle, so the detector offset is the sky offset
    # rotated counter-clockwise by the derotation angle
    a = np.radians(derotation_angle(pa, derotate_sign))
    c, s = np.cos(a), np.sin(a)
    return c * x_sky - s * y_sky, s * x_sky + c * y_sky


def detector_to_sky(x_det, y_det, pa, derotate_sign=-1):
    '''
    Sky offset of a detector offset (inverse of ``sky_to_detector``).

    INPUTS:
    - x_det, y_det (float or array): Detector offset (pix)
    - pa (float or array): Parallactic angle (deg)
    - derotate_sign (int): +1 or -1 (ab_aur: -1)

    OUTPUTS:
    - x_sky, y_sky (float or array): Sky offset (pix)
    '''
    a = -np.radians(derotation_angle(pa, derotate_sign))
    c, s = np.cos(a), np.sin(a)
    return c * x_det - s * y_det, s * x_det + c * y_det


def lambda_over_d_pix(wavel_um, d_tel_m, plate_scale_asec):
    '''
    lambda/D in pixels.

    INPUTS:
    - wavel_um (float): Wavelength (micron)
    - d_tel_m (float): Aperture diameter (m)
    - plate_scale_asec (float): Plate scale (arcsec/pix)

    OUTPUTS:
    - lod (float): lambda/D (pix)
    '''
    return wavel_um * 1e-6 / d_tel_m * ASEC_PER_RAD / plate_scale_asec


def to_pixels(value, unit, plate_scale_asec=None, lod_pix=None):
    '''
    Convert a length to pixels.

    INPUTS:
    - value (float or array): Length
    - unit (str): ``pix``, ``asec`` or ``lambda_over_D``
    - plate_scale_asec (float): Plate scale (arcsec/pix), for ``asec``
    - lod_pix (float): lambda/D (pix), for ``lambda_over_D``

    OUTPUTS:
    - pix (float or array): Length in pixels
    '''
    unit = unit.strip().lower()
    if unit in ("pix", "pixel", "pixels"):
        return np.asarray(value, dtype=float)
    if unit in ("asec", "arcsec"):
        return np.asarray(value, dtype=float) / plate_scale_asec
    if unit in ("lambda_over_d", "lod"):
        return np.asarray(value, dtype=float) * lod_pix
    raise ValueError(f"Unknown length unit {unit!r}; use pix, asec or lambda_over_D")


def from_pixels(pix, unit, plate_scale_asec=None, lod_pix=None):
    '''
    Convert a length in pixels to another unit (inverse of ``to_pixels``).

    INPUTS:
    - pix (float or array): Length (pix)
    - unit (str): ``pix``, ``asec`` or ``lambda_over_D``
    - plate_scale_asec (float): Plate scale (arcsec/pix), for ``asec``
    - lod_pix (float): lambda/D (pix), for ``lambda_over_D``

    OUTPUTS:
    - value (float or array): Length in ``unit``
    '''
    return np.asarray(pix, dtype=float) / to_pixels(1., unit, plate_scale_asec, lod_pix)


def airy_dark_ring_radii(lod_pix, r_max_pix):
    '''
    Radii of the dark rings of the Airy pattern of one circular aperture (zeros of J1(pi r)
    with r in lambda/D: 1.220, 2.233, 3.238, ... lambda/D), up to ``r_max_pix``.

    INPUTS:
    - lod_pix (float): lambda/D of one aperture (pix)
    - r_max_pix (float): Largest radius (pix)

    OUTPUTS:
    - radii (numpy array): Dark-ring radii (pix)
    '''
    from scipy.special import jn_zeros
    n = int(np.ceil(r_max_pix / lod_pix)) + 1
    radii = jn_zeros(1, max(n, 1)) / np.pi * lod_pix
    return radii[radii <= r_max_pix]


def fizeau_dark_fringe_radii(fringe_period_pix, r_max_pix):
    '''
    Distances from the star of the dark Fizeau fringes, measured along the baseline: the
    two-aperture fringes have period lambda/B, with a bright fringe on the star and dark fringes
    at (k + 1/2) lambda/B, k = 0, 1, ... (At position angle phi from the baseline, a fringe at
    distance d along the baseline is at radius d / |cos phi|; along the baseline is the
    smallest radius.)

    INPUTS:
    - fringe_period_pix (float): lambda/B (pix), with B the center-to-center baseline
    - r_max_pix (float): Largest distance (pix)

    OUTPUTS:
    - radii (numpy array): Dark-fringe distances (pix)
    '''
    radii = (np.arange(int(np.ceil(r_max_pix / fringe_period_pix)) + 1) + 0.5) * fringe_period_pix
    return radii[radii <= r_max_pix]
