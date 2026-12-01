"""
Angular differential imaging: derotate residual frames to North up and combine them.

Ported from ``MedianCube`` in ``lbti_altair_fizeau/modules/detection.py`` (branch
``convert_contrast_to_masses_dev``), with the derotation of the ``ab_aur`` pipeline
(``rotate_with_nans(frame, -LBT_PARA)``; see ``shared.geometry``).
"""

import numpy as np

from modules.shared import geometry
from modules.shared.nan_utils import nan_combine, rotate_with_nans


def derotate_frame(frame, pa, derotate_sign=-1, order=3):
    '''
    Derotate one frame to North up, East left (star at the array center).

    INPUTS:
    - frame (numpy array): 2D frame
    - pa (float): Parallactic angle (deg)
    - derotate_sign (int): See ``geometry.derotation_angle``
    - order (int): Spline order

    OUTPUTS:
    - derotated (numpy array): float32 frame
    '''
    return rotate_with_nans(frame, float(geometry.derotation_angle(pa, derotate_sign)), order=order).astype(np.float32)


def derotate_cube(cube, pas, derotate_sign=-1, order=3):
    '''
    Derotate every frame of a cube.

    INPUTS:
    - cube (numpy array): (n, ny, nx)
    - pas (array): Parallactic angles (deg)
    - derotate_sign (int), order (int): As in ``derotate_frame``

    OUTPUTS:
    - derotated (numpy array): float32 (n, ny, nx)
    '''
    out = np.empty(cube.shape, dtype=np.float32)
    for i in range(cube.shape[0]):
        out[i] = derotate_frame(cube[i], pas[i], derotate_sign, order)
    return out


def adi_image(resid_cube, pas, method="median", min_frames=1, derotate_sign=-1, order=3):
    '''
    Derotate residual frames and combine them (NaN-aware).

    INPUTS:
    - resid_cube (numpy array): (n, ny, nx) host-subtracted frames
    - pas (array): Parallactic angles (deg)
    - method (str): ``median`` or ``mean``
    - min_frames (int): Minimum number of finite frames per output pixel
    - derotate_sign (int), order (int): As in ``derotate_frame``

    OUTPUTS:
    - image (numpy array): Combined image
    - n_finite (numpy array): Frames contributing to each pixel
    '''
    return nan_combine(derotate_cube(resid_cube, pas, derotate_sign, order), method, min_frames)
