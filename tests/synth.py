"""Synthetic data for the tests: star PSFs that vary from frame to frame, and a small fake
dataset on disk (frames, blocks CSV, dataset .ini)."""

import os
import textwrap

import numpy as np
from astropy.io import fits

PREFIX = "lm_000000_"


def psf(shape, amp=1000., sigma=2.5, ell=0.0, fringe=0.3, center=None, dx=0., dy=0.):
    '''
    A Fizeau-like PSF: elliptical Gaussian times a fringe pattern along x, plus faint wings.

    INPUTS:
    - shape (tuple): (ny, nx)
    - amp (float): Peak
    - sigma (float): Gaussian sigma (pix)
    - ell (float): Fractional difference of the x and y sigmas
    - fringe (float): Fringe contrast (0..1)
    - center (tuple or None): (y, x); None = array center
    - dx, dy (float): Offset of the PSF from ``center``

    OUTPUTS:
    - image (numpy array): float32
    '''
    ny, nx = shape
    cy, cx = ((ny - 1) / 2., (nx - 1) / 2.) if center is None else center
    yy, xx = np.mgrid[:ny, :nx].astype(float)
    x, y = xx - cx - dx, yy - cy - dy
    sx, sy = sigma * (1 + ell), sigma * (1 - ell)
    core = np.exp(-0.5 * ((x / sx) ** 2 + (y / sy) ** 2))
    fr = 1 - fringe + fringe * np.cos(np.pi * x / (1.2 * sigma)) ** 2
    wings = 0.01 * np.exp(-np.hypot(x, y) / (4 * sigma))
    return (amp * (core * fr + wings)).astype(np.float32)


def random_psf(rng, shape, amp=1000.):
    '''
    A PSF with random shape parameters (the frame-to-frame variation the PCA learns).

    INPUTS:
    - rng (Generator): Random generator
    - shape (tuple): (ny, nx)
    - amp (float): Peak

    OUTPUTS:
    - image (numpy array): float32
    '''
    return psf(shape, amp=amp * rng.uniform(0.9, 1.1), sigma=rng.uniform(2.3, 2.7), ell=rng.uniform(-0.08, 0.08),
               fringe=rng.uniform(0.2, 0.4))


def make_dataset(root, n_basis=40, n_sci=60, size=61, nd_factor=10., sat_level=None, noise=1.0,
                 pa_range=(-40., 40.), seed=0, positions="15, 30; 22, 200", extra_ini=""):
    '''
    Write a small dataset: unsaturated "ND" frames 1..n_basis (filter F+ND), science frames
    n_basis+1.. (filter F, ``nd_factor`` brighter, clipped at ``sat_level``), PAs spanning
    ``pa_range`` over the science frames, a blocks CSV and a dataset .ini.

    INPUTS:
    - root (Path): Directory for everything
    - n_basis, n_sci (int): Number of frames
    - size (int): Frame side (odd)
    - nd_factor (float): Science / basis brightness ratio
    - sat_level (float or None): Clip the science frames at this level
    - noise (float): Gaussian noise sigma
    - pa_range (tuple): PA (deg) of the first and last science frame
    - seed (int): Random seed
    - positions (str): ``[injection_positions] EXTRA_POSITIONS`` (radius in lambda/D, angle)
    - extra_ini (str): Appended to the .ini

    OUTPUTS:
    - ini (Path): The dataset .ini
    '''
    rng = np.random.default_rng(seed)
    data = root / "input"
    os.makedirs(data, exist_ok=True)
    shape = (size, size)
    pas = np.concatenate([np.full(n_basis, pa_range[0]), np.linspace(pa_range[0], pa_range[1], n_sci)])
    for k in range(n_basis + n_sci):
        n = k + 1
        is_sci = k >= n_basis
        img = random_psf(rng, shape, amp=1000. * (nd_factor if is_sci else 1.))
        if is_sci and sat_level is not None:
            img = np.minimum(img, sat_level)
        img = img + rng.normal(0, noise, shape).astype(np.float32)
        h = fits.Header()
        h["LBT_PARA"] = f"{pas[k]:18.4f}"  # padded string, as in the LMIRcam headers
        h["STARX"] = (size - 1) / 2.
        h["STARY"] = (size - 1) / 2.
        fits.writeto(data / f"{PREFIX}{n:06d}.fits", img.astype(np.float32), h, overwrite=True)

    (root / "blocks.csv").write_text(
        "frame_start,frame_stop,target,filter,quadrant,star_y,star_x,type\n"
        f"1,{n_basis},Star,F+ND,A,,,sci\n"
        f"{n_basis + 1},{n_basis + n_sci},Star,F,A,,,sci\n")
    ini = root / "synth.ini"
    ini.write_text(textwrap.dedent(f"""\
        [dataset]
        NAME: synth
        FILE_PREFIX: {PREFIX}
        BLOCKS_CSV: blocks.csv

        [data_dirs]
        DIR_HOME: {root}
        DIR_INPUT: %(DIR_HOME)s/input/
        DIR_WRITE: %(DIR_HOME)s/out/

        [pipeline]
        host_basis: True
        host_fit: True
        amplitude_sweep: True
        contrast_curve_1d: True
        contrast_map_2d: True
        fixed_amplitude_check: True
        START_STAGE: host_basis

        [frames]
        HOST_BASIS_SELECT: filter=F+ND
        SCIENCE_SELECT: filter=F, type=sci

        [optics]
        # lambda/D = 1 pix x (plate scale 1 asec): radii in lambda/D are pixels
        PLATE_SCALE_ASEC: 1
        WAVEL_UM: 1
        D_TEL_M: 0.206264806
        FWHM_PIX: 6

        [pca]
        N_PCA_BASIS: 15
        N_PCA_FIT: 10
        # below the clip level, so that clipped pixels pushed down by the noise are masked too
        SAT_THRESHOLD: {0.9 * sat_level if sat_level is not None else ''}
        SAT_DILATE_PIX: 1

        [injection_positions]
        COORDS: polar
        UNITS: lambda_over_D
        EXTRA_POSITIONS: {positions}

        [amplitude_sweep]
        AMPL_START: 1e-2
        SN_TARGET: 5
        SN_TOL: 0.2
        AMPL_MIN: 1e-7

        [run]
        N_PROCESSES: 1
        """) + extra_ini)
    return ini
