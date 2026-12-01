"""
The injection-and-retrieval pipeline: runs the stages of ``modules/pipeline_plan.py``.

Products of each stage (in ``DIR_WRITE/<NN>_<stem>/``):

* host_basis: ``basis.fits`` (mode 0 = median training frame, then the principal components;
  ``FRAMES`` and ``EXPLVAR`` tables)
* host_fit: cubes (one slice per science frame, each with a ``FRAMES`` table: frame number,
  PA, pixel counts): ``recon_cube.fits`` (host reconstruction), ``resid_cube.fits`` (frame -
  reconstruction, NaN where saturated / no data), ``resid_derot_cube.fits`` (residuals
  derotated to North up), ``mask_cube.fits`` (uint8: bit 0 = pixel used in the fit, bit 1 =
  residual valid), ``coeffs.fits``; the host-only ADI image ``adi_host_only.fits`` and
  ``frames.csv``
* amplitude_sweep: ``amplitude_sweep_trials.csv`` (every trial amplitude),
  ``amplitude_sweep_results.csv`` (one row per position), ``pos_<NNN>_adi_ring.fits`` (ADI
  image at the final amplitude, on the ring the S/N uses)
* contrast_curve_1d: ``contrast_curve_1d.csv`` (one row per radius: contrast at S/N =
  SN_TARGET, combined over angle, from the positions where the sweep converged) and
  ``contrast_curve_1d.<fmt>`` (plot)
* contrast_map_2d: STUB, writes nothing yet (planned: 2D color map of the retrievable contrast
  at every position, ``contrast_map_2d.<fmt>``)
* fixed_amplitude_check: ``fixed_amplitude_check.csv`` (S/N per position), ``pos_<NNN>_adi.fits``
  and, if ``WRITE_INJECTED_CUBES``, ``pos_<NNN>_injected_cube.fits``

How the amplitude sweep injects and retrieves without writing cubes: the fit masks are made
once, from the original frames, in ``host_fit``, and reused for the injected frames, so the
host fit is linear in the data. The derotated residual of ``frame + A * planet`` is then
``D_host + A * D_planet``, with ``D_host`` from ``host_fit`` and ``D_planet`` (the planet at
unit amplitude, injected into every science frame, refit and derotated) computed once per
position. Each trial amplitude costs only a NaN-median over the frames (restricted to the ring
of pixels the S/N depends on). ``fixed_amplitude_check`` does the same injection and retrieval
explicitly, frame by frame, as a cross-check.
"""

import logging
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from threadpoolctl import threadpool_limits

from modules.contrast_curve import curve_1d, map_2d
from modules.injection import inject
from modules.pipeline_plan import StagePlan
from modules.psf_pca import masks as masks_mod
from modules.psf_pca.basis import basis_frame_table, build_basis, read_basis, write_basis
from modules.psf_pca.decompose import Decomposer, residual_valid
from modules.retrieval import adi, snr
from modules.shared import dataset, geometry
from modules.shared.frame_io import frames_table, header_float, read_cube, read_frame, write_cube
from modules.shared.nan_utils import nan_combine
from modules.sweep.bisect import log_bisect

logger = logging.getLogger(__name__)

MASK_FIT = 1     # bit 0 of mask_cube: pixel used in the fit
MASK_VALID = 2   # bit 1 of mask_cube: residual valid

# state shared with forked worker processes (set before the pool is made; read-only there)
_SHARED = {}


def _get(sec, key, fallback=None, cast=str):
    '''
    A config value, cast, with blank values treated as missing.

    INPUTS:
    - sec (SectionProxy): Config section
    - key (str): Key
    - fallback: Value if missing or blank
    - cast (callable): Applied to the stripped string

    OUTPUTS:
    - value
    '''
    text = sec.get(key, fallback="")
    text = "" if text is None else text.strip()
    if text == "":
        return fallback
    if cast is bool:
        return text.lower() in ("1", "true", "yes", "on")
    return cast(text)


class Settings:
    '''
    All config values the stages use, parsed and checked once.
    '''

    def __init__(self, config):
        '''
        INPUTS:
        - config (ConfigParser): Merged base + dataset config
        '''
        ds, fr, op = config["dataset"], config["frames"], config["optics"]
        geo, pca, inj = config["geometry"], config["pca"], config["injection_positions"]
        ret, sw = config["retrieval"], config["amplitude_sweep"]
        self.name = _get(ds, "NAME", "dataset")
        self.prefix = _get(ds, "FILE_PREFIX", "")
        self.dir_input = config["data_dirs"]["DIR_INPUT"]

        self.basis_select = dataset.parse_selector(fr["HOST_BASIS_SELECT"])
        self.science_select = dataset.parse_selector(fr["SCIENCE_SELECT"])
        self.basis_subset = dataset.frame_subset(fr.get("HOST_BASIS_SUBSET", "all"))
        self.science_subset = dataset.frame_subset(fr.get("SCIENCE_SUBSET", "all"))
        self.basis_stride = _get(fr, "HOST_BASIS_STRIDE", 1, int)
        self.science_stride = _get(fr, "SCIENCE_STRIDE", 1, int)

        self.plate_scale = _get(op, "PLATE_SCALE_ASEC", cast=float)
        self.lod_pix = geometry.lambda_over_d_pix(_get(op, "WAVEL_UM", cast=float),
                                                  _get(op, "D_TEL_M", cast=float), self.plate_scale)
        self.fwhm = _get(op, "FWHM_PIX", 1.028 * self.lod_pix, float)
        # center-to-center baseline of the two apertures (LBT: 14.4 m); fringe period lambda/B
        self.baseline_m = _get(op, "BASELINE_M", 14.4, float)
        self.fringe_period_pix = geometry.lambda_over_d_pix(_get(op, "WAVEL_UM", cast=float), self.baseline_m,
                                                            self.plate_scale)

        self.pa_key = _get(geo, "PA_KEY", "LBT_PARA")
        self.derotate_sign = _get(geo, "DEROTATE_SIGN", -1, int)
        if self.derotate_sign not in (-1, 1):
            raise ValueError("[geometry] DEROTATE_SIGN must be -1 or 1")

        self.n_pca_basis = _get(pca, "N_PCA_BASIS", 100, int)
        self.n_pca_fit = _get(pca, "N_PCA_FIT", 50, int)
        self.normalize = _get(pca, "NORMALIZE_TRAINING", True, bool)
        self.min_finite_frac = _get(pca, "MIN_FINITE_FRAC", 0.9, float)
        self.sat_threshold = _get(pca, "SAT_THRESHOLD", None, float)
        self.sat_dilate = _get(pca, "SAT_DILATE_PIX", 0., float)
        self.fit_r_min = _get(pca, "FIT_R_MIN", 0., float)
        self.fit_r_max = _get(pca, "FIT_R_MAX", np.inf, float)
        self.static_mask = _get(pca, "STATIC_MASK", None)
        self.region_masks = _get(pca, "REGION_MASKS", None)
        self.min_pix_per_mode = _get(pca, "MIN_PIX_PER_MODE", 5., float)
        self.seed = _get(pca, "SEED", 0, int)

        self.order = _get(geo, "INTERP_ORDER", 3, int)
        self.positions = inject.positions_table(
            _get(inj, "COORDS", "polar"), _get(inj, "UNITS", "pix"),
            positions=inject.parse_pairs(_get(inj, "EXTRA_POSITIONS", "")),
            radii=inject.parse_list(_get(inj, "RADII", "")), angles=inject.parse_list(_get(inj, "ANGLES", "")),
            plate_scale_asec=self.plate_scale, lod_pix=self.lod_pix)

        self.combine = _get(ret, "COMBINE", "median")
        self.min_frames = _get(ret, "MIN_FRAMES_COMBINE", 1, int)
        self.snr_kwargs = dict(fwhm=self.fwhm,
                               smooth_sigma_fwhm=_get(ret, "SMOOTH_SIGMA_FWHM", 0.5, float),
                               signal_radius=_get(ret, "SIGNAL_RADIUS_PIX", 2., float),
                               stat=_get(ret, "SIGNAL_STAT", "max"),
                               exclude_fwhm=_get(ret, "EXCLUDE_FWHM", 1.5, float),
                               mawet=_get(ret, "MAWET_CORRECTION", True, bool),
                               min_beads=_get(ret, "MIN_BEADS", 3, int))

        self.ampl_start = _get(sw, "AMPL_START", 1e-2, float)
        self.sweep_kwargs = dict(target=_get(sw, "SN_TARGET", 5., float), tol=_get(sw, "SN_TOL", 0.1, float),
                                 factor=_get(sw, "AMPL_STEP_FACTOR", 10., float),
                                 max_trials=_get(sw, "MAX_TRIALS", 30, int),
                                 a_min=_get(sw, "AMPL_MIN", 1e-8, float), a_max=_get(sw, "AMPL_MAX", 1., float),
                                 precision_dex=_get(sw, "AMPL_PRECISION_DEX", 1e-3, float))
        self.write_ring_images = _get(sw, "WRITE_ADI_IMAGES", True, bool)

        cc = config["contrast_curve_1d"]
        self.cc_combine = _get(cc, "COMBINE_ANGLES", "median")
        if self.cc_combine not in curve_1d.COMBINERS:
            raise ValueError(f"[contrast_curve_1d] COMBINE_ANGLES must be one of {sorted(curve_1d.COMBINERS)}")
        self.cc_x_unit = _get(cc, "PLOT_X_UNIT", "asec")
        if self.cc_x_unit not in curve_1d.X_UNITS:
            raise ValueError(f"[contrast_curve_1d] PLOT_X_UNIT must be one of {sorted(curve_1d.X_UNITS)}")
        self.cc_formats = [f.strip().lstrip(".") for f in _get(cc, "PLOT_FORMATS", "png").split(",") if f.strip()]
        self.cc_rad_decimals = _get(cc, "RAD_DECIMALS", 3, int)
        self.cc_mark_fringes = _get(cc, "MARK_DARK_FRINGES", True, bool)
        self.cc_mark_rings = _get(cc, "MARK_DARK_AIRY_RINGS", True, bool)

        fc = config["fixed_amplitude_check"]
        self.check_ampl = _get(fc, "AMPL", 1e-2, float)
        self.write_injected_cubes = _get(fc, "WRITE_INJECTED_CUBES", False, bool)
        self.n_proc = max(1, _get(config["run"], "N_PROCESSES", 1, int))

    def ring_half_width(self):
        '''
        Half-width (pix) of the ring of pixels the S/N at a given radius depends on: the
        aperture radius plus 5 smoothing sigmas, plus 2 pix of margin.

        OUTPUTS:
        - half_width (float)
        '''
        k = self.snr_kwargs
        return k["signal_radius"] + 5 * k["smooth_sigma_fwhm"] * k["fwhm"] + 2.


def _read_one(args):
    '''
    Read one frame and its PA (for the thread pool of ``load_frames``).

    INPUTS:
    - args (tuple): (path, pa_key)

    OUTPUTS:
    - result (tuple or None): (data, pa, header), or None if the file is missing
    '''
    path, pa_key = args
    if not os.path.isfile(path):
        return None
    data, header = read_frame(path)
    return data, header_float(header, pa_key), header


def load_frames(directory, prefix, frame_nums, pa_key, n_threads=8):
    '''
    Read frames into a cube (missing files are skipped and logged).

    INPUTS:
    - directory (str): Directory of ``<prefix><NNNNNN>.fits`` files
    - prefix (str): Filename prefix
    - frame_nums (list of int): Frames to read
    - pa_key (str): Header keyword of the parallactic angle
    - n_threads (int): Reader threads

    OUTPUTS:
    - cube (numpy array): float32 (n_found, ny, nx)
    - frames (DataFrame): ``frame_num``, ``pa`` per slice
    - header (Header): Header of the first frame
    '''
    paths = [(dataset.frame_file_name(directory, prefix, n), pa_key) for n in frame_nums]
    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as ex:
        results = list(ex.map(_read_one, paths))
    found = [(n, r) for n, r in zip(frame_nums, results) if r is not None]
    n_missing = len(frame_nums) - len(found)
    if n_missing:
        logger.warning("%d of %d frames not found in %s", n_missing, len(frame_nums), directory)
    if not found:
        raise FileNotFoundError(f"None of the {len(frame_nums)} selected frames are in {directory}")
    shapes = {r[0].shape for _, r in found}
    if len(shapes) != 1:
        raise ValueError(f"Frames in {directory} have different shapes: {sorted(shapes)}")
    cube = np.stack([r[0] for _, r in found]).astype(np.float32)
    frames = frames_table([n for n, _ in found], [r[1] for _, r in found])
    return cube, frames, found[0][1][2]


def check_centered(shape, header=None):
    '''
    Check that frames are odd squares (star at the center pixel, which the rotations assume).

    INPUTS:
    - shape (tuple): (ny, nx)
    - header (Header or None): If it has ``STARX``/``STARY``, they are compared with the center
    '''
    ny, nx = shape
    if ny != nx or ny % 2 != 1:
        raise ValueError(f"Frames must be odd squares with the star at the center; got {shape}")
    c = (ny - 1) / 2.
    if header is not None and "STARX" in header and "STARY" in header:
        sx, sy = float(header["STARX"]), float(header["STARY"])
        if abs(sx - c) > 0.5 or abs(sy - c) > 0.5:
            logger.warning("STARX, STARY = %.2f, %.2f, but the rotations assume the star at %.1f, %.1f",
                           sx, sy, c, c)


# --------------------------------------------------------------------------------------------
# workers (forked; read _SHARED)

def _decompose_chunk(indices):
    '''
    Decompose a chunk of the science cube (worker of ``run_host_fit``).

    INPUTS:
    - indices (array): Slice indices into ``_SHARED['cube']``

    OUTPUTS:
    - result (tuple): (indices, recon, resid, resid_derot, mask_bits, coeffs, n_fit, n_sat)
    '''
    s = _SHARED
    cube, pas, dec, static = s["cube"], s["pas"], s["dec"], s["static"]
    st = s["settings"]
    n = len(indices)
    shape = cube.shape[1:]
    recon = np.empty((n,) + shape, np.float32)
    resid = np.empty((n,) + shape, np.float32)
    derot = np.empty((n,) + shape, np.float32)
    bits = np.zeros((n,) + shape, np.uint8)
    coeffs = np.full((n, len(dec.regions), dec.n_fit + 1), np.nan)
    n_fit = np.zeros(n, np.int64)
    n_sat = np.zeros(n, np.int64)
    for j, i in enumerate(indices):
        frame = cube[i]
        fmask, sat = masks_mod.fit_mask(frame, dec.basis_finite, st.sat_threshold, st.sat_dilate, static)
        valid = residual_valid(frame, sat, dec.basis_finite)
        r, rec, c = dec.residual(frame, fmask, valid)
        recon[j], resid[j], coeffs[j] = rec, r, c
        derot[j] = adi.derotate_frame(r, pas[i], st.derotate_sign, st.order)
        bits[j] = fmask * MASK_FIT + valid * MASK_VALID
        n_fit[j], n_sat[j] = fmask.sum(), sat.sum()
    return indices, recon, resid, derot, bits, coeffs, n_fit, n_sat


def _planet_ring(pos):
    '''
    Derotated residuals of a unit-contrast planet at one position, on the ring of pixels the
    S/N uses (worker of ``run_amplitude_sweep``).

    INPUTS:
    - pos (dict): Row of the positions table

    OUTPUTS:
    - idx (array): Flat pixel indices of the ring
    - planet_ring (numpy array): float32 (n_frames, n_ring)
    '''
    s = _SHARED
    st, dec = s["settings"], s["dec"]
    recon, bits, pas = s["recon"], s["bits"], s["pas"]
    shape = recon.shape[1:]
    idx = np.flatnonzero(snr.ring_mask(shape, pos["rad_pix"], st.ring_half_width()))
    x_det, y_det = geometry.sky_to_detector(pos["x_sky_pix"], pos["y_sky_pix"], pas, st.derotate_sign)
    out = np.empty((recon.shape[0], idx.size), np.float32)
    for i in range(recon.shape[0]):
        planet = inject.planet_frame(recon[i], x_det[i], y_det[i], 1., st.order)
        fmask = (bits[i] & MASK_FIT) > 0
        valid = (bits[i] & MASK_VALID) > 0
        r, _, _ = dec.residual(planet, fmask, valid)
        out[i] = adi.derotate_frame(r, pas[i], st.derotate_sign, st.order).reshape(-1)[idx]
    return idx, out


def _sweep_position(pos):
    '''
    Run the contrast search at one position (worker of ``run_amplitude_sweep``).

    INPUTS:
    - pos (dict): Row of the positions table

    OUTPUTS:
    - history (list of dict), result (dict), ring_image (numpy array): See ``log_bisect``; the
      ADI image at the final contrast on the S/N ring (NaN elsewhere)
    '''
    s = _SHARED
    st = s["settings"]
    t0 = time.time()
    idx, planet_ring = _planet_ring(pos)
    host_ring = s["derot_flat"][:, idx]
    shape = s["recon"].shape[1:]

    def image_at(a):
        vals, _ = nan_combine(host_ring + np.float32(a) * planet_ring, st.combine, st.min_frames)
        img = np.full(shape[0] * shape[1], np.nan, np.float32)
        img[idx] = vals
        return img.reshape(shape)

    def evaluate(a):
        res = snr.necklace_snr(image_at(a), pos["x_sky_pix"], pos["y_sky_pix"], **st.snr_kwargs)
        return {k: res[k] for k in ("signal", "noise", "bead_mean", "n_beads", "s2n")}

    history, result = log_bisect(evaluate, st.ampl_start, **st.sweep_kwargs)
    a_img = result["ampl_final"] if np.isfinite(result["ampl_final"]) else history[-1]["ampl"]
    ring = image_at(a_img) if st.write_ring_images else None
    logger.info("Position %d (r = %.1f pix, theta = %.1f deg): %s, contrast %.3g, S/N %.2f, %d evaluations, %.0f s",
                pos["pos_id"], pos["rad_pix"], pos["angle_deg"], result["status"], result["ampl_final"],
                result["s2n_final"], result["n_eval"], time.time() - t0)
    return history, result, ring


class _pool:
    '''
    A fork-context process pool (workers inherit ``_SHARED`` without copying), used as a
    context manager. BLAS/OpenMP thread pools are limited to one thread while it exists:
    forking a process whose multi-threaded BLAS has been used can deadlock the workers.
    '''

    def __init__(self, n):
        '''
        INPUTS:
        - n (int): Processes
        '''
        self.n = n

    def __enter__(self):
        self._limits = threadpool_limits(limits=1)
        self._limits.__enter__()
        self._pool = mp.get_context("fork").Pool(self.n)
        return self._pool

    def __exit__(self, *exc):
        self._pool.terminate() if exc[0] is not None else self._pool.close()
        self._pool.join()
        self._limits.__exit__(*exc)
        return False


# --------------------------------------------------------------------------------------------

class InjectionRetrievalPipeline:
    '''
    Runs the enabled stages of the injection-and-retrieval pipeline.
    '''

    def __init__(self, config, start_stage=None, science_subset=None, n_proc=None):
        '''
        INPUTS:
        - config (ConfigParser): Merged base + dataset config (``dataset.load_dataset_config``)
        - start_stage (str or None): Overrides ``[pipeline] START_STAGE``
        - science_subset (str or None): Overrides ``[frames] SCIENCE_SUBSET`` (e.g. ``"501-1000"``)
        - n_proc (int or None): Overrides ``[run] N_PROCESSES``
        '''
        self.config = config
        if science_subset is not None:
            config["frames"]["SCIENCE_SUBSET"] = science_subset
        self.settings = Settings(config)
        if n_proc is not None:
            self.settings.n_proc = max(1, int(n_proc))
        self.plan = StagePlan.from_config(config, start_stage=start_stage)
        self.blocks = dataset.load_blocks(dataset.blocks_csv_path(config))

    # ---------------------------------------------------------------- helpers

    def _select(self, which):
        '''
        Frame numbers of the basis or science set.

        INPUTS:
        - which (str): ``basis`` or ``science``

        OUTPUTS:
        - nums (list of int)
        '''
        st = self.settings
        sel, sub, stride = ((st.basis_select, st.basis_subset, st.basis_stride) if which == "basis"
                            else (st.science_select, st.science_subset, st.science_stride))
        nums = dataset.select_frame_numbers(self.blocks, sel, sub)[::max(1, stride)]
        if not nums:
            raise ValueError(f"No {which} frames: check [frames] selectors and subsets against the blocks CSV")
        logger.info("%d %s frames (%d-%d)", len(nums), which, nums[0], nums[-1])
        return nums

    def _static_mask(self, shape):
        '''
        Static fit mask: fit annulus and optional mask file.

        INPUTS:
        - shape (tuple): Frame shape

        OUTPUTS:
        - static (numpy array): bool
        '''
        st = self.settings
        static = masks_mod.annulus_mask(shape, st.fit_r_min, st.fit_r_max)
        if st.static_mask:
            static &= masks_mod.read_static_mask(st.static_mask, shape)
        return static

    def _decomposer(self):
        '''
        The ``Decomposer`` for the basis of this run.

        OUTPUTS:
        - dec (Decomposer)
        '''
        st = self.settings
        modes, _, _ = read_basis(os.path.join(self.plan.product_dir("host_basis"), "basis.fits"))
        regions = masks_mod.read_region_masks(st.region_masks, modes.shape[1:]) if st.region_masks else None
        return Decomposer(modes, st.n_pca_fit, regions, st.min_pix_per_mode)

    def _snr(self, image, pos):
        '''
        S/N of a position in an image (``snr.necklace_snr`` with the configured settings).

        INPUTS:
        - image (numpy array): ADI image
        - pos (dict or Series): Position (``x_sky_pix``, ``y_sky_pix``)

        OUTPUTS:
        - result (dict)
        '''
        return snr.necklace_snr(image, pos["x_sky_pix"], pos["y_sky_pix"], **self.settings.snr_kwargs)

    def _dir(self, stage):
        '''
        Product directory of a stage, made if missing.

        INPUTS:
        - stage (str)

        OUTPUTS:
        - path (str)
        '''
        d = self.plan.product_dir(stage)
        os.makedirs(d, exist_ok=True)
        return d

    # ---------------------------------------------------------------- stages

    def run(self):
        '''
        Run the stages in ``plan.to_run``.
        '''
        logger.info("Dataset %s; stages:\n%s", self.settings.name, self.plan.describe())
        if self.plan.clobber:
            for d in self.plan.clobber_dirs():
                if os.path.isdir(d):
                    logger.info("CLOBBER: deleting %s", d)
                    shutil.rmtree(d)
        for stage in self.plan.to_run:
            t0 = time.time()
            logger.info("=== stage %s", stage)
            getattr(self, f"run_{stage}")()
            logger.info("=== stage %s done in %.0f s", stage, time.time() - t0)

    def run_host_basis(self):
        '''
        Build and write the host-star PCA basis.
        '''
        st = self.settings
        nums = self._select("basis")
        cube, frames, header = load_frames(st.dir_input, st.prefix, nums, st.pa_key, st.n_proc)
        check_centered(cube.shape[1:], header)
        modes, info = build_basis(cube, st.n_pca_basis, st.min_finite_frac, st.normalize, st.seed)
        kept = frames[info["kept"]]
        path = os.path.join(self._dir("host_basis"), "basis.fits")
        write_basis(path, modes, basis_frame_table(kept["frame_num"], kept["pa"], info["norms"]),
                    info["explained_variance_ratio"],
                    extra={"DATASET": st.name, "NORMTRN": (st.normalize, "training frames normalized"),
                           "MINFIN": (st.min_finite_frac, "min finite fraction of basis pixels")})
        evr = info["explained_variance_ratio"]
        logger.info("Wrote %s: %d components from %d frames; first 5 explain %.1f%% of the variance",
                    path, modes.shape[0] - 1, len(kept), 100 * evr[:5].sum())

    def run_host_fit(self):
        '''
        Fit the basis to every science frame; write reconstructions, residuals, masks, the
        derotated residuals and the host-only ADI image.
        '''
        st = self.settings
        dec = self._decomposer()
        nums = self._select("science")
        cube, frames, header = load_frames(st.dir_input, st.prefix, nums, st.pa_key, st.n_proc)
        check_centered(cube.shape[1:], header)
        if cube.shape[1:] != dec.shape:
            raise ValueError(f"Science frames {cube.shape[1:]} and basis {dec.shape} differ in shape")
        pas = frames["pa"].values

        _SHARED.update(cube=cube, pas=pas, dec=dec, static=self._static_mask(dec.shape), settings=st)
        chunks = np.array_split(np.arange(cube.shape[0]), max(1, min(cube.shape[0], 4 * st.n_proc)))
        n, shape = cube.shape[0], cube.shape[1:]
        recon = np.empty_like(cube)
        resid = np.empty_like(cube)
        derot = np.empty_like(cube)
        bits = np.empty(cube.shape, np.uint8)
        coeffs = np.empty((n, len(dec.regions), dec.n_fit + 1))
        n_fit = np.empty(n, np.int64)
        n_sat = np.empty(n, np.int64)
        try:
            if st.n_proc > 1:
                with _pool(st.n_proc) as pool:
                    results = pool.imap_unordered(_decompose_chunk, chunks)
                    for k, res in enumerate(results):
                        idx = res[0]
                        recon[idx], resid[idx], derot[idx], bits[idx], coeffs[idx], n_fit[idx], n_sat[idx] = res[1:]
                        logger.info("Decomposed chunk %d/%d", k + 1, len(chunks))
            else:
                for idx in chunks:
                    res = _decompose_chunk(idx)
                    recon[idx], resid[idx], derot[idx], bits[idx], coeffs[idx], n_fit[idx], n_sat[idx] = res[1:]
        finally:
            _SHARED.clear()

        fit_ok = np.isfinite(coeffs).all(axis=2).any(axis=1)
        if (~fit_ok).any():
            logger.warning("%d of %d frames could not be fit (too few usable pixels); their residuals are NaN",
                           (~fit_ok).sum(), n)
        frames["n_fit_pix"] = n_fit
        frames["n_saturated_pix"] = n_sat
        frames["fit_ok"] = fit_ok
        logger.info("Saturated pixels per frame: median %d, max %d", np.median(n_sat), n_sat.max())

        out = self._dir("host_fit")
        extra = {"DATASET": st.name, "NPCAFIT": dec.n_fit, "SATTHR": str(st.sat_threshold),
                 "DEROTSGN": st.derotate_sign}
        write_cube(os.path.join(out, "recon_cube.fits"), recon, frames, extra=extra)
        write_cube(os.path.join(out, "resid_cube.fits"), resid, frames, extra=extra)
        write_cube(os.path.join(out, "resid_derot_cube.fits"), derot, frames, extra=extra)
        write_cube(os.path.join(out, "mask_cube.fits"), bits, frames,
                   extra={**extra, "BIT0": "used in fit", "BIT1": "residual valid"}, dtype=np.uint8)
        write_cube(os.path.join(out, "coeffs.fits"), coeffs, frames, extra=extra, dtype=np.float64)
        frames.to_csv(os.path.join(out, "frames.csv"), index=False)

        image, n_finite = nan_combine(derot, st.combine, st.min_frames)
        hdr = fits.Header()
        hdr["COMBINE"] = st.combine
        fits.HDUList([fits.PrimaryHDU(image, header=hdr),
                      fits.ImageHDU(n_finite, name="NFINITE")]).writeto(os.path.join(out, "adi_host_only.fits"),
                                                                        overwrite=True)
        logger.info("Wrote decomposition products of %d frames to %s", n, out)

    def _host_fit_products(self, memmap=False):
        '''
        Read the products of ``host_fit`` needed by later stages.

        INPUTS:
        - memmap (bool): Memory-map the cubes

        OUTPUTS:
        - recon (numpy array), bits (numpy array), frames (DataFrame)
        '''
        d = self.plan.product_dir("host_fit")
        recon, frames, _ = read_cube(os.path.join(d, "recon_cube.fits"), memmap=memmap)
        bits, _, _ = read_cube(os.path.join(d, "mask_cube.fits"), memmap=memmap)
        return recon, bits, frames

    def run_fixed_amplitude_check(self):
        '''
        Cross-check of the amplitude sweep: at every position, inject a planet at amplitude
        ``AMPL`` into all science frames, refit the host (with the fit masks of the original
        frames), derotate, combine, and measure the S/N. Writes the ADI image per position and,
        if ``WRITE_INJECTED_CUBES``, the injected cube (one science cube per position: large).
        '''
        st = self.settings
        dec = self._decomposer()
        recon, bits, frames = self._host_fit_products()
        cube, frames_in, _ = load_frames(st.dir_input, st.prefix, list(frames["frame_num"]), st.pa_key, st.n_proc)
        if len(frames_in) != len(frames) or (frames_in["frame_num"].values != frames["frame_num"].values).any():
            raise ValueError("The input frames no longer match the host_fit products; rerun host_fit")
        pas = frames["pa"].values
        fit_masks = (bits & MASK_FIT) > 0
        valid_masks = (bits & MASK_VALID) > 0
        out = self._dir("fixed_amplitude_check")
        rows = []
        for pos in st.positions.to_dict("records"):
            injected = inject.inject_cube(cube, recon, pas, pos["x_sky_pix"], pos["y_sky_pix"], st.check_ampl,
                                          st.derotate_sign, st.order)
            meta = {"POSID": pos["pos_id"], "XSKY": pos["x_sky_pix"], "YSKY": pos["y_sky_pix"],
                    "RADPIX": pos["rad_pix"], "ANGEOFN": pos["angle_deg"], "AMPL": st.check_ampl,
                    "DEROTSGN": st.derotate_sign}
            if st.write_injected_cubes:
                path = os.path.join(out, f"pos_{pos['pos_id']:03d}_injected_cube.fits")
                write_cube(path, injected, frames[["frame_num", "pa"]], extra=meta)
                logger.info("Wrote %s", path)
            resid = np.empty_like(injected)
            for i in range(injected.shape[0]):
                resid[i] = dec.residual(injected[i], fit_masks[i], valid_masks[i])[0]
            del injected
            image, n_finite = adi.adi_image(resid, pas, st.combine, st.min_frames, st.derotate_sign, st.order)
            res = self._snr(image, pos)
            rows.append({**pos, "ampl": st.check_ampl,
                         **{k: res[k] for k in ("signal", "noise", "bead_mean", "n_beads", "s2n")}})
            h = fits.Header()
            for key, val in meta.items():
                h[key] = val
            h["S2N"] = (float(res["s2n"]) if np.isfinite(res["s2n"]) else "nan", "retrieved S/N")
            fits.HDUList([fits.PrimaryHDU(image, header=h), fits.ImageHDU(n_finite, name="NFINITE")]).writeto(
                os.path.join(out, f"pos_{pos['pos_id']:03d}_adi.fits"), overwrite=True)
            logger.info("Position %d (r = %.1f pix, theta = %.1f deg), amplitude %.3g: S/N = %.2f",
                        pos["pos_id"], pos["rad_pix"], pos["angle_deg"], st.check_ampl, res["s2n"])
        pd.DataFrame(rows).to_csv(os.path.join(out, "fixed_amplitude_check.csv"), index=False)

    def run_amplitude_sweep(self):
        '''
        At every position, inject a planet into all science frames and retrieve it, searching
        the amplitude at which the retrieved S/N reaches ``SN_TARGET`` (in memory; see the module
        docstring).
        '''
        st = self.settings
        dec = self._decomposer()
        recon, bits, frames = self._host_fit_products()
        derot, _, _ = read_cube(os.path.join(self.plan.product_dir("host_fit"), "resid_derot_cube.fits"))
        _SHARED.update(settings=st, dec=dec, recon=recon, bits=bits, pas=frames["pa"].values,
                       derot_flat=derot.reshape(derot.shape[0], -1))
        positions = st.positions.to_dict("records")
        try:
            if st.n_proc > 1 and len(positions) > 1:
                with _pool(min(st.n_proc, len(positions))) as pool:
                    results = pool.map(_sweep_position, positions)
            else:
                results = [_sweep_position(p) for p in positions]
        finally:
            _SHARED.clear()

        out = self._dir("amplitude_sweep")
        iters, finals = [], []
        for pos, (history, result, ring) in zip(positions, results):
            for h in history:
                iters.append({**pos, **h})
            finals.append({**pos, **result, "sn_target": st.sweep_kwargs["target"]})
            if ring is not None:
                h = fits.Header()
                h["POSID"] = pos["pos_id"]
                h["AMPL"] = (float(result["ampl_final"]) if np.isfinite(result["ampl_final"]) else "nan")
                h["STATUS"] = result["status"]
                fits.writeto(os.path.join(out, f"pos_{pos['pos_id']:03d}_adi_ring.fits"), ring, h, overwrite=True)
        pd.DataFrame(iters).to_csv(os.path.join(out, "amplitude_sweep_trials.csv"), index=False)
        pd.DataFrame(finals).to_csv(os.path.join(out, "amplitude_sweep_results.csv"), index=False)
        logger.info("Wrote sweep results for %d positions to %s", len(finals), out)

    def run_contrast_curve_1d(self):
        '''
        Contrast at S/N = ``SN_TARGET`` vs. radius, combined over angle from the positions where
        the sweep converged; write the table and the plot.
        '''
        st = self.settings
        results = pd.read_csv(os.path.join(self.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
        sn_target = (float(results["sn_target"].iat[0]) if "sn_target" in results and len(results)
                     else st.sweep_kwargs["target"])
        reached = curve_1d.reached_target(results)
        if (~reached).any():
            counts = results.loc[~reached, "status"].value_counts().to_dict()
            logger.warning("%d of %d positions did not reach S/N = %g and are left out of the curve: %s",
                           (~reached).sum(), len(results), sn_target, counts)
        curve = curve_1d.contrast_curve_1d(results, st.cc_combine, st.cc_rad_decimals)
        out = self._dir("contrast_curve_1d")
        curve.to_csv(os.path.join(out, "contrast_curve_1d.csv"), index=False)
        title = f"{st.name}: 1D contrast curve (S/N = {sn_target:g})"
        r_max = 1.1 * float(np.nanmax(results["rad_pix"])) if len(results) else 0.

        def in_plot_unit(r_pix):
            return geometry.from_pixels(r_pix, st.cc_x_unit, st.plate_scale, st.lod_pix)

        fringes = (in_plot_unit(geometry.fizeau_dark_fringe_radii(st.fringe_period_pix, r_max))
                   if st.cc_mark_fringes else None)
        rings = in_plot_unit(geometry.airy_dark_ring_radii(st.lod_pix, r_max)) if st.cc_mark_rings else None
        for fmt in st.cc_formats:
            path = os.path.join(out, f"contrast_curve_1d.{fmt}")
            curve_1d.plot_contrast_curve_1d(curve, results, path, st.cc_x_unit, sn_target, st.cc_combine, title,
                                            dark_fringes=fringes, dark_rings=rings)
            logger.info("Wrote %s", path)
        for _, r in curve.iterrows():
            logger.info("r = %.3f asec (%.1f pix): contrast %.3g (%.2f mag), %d/%d positions",
                        r["rad_asec"], r["rad_pix"], r["contrast"], r["delta_mag"], r["n_reached"], r["n_positions"])

    def run_contrast_map_2d(self):
        '''
        STUB. Planned: a 2D color map of the retrievable contrast (contrast at S/N =
        ``SN_TARGET``) at every injection position, from the amplitude sweep
        (``map_2d.plot_contrast_map_2d``). For now this checks that the sweep results are
        there, makes the stage directory, and logs that no map is made.
        '''
        results = pd.read_csv(os.path.join(self.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
        self._dir("contrast_map_2d")
        logger.warning("contrast_map_2d is a stub: read %d sweep positions, but no 2D map is made yet",
                       len(results))
