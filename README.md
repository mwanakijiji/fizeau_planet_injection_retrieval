# fizeau_planet_injection_retrieval

Fake-planet injection and retrieval for LBT/LMIRcam Fizeau data, with a sweep that finds the
contrast at which an injected planet reaches a target S/N.

The methods come from the `lbti_altair_fizeau` pipeline (branch `convert_contrast_to_masses_dev`).
The dataset and config conventions come from `procyon_fizeau`, and the derotation convention
from `ab_aur`.

## What it does

The pipeline fits a PCA model of the host star to every science frame. It then injects a planet
at every position of a radius × angle grid into all science frames, retrieves it, and searches
the amplitude at which the planet's S/N reaches a target. The result is a contrast at
S/N = `SN_TARGET` for each position, and a 1D contrast curve.

You switch the stages on and off in the `[pipeline]` section of the config:

| stage | what it does | products (`DIR_WRITE/<NN>_<stem>/`) |
|---|---|---|
| `host_basis` | Builds a PCA basis of the host star from the `HOST_BASIS_SELECT` frames. Mode 0 is the median frame, followed by the principal components. | `00_host_basis/basis.fits` |
| `host_fit` | Fits the basis to every `SCIENCE_SELECT` frame. Saturated pixels are left out of the fit and filled in by the reconstruction. | `01_host_fit/`: reconstructions, residuals, derotated residuals, fit masks, coefficients, host-only ADI image |
| `amplitude_sweep` | At every position, injects a planet into all science frames and retrieves it. The amplitude is stepped from `AMPL_START`, then bisected in log space until S/N = `SN_TARGET` ± `SN_TOL`. Runs in memory and writes no injected cubes. | `02_amplitude_sweep/amplitude_sweep_results.csv`, `amplitude_sweep_trials.csv`, `pos_NNN_adi_ring.fits` |
| `contrast_curve_1d` | Builds contrast vs. radius at S/N = `SN_TARGET`. It uses only the positions where the sweep converged and combines the angles at each radius (`COMBINE_ANGLES`: median, mean or worst). | `03_contrast_curve_1d/contrast_curve_1d.csv`, `contrast_curve_1d.png` |
| `contrast_map_2d` | **Stub**, off by default. Planned: a 2D color map of the retrievable contrast at every position. For now it reads the sweep results and logs that no map is made. | `04_contrast_map_2d/` (empty) |
| `fixed_amplitude_check` | Optional cross-check, off by default. Injects at one amplitude (`AMPL`), retrieves frame by frame, and measures the S/N. Set `WRITE_INJECTED_CUBES` to also write the injected cubes, which take one science cube of disk space per position. | `05_fixed_amplitude_check/fixed_amplitude_check.csv`, `pos_NNN_adi.fits` |

**How the injection works.** The planet in each frame is that frame's own host
reconstruction, shifted to the planet position and scaled by the amplitude. Retrieval refits
the host with the planet present, using the fit masks of the original frames. It then
derotates, takes the median over frames, and measures the S/N with the necklace method.

**Why the sweep needs no injected cubes.** With the masks fixed, the host fit is linear. The
derotated residual of `frame + A·planet` is `D_host + A·D_planet`:
- `D_host` comes from `host_fit`.
- `D_planet` (the planet at unit amplitude, injected into every frame, refit and derotated) is
  computed once per position.

Each trial amplitude therefore costs only a NaN-median over the frames, on the ring of pixels
the S/N uses. A test checks the sweep against `fixed_amplitude_check` at the same amplitude.

## Configuration

A dataset is described by two files:
- `scripts/config_files/datasets/<name>.ini`. This is the complete config of a run; there is
  no base config. `procyon_240131.ini` documents every option. Options left out take the
  defaults in `modules/pipeline.py`. Old option names are rejected with an error that names the
  new one.
- A blocks CSV, in the same format as `procyon_fizeau`.

The main options:

- **Dataset:** `--dataset <name>`.
- **Frame groups:** `[frames] HOST_BASIS_SELECT` and `SCIENCE_SELECT`. These match block
  columns, e.g. `target=Procyon, filter=Br-Alpha-On, type=sci`. You can narrow them further
  with `*_SUBSET` frame ranges and `*_STRIDE`.
- **Input frames:** `[data_dirs] DIR_INPUT`. The frames must be registered, odd-sized cutouts
  with the star at the center pixel.
- **Injection positions:** `[injection_positions] RADII` × `ANGLES` (a planet at every angle at
  every radius), plus optional `EXTRA_POSITIONS` (e.g. `0.4, 0; 0.4, 90`). Also
  `COORDS = polar | xy` and `UNITS = pix | asec | lambda_over_D`.
- **Stages to run:** `[pipeline]` has one flag per stage, plus `START_STAGE`, `START_DIR` and
  `CLOBBER`.
- **Amplitude sweep:** `[amplitude_sweep] SN_TARGET`, `SN_TOL`, `AMPL_START`,
  `AMPL_STEP_FACTOR`, `AMPL_MIN`, `AMPL_MAX`, `MAX_TRIALS` and `AMPL_PRECISION_DEX`.
- **Contrast curve:** `[contrast_curve_1d] COMBINE_ANGLES`, `PLOT_X_UNIT` (asec, lambda_over_D
  or pix) and `PLOT_FORMATS`. `MARK_DARK_FRINGES` and `MARK_DARK_AIRY_RINGS` draw dashed lines
  at the dark Fizeau fringes ((k + ½) λ/B along the baseline, with B = `[optics] BASELINE_M`)
  and at the dark Airy rings of one aperture (1.22, 2.23, 3.24, … λ/D).
- **Cross-check:** `[fixed_amplitude_check] AMPL` and `WRITE_INJECTED_CUBES`.

**Geometry.** Frames are derotated with `rotate_with_nans(frame, DEROTATE_SIGN * LBT_PARA)`.
`DEROTATE_SIGN = -1` is ab_aur's convention, and the result is North up, East left. Injection
uses the exact inverse of that rotation, so a planet requested at (r, θ E of N) shows up there
in the derotated image.

## Running

```
conda activate procyon        # Python 3.14, numpy, scipy, astropy, scikit-learn, pandas, matplotlib
python scripts/run_injection_retrieval.py --dataset procyon_240131 --dry-run
python scripts/run_injection_retrieval.py --dataset procyon_240131 --frames 2001-3000 --ncpu 8
python scripts/run_injection_retrieval.py --dataset procyon_240131 --start-stage amplitude_sweep
python -m pytest tests/
```
