"""End to end on a small synthetic dataset: the host basis is trained on unsaturated "ND"
frames, the science frames are 10x brighter and saturated, planets are injected and retrieved,
the amplitude sweep finds the contrast for S/N = 5, and the fixed-amplitude check cross-checks
the sweep's in-memory injection against explicit injection frame by frame."""
import os

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from modules.pipeline import InjectionRetrievalPipeline
from modules.shared.dataset import load_dataset_config
from modules.shared.frame_io import read_cube
from tests.synth import make_dataset


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    ini = make_dataset(root, sat_level=3000.)
    pipe = InjectionRetrievalPipeline(load_dataset_config(str(ini)))
    pipe.run()
    return root, ini, pipe


def test_products_exist(run):
    root, _, pipe = run
    for stage, names in {"host_basis": ["basis.fits"],
                         "host_fit": ["recon_cube.fits", "resid_cube.fits", "resid_derot_cube.fits",
                                      "mask_cube.fits", "coeffs.fits", "adi_host_only.fits", "frames.csv"],
                         "amplitude_sweep": ["amplitude_sweep_trials.csv", "amplitude_sweep_results.csv",
                                             "pos_000_adi_ring.fits"],
                         "contrast_curve_1d": ["contrast_curve_1d.csv", "contrast_curve_1d.png"],
                         "fixed_amplitude_check": ["fixed_amplitude_check.csv", "pos_001_adi.fits"]}.items():
        for name in names:
            assert os.path.isfile(os.path.join(pipe.plan.product_dir(stage), name)), (stage, name)
    # WRITE_INJECTED_CUBES is off by default
    assert not any(f.endswith("_injected_cube.fits")
                   for f in os.listdir(pipe.plan.product_dir("fixed_amplitude_check")))


def test_host_fit_fills_saturated_cores(run):
    _, _, pipe = run
    d = pipe.plan.product_dir("host_fit")
    frames = pd.read_csv(os.path.join(d, "frames.csv"))
    assert frames["fit_ok"].all() and (frames["n_saturated_pix"] > 0).all()
    recon, _, _ = read_cube(os.path.join(d, "recon_cube.fits"))
    # the true (unclipped) peaks are ~10000 x 0.9..1.1; the data are clipped at 3000
    peaks = np.nanmax(recon, axis=(1, 2))
    assert np.median(peaks) > 8000


def test_fixed_amplitude_planets_are_bright(run):
    _, _, pipe = run
    ret = pd.read_csv(os.path.join(pipe.plan.product_dir("fixed_amplitude_check"), "fixed_amplitude_check.csv"))
    assert (ret["ampl"] == 1e-2).all() and (ret["s2n"] > 20).all()


def test_sweep_converges(run):
    _, _, pipe = run
    res = pd.read_csv(os.path.join(pipe.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
    assert (res["status"] == "converged").all()
    assert ((res["s2n_final"] - 5).abs() <= 0.2).all()
    assert (res["ampl_final"] > 0).all() and (res["ampl_final"] < 1e-2).all()
    trials = pd.read_csv(os.path.join(pipe.plan.product_dir("amplitude_sweep"), "amplitude_sweep_trials.csv"))
    assert "trial" in trials and len(trials) == res["n_eval"].sum()


def test_contrast_curve_matches_sweep(run):
    _, _, pipe = run
    res = pd.read_csv(os.path.join(pipe.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
    curve = pd.read_csv(os.path.join(pipe.plan.product_dir("contrast_curve_1d"), "contrast_curve_1d.csv"))
    assert curve["n_positions"].sum() == len(res)
    assert curve["rad_pix"].is_monotonic_increasing
    for _, r in curve.iterrows():
        at_r = res[np.isclose(res["rad_pix"], r["rad_pix"])]
        assert np.isclose(r["contrast"], at_r["ampl_final"].median())


def test_contrast_map_2d_stub(run, caplog):
    """The stub stage runs on the sweep results, warns, and makes its directory."""
    _, _, pipe = run
    assert os.path.isdir(pipe.plan.product_dir("contrast_map_2d"))
    with caplog.at_level("WARNING"):
        pipe.run_contrast_map_2d()
    assert "stub" in caplog.text


def test_sweep_matches_fixed_amplitude_check(run, tmp_path):
    """Explicit injection + retrieval at the sweep's final amplitude reproduces the sweep's S/N."""
    root, ini, pipe = run
    res = pd.read_csv(os.path.join(pipe.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
    config = load_dataset_config(str(ini))
    config["data_dirs"]["DIR_WRITE"] = str(tmp_path) + "/"
    config["pipeline"]["START_STAGE"] = "fixed_amplitude_check"
    config["pipeline"]["amplitude_sweep"] = "False"
    config["pipeline"]["contrast_curve_1d"] = "False"
    config["pipeline"]["contrast_map_2d"] = "False"
    # START_DIR replaces host_fit; the basis is read from its own directory of the first run
    config["pipeline"]["START_DIR"] = pipe.plan.product_dir("host_fit")
    pos = res.iloc[0]
    config["injection_positions"]["EXTRA_POSITIONS"] = f"{pos['rad_pix']}, {pos['angle_deg']}"
    config["injection_positions"]["UNITS"] = "pix"
    config["fixed_amplitude_check"]["AMPL"] = repr(float(pos["ampl_final"]))
    config["fixed_amplitude_check"]["WRITE_INJECTED_CUBES"] = "True"
    os.makedirs(tmp_path / "00_host_basis", exist_ok=True)
    os.symlink(os.path.join(pipe.plan.product_dir("host_basis"), "basis.fits"), tmp_path / "00_host_basis" / "basis.fits")
    pipe2 = InjectionRetrievalPipeline(config)
    pipe2.run()
    out = pipe2.plan.product_dir("fixed_amplitude_check")
    ret = pd.read_csv(os.path.join(out, "fixed_amplitude_check.csv"))
    assert abs(ret["s2n"].iat[0] - pos["s2n_final"]) < 0.05 * pos["s2n_final"]
    assert os.path.isfile(os.path.join(out, "pos_000_injected_cube.fits"))


def test_parallel_matches_serial(run, tmp_path):
    root, ini, pipe = run
    config = load_dataset_config(str(ini))
    config["data_dirs"]["DIR_WRITE"] = str(tmp_path) + "/"
    config["pipeline"]["fixed_amplitude_check"] = "False"
    pipe2 = InjectionRetrievalPipeline(config, n_proc=3)
    pipe2.run()
    a = pd.read_csv(os.path.join(pipe.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
    b = pd.read_csv(os.path.join(pipe2.plan.product_dir("amplitude_sweep"), "amplitude_sweep_results.csv"))
    assert np.allclose(a["ampl_final"], b["ampl_final"], rtol=1e-5)
    adi1 = fits.getdata(os.path.join(pipe.plan.product_dir("host_fit"), "adi_host_only.fits"))
    adi2 = fits.getdata(os.path.join(pipe2.plan.product_dir("host_fit"), "adi_host_only.fits"))
    assert np.allclose(adi1, adi2, equal_nan=True, atol=1e-4)
