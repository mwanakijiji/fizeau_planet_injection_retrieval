"""End to end on a small synthetic dataset: the basis is trained on unsaturated "ND" frames,
the science frames are 10x brighter and saturated, planets are injected, retrieved, and the
sweep finds the contrast for S/N = 5. Also checks the sweep shortcut against the full path."""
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
    for stage, names in {"basis": ["basis.fits"],
                         "decompose": ["recon_cube.fits", "resid_cube.fits", "resid_derot_cube.fits",
                                       "mask_cube.fits", "coeffs.fits", "adi_host_only.fits", "frames.csv"],
                         "inject": ["positions.csv", "pos_000_injected_cube.fits"],
                         "retrieve": ["retrieval.csv", "pos_001_adi.fits"],
                         "sweep": ["sweep_iterations.csv", "sweep_results.csv", "pos_000_adi_ring.fits"]}.items():
        for name in names:
            assert os.path.isfile(os.path.join(pipe.plan.product_dir(stage), name)), (stage, name)


def test_decompose_fills_saturated_cores(run):
    _, _, pipe = run
    d = pipe.plan.product_dir("decompose")
    frames = pd.read_csv(os.path.join(d, "frames.csv"))
    assert frames["fit_ok"].all() and (frames["n_saturated_pix"] > 0).all()
    recon, _, _ = read_cube(os.path.join(d, "recon_cube.fits"))
    # the true (unclipped) peaks are ~10000 x 0.9..1.1; the data are clipped at 3000
    peaks = np.nanmax(recon, axis=(1, 2))
    assert np.median(peaks) > 8000


def test_retrieved_planets_are_bright(run):
    _, _, pipe = run
    ret = pd.read_csv(os.path.join(pipe.plan.product_dir("retrieve"), "retrieval.csv"))
    assert (ret["s2n"] > 20).all()


def test_sweep_converges(run):
    _, _, pipe = run
    res = pd.read_csv(os.path.join(pipe.plan.product_dir("sweep"), "sweep_results.csv"))
    assert (res["status"] == "converged").all()
    assert ((res["s2n_final"] - 5).abs() <= 0.2).all()
    assert (res["ampl_final"] > 0).all() and (res["ampl_final"] < 1e-2).all()


def test_sweep_shortcut_matches_full_path(run, tmp_path):
    """Inject + retrieve at the sweep's final contrast reproduces the sweep's S/N."""
    root, ini, pipe = run
    res = pd.read_csv(os.path.join(pipe.plan.product_dir("sweep"), "sweep_results.csv"))
    config = load_dataset_config(str(ini))
    config["data_dirs"]["DIR_WRITE"] = str(tmp_path) + "/"
    config["pipeline"]["START_STAGE"] = "inject"
    config["pipeline"]["START_DIR"] = pipe.plan.product_dir("decompose")
    config["pipeline"]["sweep"] = "False"
    # START_DIR replaces decompose; the basis is read from its own directory of the first run
    pos = res.iloc[0]
    config["injection"]["POSITIONS"] = f"{pos['rad_pix']}, {pos['angle_deg']}"
    config["injection"]["UNITS"] = "pix"
    config["injection"]["AMPL_START"] = repr(float(pos["ampl_final"]))
    config["data_dirs"]["DIR_WRITE"] = str(tmp_path) + "/"
    os.makedirs(tmp_path / "00_pca_basis", exist_ok=True)
    os.symlink(os.path.join(pipe.plan.product_dir("basis"), "basis.fits"), tmp_path / "00_pca_basis" / "basis.fits")
    pipe2 = InjectionRetrievalPipeline(config)
    pipe2.run()
    ret = pd.read_csv(os.path.join(pipe2.plan.product_dir("retrieve"), "retrieval.csv"))
    assert abs(ret["s2n"].iat[0] - pos["s2n_final"]) < 0.05 * pos["s2n_final"]


def test_parallel_matches_serial(run, tmp_path):
    root, ini, pipe = run
    config = load_dataset_config(str(ini))
    config["data_dirs"]["DIR_WRITE"] = str(tmp_path) + "/"
    config["pipeline"]["inject"] = "False"
    config["pipeline"]["retrieve"] = "False"
    pipe2 = InjectionRetrievalPipeline(config, n_proc=3)
    pipe2.run()
    a = pd.read_csv(os.path.join(pipe.plan.product_dir("sweep"), "sweep_results.csv"))
    b = pd.read_csv(os.path.join(pipe2.plan.product_dir("sweep"), "sweep_results.csv"))
    assert np.allclose(a["ampl_final"], b["ampl_final"], rtol=1e-5)
    adi1 = fits.getdata(os.path.join(pipe.plan.product_dir("decompose"), "adi_host_only.fits"))
    adi2 = fits.getdata(os.path.join(pipe2.plan.product_dir("decompose"), "adi_host_only.fits"))
    assert np.allclose(adi1, adi2, equal_nan=True, atol=1e-4)
