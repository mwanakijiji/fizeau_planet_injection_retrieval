"""The 1D contrast curve built from sweep results."""
import numpy as np
import pandas as pd
import pytest

from modules.contrast_curve.curve_1d import contrast_curve_1d, delta_mag, plot_contrast_curve_1d


def sweep_table():
    # two radii (the second one with float noise in rad_pix), three angles each
    rad = [10., 10., 10., 20.0000001, 20., 19.9999999]
    ampl = [1e-3, 2e-3, 4e-3, 1e-4, 3e-4, np.nan]
    status = ["converged", "converged", "converged", "converged", "converged", "no_bracket_high"]
    return pd.DataFrame({"pos_id": range(6), "rad_pix": rad, "rad_asec": np.array(rad) * 0.01,
                         "rad_lod": np.array(rad) / 4, "angle_deg": [0, 120, 240] * 2,
                         "status": status, "ampl_final": ampl, "s2n_final": 5., "sn_target": 5.})


def test_combine_over_angle():
    res = sweep_table()
    med = contrast_curve_1d(res, "median")
    assert list(med["n_positions"]) == [3, 3] and list(med["n_reached"]) == [3, 2]
    assert np.allclose(med["contrast"], [2e-3, 2e-4])
    assert np.allclose(med["delta_mag"], -2.5 * np.log10([2e-3, 2e-4]))
    assert np.allclose(contrast_curve_1d(res, "worst")["contrast"], [4e-3, 3e-4])
    assert np.allclose(contrast_curve_1d(res, "mean")["contrast"], [7e-3 / 3, 2e-4])
    with pytest.raises(ValueError):
        contrast_curve_1d(res, "max")


def test_unconverged_positions_left_out():
    res = sweep_table()
    # bracketed but not converged: ampl_final is an interpolation, not S/N = target
    res.loc[0, "status"] = "max_trials"
    res.loc[3:5, "status"] = "snr_nan"
    curve = contrast_curve_1d(res)
    assert curve["n_reached"].tolist() == [2, 0]
    assert np.isclose(curve["contrast"].iat[0], 3e-3)
    assert np.isnan(curve["contrast"].iat[1]) and np.isnan(curve["delta_mag"].iat[1])


def test_delta_mag_nonpositive():
    assert np.isnan(delta_mag(0.)) and np.isnan(delta_mag(-1.)) and np.isclose(delta_mag(1e-2), 5.)


@pytest.mark.parametrize("unit", ["asec", "lambda_over_D", "pix"])
def test_plot_writes_file(tmp_path, unit):
    res = sweep_table()
    path = tmp_path / f"cc_{unit}.png"
    plot_contrast_curve_1d(contrast_curve_1d(res), res, str(path), unit, title="test")
    assert path.stat().st_size > 0
