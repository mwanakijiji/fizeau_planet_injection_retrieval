"""Blocks CSV, frame selectors, dataset configs, and the stage plan."""
import os
import re

import pytest

from modules.pipeline_plan import STAGES, StagePlan
from modules.shared.dataset import (
    blocks_csv_path, load_blocks, load_dataset_config, parse_selector, select_frame_numbers, frame_subset,
)

ALL_ON = {s: True for s in STAGES}


def test_procyon_selection():
    config = load_dataset_config("procyon_240131")
    blocks = load_blocks(blocks_csv_path(config))
    basis = select_frame_numbers(blocks, config["frames"]["HOST_BASIS_SELECT"])
    assert basis == list(range(1, 501))
    sci = select_frame_numbers(blocks, config["frames"]["SCIENCE_SELECT"],
                               frame_subset(config["frames"]["SCIENCE_SUBSET"]))
    assert sci[0] == 501 and 10501 not in sci and 11501 in sci and 11700 not in sci
    assert not set(sci) & set(range(11801, 12801))  # no darks


def test_procyon_config_is_complete():
    """The dataset .ini is the whole config: it parses, and has the 12 x 12 injection grid."""
    from modules.pipeline import Settings
    config = load_dataset_config("procyon_240131")
    st = Settings(config)
    assert len(st.positions) == 144
    assert StagePlan.from_config(config).enabled_stages == ["host_basis", "host_fit", "amplitude_sweep",
                                                            "contrast_curve_1d"]


@pytest.mark.parametrize("section, text, new", [
    ("sweep", "BRACKET_FACTOR: 10", "[amplitude_sweep] AMPL_STEP_FACTOR"),
    ("amplitude_sweep", "MAX_ITER: 30", "[amplitude_sweep] MAX_TRIALS"),
    ("injection", "AMPL_START: 1e-2", "[amplitude_sweep] AMPL_START"),
    ("frames", "BASIS_SELECT: type=sci", "[frames] HOST_BASIS_SELECT"),
    ("pipeline", "inject: True", "fixed_amplitude_check"),
])
def test_old_names_rejected(tmp_path, section, text, new):
    ini = tmp_path / "old.ini"
    ini.write_text(f"[dataset]\nNAME: old\n\n[{section}]\n{text}\n")
    with pytest.raises(ValueError, match=re.escape(new)):
        load_dataset_config(str(ini))


def test_selector_parsing():
    s = parse_selector("target=Procyon, filter=A|B, type=SCI")
    assert s == {"target": {"Procyon"}, "filter": {"A", "B"}, "type": {"sci"}}
    with pytest.raises(ValueError):
        parse_selector("nonsense=1")
    with pytest.raises(ValueError):
        parse_selector("target")


def test_plan_start_stage_and_dirs(tmp_path):
    plan = StagePlan(ALL_ON, str(tmp_path), start_stage="amplitude_sweep")
    assert plan.to_run == ["amplitude_sweep", "contrast_curve_1d", "contrast_map_2d", "fixed_amplitude_check"]
    assert plan.product_dir("host_fit") == os.path.join(str(tmp_path), "01_host_fit", "")
    assert plan.product_dir("amplitude_sweep") == os.path.join(str(tmp_path), "02_amplitude_sweep", "")


def test_plan_fixed_numbering(tmp_path):
    flags = dict(ALL_ON, fixed_amplitude_check=False)
    plan = StagePlan(flags, str(tmp_path), start_stage="host_basis")
    assert plan.to_run == ["host_basis", "host_fit", "amplitude_sweep", "contrast_curve_1d", "contrast_map_2d"]
    assert plan.product_dir("contrast_curve_1d").rstrip("/").endswith("03_contrast_curve_1d")


def test_plan_requirements(tmp_path):
    with pytest.raises(ValueError, match="needs stage 'host_fit'"):
        StagePlan(dict(ALL_ON, host_fit=False), str(tmp_path), start_stage="host_basis")
    with pytest.raises(ValueError, match="not enabled"):
        StagePlan(dict(ALL_ON, amplitude_sweep=False, contrast_curve_1d=False, contrast_map_2d=False,
                       fixed_amplitude_check=False),
                  str(tmp_path), start_stage="amplitude_sweep")


def test_plan_start_dir(tmp_path):
    other = tmp_path / "old_basis"
    other.mkdir()
    plan = StagePlan(ALL_ON, str(tmp_path / "w"), start_stage="host_fit", start_dir=str(other))
    assert plan.product_dir("host_basis") == os.path.join(str(other), "")
    assert plan.product_dir("host_fit").startswith(str(tmp_path / "w"))
    with pytest.raises(ValueError, match="does not exist"):
        StagePlan(ALL_ON, str(tmp_path), start_stage="host_fit", start_dir=str(tmp_path / "nope"))


def test_plan_clobber_guard(tmp_path):
    plan = StagePlan(ALL_ON, str(tmp_path), start_stage="amplitude_sweep", clobber=True)
    dirs = plan.clobber_dirs()
    assert len(dirs) == 4 and all(d.startswith(str(tmp_path)) for d in dirs)


def test_plan_contrast_curve_needs_sweep(tmp_path):
    with pytest.raises(ValueError, match="needs stage 'amplitude_sweep'"):
        StagePlan(dict(ALL_ON, amplitude_sweep=False), str(tmp_path), start_stage="host_basis")
    plan = StagePlan(ALL_ON, str(tmp_path), start_stage="contrast_curve_1d")
    assert plan.to_run == ["contrast_curve_1d", "contrast_map_2d", "fixed_amplitude_check"]
    assert plan.product_dir("contrast_curve_1d") == os.path.join(str(tmp_path), "03_contrast_curve_1d", "")
