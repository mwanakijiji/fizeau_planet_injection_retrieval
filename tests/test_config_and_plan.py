"""Blocks CSV, frame selectors, dataset configs, and the stage plan."""
import os

import pytest

from modules.pipeline_plan import STAGES, StagePlan
from modules.shared.dataset import (
    blocks_csv_path, load_blocks, load_dataset_config, parse_selector, select_frame_numbers, frame_subset,
)

ALL_ON = {s: True for s in STAGES}


def test_procyon_selection():
    config = load_dataset_config("procyon_240131")
    blocks = load_blocks(blocks_csv_path(config))
    basis = select_frame_numbers(blocks, config["frames"]["BASIS_SELECT"])
    assert basis == list(range(1, 501))
    sci = select_frame_numbers(blocks, config["frames"]["SCIENCE_SELECT"],
                               frame_subset(config["frames"]["SCIENCE_SUBSET"]))
    assert sci[0] == 501 and 10501 not in sci and 11501 in sci and 11700 not in sci
    assert not set(sci) & set(range(11801, 12801))  # no darks


def test_selector_parsing():
    s = parse_selector("target=Procyon, filter=A|B, type=SCI")
    assert s == {"target": {"Procyon"}, "filter": {"A", "B"}, "type": {"sci"}}
    with pytest.raises(ValueError):
        parse_selector("nonsense=1")
    with pytest.raises(ValueError):
        parse_selector("target")


def test_plan_start_stage_and_dirs(tmp_path):
    plan = StagePlan(ALL_ON, str(tmp_path), start_stage="sweep")
    assert plan.to_run == ["sweep"]
    assert plan.product_dir("decompose") == os.path.join(str(tmp_path), "01_host_decomposed", "")
    assert plan.product_dir("sweep") == os.path.join(str(tmp_path), "04_sweep", "")


def test_plan_fixed_numbering(tmp_path):
    flags = dict(ALL_ON, inject=False, retrieve=False)
    plan = StagePlan(flags, str(tmp_path), start_stage="basis")
    assert plan.to_run == ["basis", "decompose", "sweep"]
    assert plan.product_dir("sweep").rstrip("/").endswith("04_sweep")


def test_plan_requirements(tmp_path):
    with pytest.raises(ValueError, match="needs stage 'decompose'"):
        StagePlan(dict(ALL_ON, decompose=False), str(tmp_path), start_stage="basis")
    with pytest.raises(ValueError, match="not enabled"):
        StagePlan(dict(ALL_ON, basis=True, decompose=True, inject=False, retrieve=False, sweep=False),
                  str(tmp_path), start_stage="inject")


def test_plan_start_dir(tmp_path):
    other = tmp_path / "old_basis"
    other.mkdir()
    plan = StagePlan(ALL_ON, str(tmp_path / "w"), start_stage="decompose", start_dir=str(other))
    assert plan.product_dir("basis") == os.path.join(str(other), "")
    assert plan.product_dir("decompose").startswith(str(tmp_path / "w"))
    with pytest.raises(ValueError, match="does not exist"):
        StagePlan(ALL_ON, str(tmp_path), start_stage="decompose", start_dir=str(tmp_path / "nope"))


def test_plan_clobber_guard(tmp_path):
    plan = StagePlan(ALL_ON, str(tmp_path), start_stage="inject", clobber=True)
    dirs = plan.clobber_dirs()
    assert len(dirs) == 3 and all(d.startswith(str(tmp_path)) for d in dirs)
