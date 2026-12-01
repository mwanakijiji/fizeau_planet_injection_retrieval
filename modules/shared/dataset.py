"""
Dataset descriptors: everything that differs from one observing dataset to the next.

Adapted from ``procyon_fizeau/modules/shared/dataset.py``.

A dataset ``<name>`` is described by two files in ``scripts/config_files/datasets/``:

1. ``<name>.ini``: the complete config of the run (directories, filename prefix, stages,
   which frames train the host basis and which are science frames, optics, injection
   positions, amplitude sweep, contrast curve). There is no shared base config: every option
   is in this file (``procyon_240131.ini`` documents them all). Options left out take the
   defaults in ``modules/pipeline.py``. Names that were renamed are rejected (``RENAMED``).

2. The *blocks CSV* (``<name>_blocks.csv``, or whatever ``[dataset] BLOCKS_CSV`` names): the
   observing log of the night, one row per *block* (a run of consecutive frame numbers with
   the same target, filter and nod position). Same format as in ``procyon_fizeau``:

   ============  ==========================================================
   column        meaning
   ============  ==========================================================
   frame_start   first frame number of the block (inclusive)
   frame_stop    last frame number of the block (inclusive)
   target        target name, e.g. ``Procyon``
   filter        filter name, e.g. ``Br-Alpha-On``
   quadrant      detector region holding the star (nod position); may be blank
   star_y        approximate star row on the detector (may be blank)
   star_x        approximate star column on the detector (may be blank)
   type          ``sci`` (science), ``dark`` or ``cal`` (other calibration)
   ============  ==========================================================

   Blocks must not overlap; bad frames are left out of the CSV.

Frames are chosen with *selectors* (``[frames] HOST_BASIS_SELECT`` / ``SCIENCE_SELECT``) that match
block columns, e.g. ``target=Procyon, filter=Br-Alpha-On, type=sci`` (``select_frame_numbers``).
"""

import configparser
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "scripts" / "config_files"
DATASETS_DIR = CONFIG_DIR / "datasets"

BLOCK_COLUMNS = ["frame_start", "frame_stop", "target", "filter", "quadrant",
                 "star_y", "star_x", "type"]
# allowed values of the ``type`` column
BLOCK_TYPES = ("sci", "dark", "cal")
# block columns a selector may match on
SELECTABLE = ("target", "filter", "quadrant", "type")

# config sections the pipeline reads (missing ones are added empty, so their defaults apply)
SECTIONS = ("dataset", "data_dirs", "pipeline", "stage_dirs", "frames", "optics", "geometry", "pca",
            "injection_positions", "retrieval", "amplitude_sweep", "contrast_curve_1d",
            "contrast_map_2d", "fixed_amplitude_check", "run")

# old (section, key) -> new name; key None = the whole section. Old names are rejected.
RENAMED = {
    ("injection", None): "[injection_positions] (and AMPL_START -> [amplitude_sweep], "
                         "INTERP_ORDER -> [geometry])",
    ("injection", "POSITIONS"): "[injection_positions] EXTRA_POSITIONS",
    ("injection", "AMPL_START"): "[amplitude_sweep] AMPL_START",
    ("injection", "INTERP_ORDER"): "[geometry] INTERP_ORDER",
    ("injection_positions", "POSITIONS"): "[injection_positions] EXTRA_POSITIONS",
    ("sweep", None): "[amplitude_sweep]",
    ("sweep", "BRACKET_FACTOR"): "[amplitude_sweep] AMPL_STEP_FACTOR",
    ("sweep", "MAX_ITER"): "[amplitude_sweep] MAX_TRIALS",
    ("sweep", "MIN_LOG_BRACKET"): "[amplitude_sweep] AMPL_PRECISION_DEX",
    ("sweep", "WRITE_RING_IMAGES"): "[amplitude_sweep] WRITE_ADI_IMAGES",
    ("amplitude_sweep", "BRACKET_FACTOR"): "[amplitude_sweep] AMPL_STEP_FACTOR",
    ("amplitude_sweep", "MAX_ITER"): "[amplitude_sweep] MAX_TRIALS",
    ("amplitude_sweep", "MIN_LOG_BRACKET"): "[amplitude_sweep] AMPL_PRECISION_DEX",
    ("amplitude_sweep", "WRITE_RING_IMAGES"): "[amplitude_sweep] WRITE_ADI_IMAGES",
    ("frames", "BASIS_SELECT"): "[frames] HOST_BASIS_SELECT",
    ("frames", "BASIS_SUBSET"): "[frames] HOST_BASIS_SUBSET",
    ("frames", "BASIS_STRIDE"): "[frames] HOST_BASIS_STRIDE",
}
for _sec in ("pipeline", "stage_dirs"):
    RENAMED.update({(_sec, "basis"): f"[{_sec}] host_basis", (_sec, "decompose"): f"[{_sec}] host_fit",
                    (_sec, "sweep"): f"[{_sec}] amplitude_sweep",
                    (_sec, "inject"): f"[{_sec}] fixed_amplitude_check (inject and retrieve are one stage now)",
                    (_sec, "retrieve"): f"[{_sec}] fixed_amplitude_check (inject and retrieve are one stage now)"})


def dataset_ini_path(dataset):
    '''
    Resolve a dataset name or a path to its ``.ini`` file.

    INPUTS:
    - dataset (str): Name in ``scripts/config_files/datasets/`` (e.g. ``procyon_240131``) or a path to an ``.ini``

    OUTPUTS:
    - path (Path): Absolute path to the dataset ``.ini``
    '''
    path = Path(dataset).expanduser()
    if path.suffix != ".ini":
        path = DATASETS_DIR / f"{dataset}.ini"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {path}")
    return path.resolve()


def check_renamed(config, source="config"):
    '''
    Reject sections and keys that were renamed (``RENAMED``), naming the new ones.

    INPUTS:
    - config (ConfigParser): Config as read from the dataset ``.ini``
    - source (str): Name of the file (for the message)

    OUTPUTS:
    - None (raises ValueError listing every old name found)
    '''
    found = []
    for (sec, key), new in RENAMED.items():
        if not config.has_section(sec):
            continue
        if key is None:
            found.append(f"[{sec}] was renamed to {new}")
        elif config.has_option(sec, key):
            found.append(f"[{sec}] {key} was renamed to {new}")
    if found:
        raise ValueError(f"{source} uses old option names:\n  " + "\n  ".join(found))


def load_dataset_config(dataset):
    '''
    Read the dataset config (the complete config of a run; there is no base config).

    INPUTS:
    - dataset (str): Dataset name or path to its ``.ini``

    OUTPUTS:
    - config (ConfigParser): The config, with every section in ``SECTIONS`` present (empty if
      the file leaves it out); ``config['dataset']['INI_PATH']`` holds the dataset file
    '''
    ini = dataset_ini_path(dataset)
    config = configparser.ConfigParser()
    if str(ini) not in config.read(str(ini)):
        raise IOError(f"Could not read {ini}")
    check_renamed(config, str(ini))
    for sec in SECTIONS:
        if not config.has_section(sec):
            config.add_section(sec)
    config["dataset"]["INI_PATH"] = str(ini)
    return config


def blocks_csv_path(config):
    '''
    Path of the blocks CSV named by ``[dataset] BLOCKS_CSV`` (relative to the dataset ``.ini``).

    INPUTS:
    - config (ConfigParser): Merged config (``[dataset] BLOCKS_CSV`` and ``INI_PATH``)

    OUTPUTS:
    - csv (Path): Blocks CSV path
    '''
    csv = Path(config["dataset"]["BLOCKS_CSV"]).expanduser()
    if not csv.is_absolute():
        csv = Path(config["dataset"]["INI_PATH"]).parent / csv
    return csv


def load_blocks(csv):
    '''
    Read and validate a blocks CSV (see the module docstring for what a block is).

    INPUTS:
    - csv (str or Path): Blocks CSV

    OUTPUTS:
    - blocks (DataFrame): One row per block, sorted by ``frame_start``; ``star_y``/``star_x``
      are nullable integers, ``type`` is one of ``BLOCK_TYPES`` (lower case)
    '''
    blocks = pd.read_csv(csv, comment="#", skipinitialspace=True,
                         dtype={"target": str, "filter": str, "quadrant": str, "type": str})
    missing = [c for c in BLOCK_COLUMNS if c not in blocks.columns]
    if missing:
        raise ValueError(f"{csv}: missing columns {missing}")

    blocks = blocks[BLOCK_COLUMNS].copy()
    blocks["frame_start"] = blocks["frame_start"].astype(int)
    blocks["frame_stop"] = blocks["frame_stop"].astype(int)
    blocks["star_y"] = pd.to_numeric(blocks["star_y"]).astype("Int64")
    blocks["star_x"] = pd.to_numeric(blocks["star_x"]).astype("Int64")
    for col in ("target", "filter", "quadrant", "type"):
        blocks[col] = blocks[col].fillna("").str.strip()
    blocks["type"] = blocks["type"].str.lower()
    bad = sorted(set(blocks["type"]) - set(BLOCK_TYPES))
    if bad:
        raise ValueError(f"{csv}: unknown block type(s) {bad}; allowed: {list(BLOCK_TYPES)}")
    blocks = blocks.sort_values("frame_start").reset_index(drop=True)

    if (blocks["frame_stop"] < blocks["frame_start"]).any():
        raise ValueError(f"{csv}: a block has frame_stop < frame_start")
    overlap = blocks["frame_start"].values[1:] <= blocks["frame_stop"].values[:-1]
    if overlap.any():
        i = int(np.argmax(overlap))
        raise ValueError(f"{csv}: blocks overlap at rows {i} and {i + 1}")
    sci = blocks[blocks["type"] == "sci"]
    if (sci["target"] == "").any() or (sci["filter"] == "").any():
        raise ValueError(f"{csv}: every block with type=sci needs a target and filter")
    return blocks


def block_for_frame(blocks, frame_num):
    '''
    Return the block containing ``frame_num``, or ``None`` if no block contains it.

    INPUTS:
    - blocks (DataFrame): Output of ``load_blocks``
    - frame_num (int): Frame number

    OUTPUTS:
    - block (Series or None): The matching row (its index ``.name`` is the block id)
    '''
    i = np.searchsorted(blocks["frame_start"].values, frame_num, side="right") - 1
    if i < 0 or frame_num > blocks["frame_stop"].iat[i]:
        return None
    return blocks.iloc[i]


def frame_number(file_name, prefix):
    '''
    Frame number from a filename like ``<prefix><NNNNNN>.fits``.

    INPUTS:
    - file_name (str): File name or path
    - prefix (str): Text just before the frame number (e.g. ``lm_240131_``)

    OUTPUTS:
    - frame_num (int or None): Frame number, or None if it does not parse
    '''
    base = os.path.basename(file_name)
    if prefix not in base:
        return None
    try:
        return int(base.split(prefix, 1)[1].split(".fits")[0])
    except ValueError:
        return None


def frame_file_name(directory, prefix, frame_num):
    '''
    Path of frame ``frame_num`` in ``directory`` (``<prefix><NNNNNN>.fits``).

    INPUTS:
    - directory (str): Directory
    - prefix (str): Filename prefix (e.g. ``lm_240131_``)
    - frame_num (int): Frame number

    OUTPUTS:
    - path (str): File path (whether or not it exists)
    '''
    return os.path.join(directory, f"{prefix}{int(frame_num):06d}.fits")


def parse_selector(text):
    '''
    Parse a frame selector like ``target=Procyon, filter=Br-Alpha-On, type=sci``.

    INPUTS:
    - text (str): Comma-separated ``column=value`` pairs; columns from ``SELECTABLE``. A value
      may list alternatives separated by ``|`` (e.g. ``filter=A|B``).

    OUTPUTS:
    - selector (dict): Column -> set of allowed values
    '''
    selector = {}
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Selector term must look like 'column=value', got {tok!r}")
        col, val = (s.strip() for s in tok.split("=", 1))
        col = col.lower()
        if col not in SELECTABLE:
            raise ValueError(f"Selector column {col!r} not one of {SELECTABLE}")
        values = {v.strip() for v in val.split("|")}
        selector[col] = {v.lower() for v in values} if col == "type" else values
    if not selector:
        raise ValueError(f"Empty frame selector: {text!r}")
    return selector


def select_blocks(blocks, selector):
    '''
    The blocks matching a selector.

    INPUTS:
    - blocks (DataFrame): Output of ``load_blocks``
    - selector (dict or str): Output of ``parse_selector``, or its text

    OUTPUTS:
    - selected (DataFrame): Matching rows
    '''
    if isinstance(selector, str):
        selector = parse_selector(selector)
    keep = np.ones(len(blocks), dtype=bool)
    for col, values in selector.items():
        keep &= blocks[col].isin(values).values
    return blocks[keep]


def select_frame_numbers(blocks, selector, subset=None):
    '''
    Sorted frame numbers of the blocks matching a selector, optionally restricted to ranges.

    INPUTS:
    - blocks (DataFrame): Output of ``load_blocks``
    - selector (dict or str): Output of ``parse_selector``, or its text
    - subset (list of tuple or None): Inclusive ``(lo, hi)`` ranges to keep (``parse_frame_ranges``);
      None keeps all

    OUTPUTS:
    - nums (list of int): Frame numbers
    '''
    nums = set()
    for row in select_blocks(blocks, selector).itertuples():
        nums.update(range(int(row.frame_start), int(row.frame_stop) + 1))
    if subset is not None:
        nums = {n for n in nums if any(lo <= n <= hi for lo, hi in subset)}
    return sorted(nums)


def parse_frame_ranges(text):
    '''
    Parse ``"501-600,10501-10600,7"`` into a list of inclusive ``(lo, hi)`` tuples.

    INPUTS:
    - text (str): Comma-separated frame numbers and ``lo-hi`` ranges

    OUTPUTS:
    - ranges (list of tuple): Inclusive ``(lo, hi)`` ranges; a single number gives ``(n, n)``
    '''
    ranges = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-")
            ranges.append((int(lo), int(hi)))
        else:
            ranges.append((int(tok), int(tok)))
    return ranges


def frame_subset(text):
    '''
    Frame ranges from a ``FRAME_SUBSET``-style value: ``all`` (or blank) for every frame, else
    comma-separated frame numbers and ``lo-hi`` ranges.

    INPUTS:
    - text (str or None): Config value

    OUTPUTS:
    - ranges (list of tuple or None): Inclusive ``(lo, hi)`` ranges, or None for all frames
    '''
    text = (text or "").strip()
    if text.lower() in ("", "all"):
        return None
    return parse_frame_ranges(text)
