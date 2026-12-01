"""
Reading and writing frames and cubes.

Single frames: adapted from ``procyon_fizeau/modules/preprocessing/frame_io.py``. Every frame
keeps its original FITS header (so ``LBT_PARA`` etc. survive), and the pipeline's keywords go
into a ``reduction`` header section placed directly below the ``lmircam`` section.

Cubes: the stages of this pipeline pass cubes (one slice per frame) between each other. A cube
file holds the data in the primary HDU and a ``FRAMES`` binary-table extension with one row
per slice (at least ``frame_num`` and ``pa``), so a cube always knows which frames it holds.
"""

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

# keywords that describe the raw (integer, 3D) data and must not be copied onto float frames
_RAW_ONLY_KEYS = ("BZERO", "BSCALE", "BLANK", "NAXIS3")

# header section holding the pipeline's keywords, and the section it is placed below
REDUCTION_SECTION = "reduction"
PARENT_SECTION = "lmircam"
# separator line of the section triplets, as in the raw LMIRcam headers
_SECTION_RULE = "-" * 24


def _is_rule(card):
    '''
    Whether ``card`` is a section separator (a COMMENT card of dashes only).

    INPUTS:
    - card (Card): Header card

    OUTPUTS:
    - is_rule (bool)
    '''
    text = str(card.value).strip()
    return card.keyword == "COMMENT" and len(text) > 0 and set(text) == {"-"}


def _section_starts(header):
    '''
    Positions and names of the section triplets in ``header``.

    INPUTS:
    - header (Header): FITS header

    OUTPUTS:
    - starts (list of tuple): ``(index of the first separator card, lower-case name)``
    '''
    cards = header.cards
    starts = []
    for i in range(len(cards) - 2):
        if (_is_rule(cards[i]) and cards[i + 1].keyword == "COMMENT"
                and not _is_rule(cards[i + 1]) and _is_rule(cards[i + 2])):
            starts.append((i, str(cards[i + 1].value).strip().lower()))
    return starts


def _find_section(header, name):
    '''
    Card index range of the section ``name`` (case-insensitive).

    INPUTS:
    - header (Header): FITS header
    - name (str): Section name

    OUTPUTS:
    - bounds (tuple or None): ``(start, end)``; None if there is no such section
    '''
    starts = _section_starts(header)
    for k, (i, sec) in enumerate(starts):
        if sec == name.lower():
            end = starts[k + 1][0] if k + 1 < len(starts) else len(header)
            return i, end
    return None


def set_reduction_keys(header, values):
    '''
    Set pipeline keywords in the ``reduction`` section of ``header`` (in place). The section is
    made (below ``lmircam``, or at the end of the header) if it does not exist.

    INPUTS:
    - header (Header): FITS header, modified in place
    - values (dict): ``{key: value}`` or ``{key: (value, comment)}``

    OUTPUTS:
    - header (Header): The same header
    '''
    if _find_section(header, REDUCTION_SECTION) is None:
        parent = _find_section(header, PARENT_SECTION)
        idx = parent[1] if parent is not None else len(header)
        for j, text in enumerate((_SECTION_RULE, REDUCTION_SECTION, _SECTION_RULE)):
            header.insert(idx + j, ("COMMENT", text))

    for key, value in values.items():
        value, comment = value if isinstance(value, tuple) else (value, None)
        start, end = _find_section(header, REDUCTION_SECTION)
        in_section = [i for i in range(start + 3, end) if header.cards[i].keyword == key.upper()]
        if in_section:
            header[in_section[0]] = value if comment is None else (value, comment)
            continue
        if key in header:
            header.remove(key, remove_all=True)
            start, end = _find_section(header, REDUCTION_SECTION)
        header.insert(end, fits.Card(key, value, comment or ""))
    return header


def clean_header(header):
    '''
    Copy of ``header`` without the keywords that only apply to the raw integer cube.

    INPUTS:
    - header (Header): FITS header

    OUTPUTS:
    - header (Header): Cleaned copy
    '''
    header = header.copy()
    for key in _RAW_ONLY_KEYS:
        header.remove(key, ignore_missing=True, remove_all=True)
    return header


def read_frame(path):
    '''
    Read a 2D frame as float32 with its header.

    INPUTS:
    - path (str): FITS file

    OUTPUTS:
    - data (numpy array): float32 frame
    - header (Header): Primary header
    '''
    with fits.open(path) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
    return data, header


def write_frame(path, data, header, red_step, extra=None):
    '''
    Write a frame as float32, with the cleaned header and ``RED_STEP`` set in the ``reduction``
    section.

    INPUTS:
    - path (str): Output FITS file
    - data (numpy array): Frame
    - header (Header): Header to carry along
    - red_step (str): Value for ``RED_STEP``
    - extra (dict): Further keywords, ``{key: value}`` or ``{key: (value, comment)}``
    '''
    header = clean_header(header)
    set_reduction_keys(header, {"RED_STEP": red_step, **(extra or {})})
    fits.writeto(path, np.asarray(data, dtype=np.float32), header=header, overwrite=True)


def header_float(header, key):
    '''
    A header value as float (LMIRcam stores many numbers as padded strings, e.g. ``LBT_PARA``).

    INPUTS:
    - header (Header): FITS header
    - key (str): Keyword

    OUTPUTS:
    - value (float): The value (raises KeyError if missing, ValueError if not numeric)
    '''
    return float(str(header[key]).strip())


def write_cube(path, cube, frames, header=None, extra=None, dtype=np.float32):
    '''
    Write a cube with its per-slice frame table.

    INPUTS:
    - path (str): Output FITS file
    - cube (numpy array): (n_frames, ny, nx) data (or (n_frames, n) for e.g. coefficients)
    - frames (DataFrame): One row per slice, at least ``frame_num`` and ``pa``; written as the
      ``FRAMES`` binary-table extension
    - header (Header or None): Primary header to start from
    - extra (dict or None): Keywords for the primary header, ``{key: value}`` or ``{key: (value, comment)}``
    - dtype (numpy dtype): Data type written
    '''
    if len(frames) != cube.shape[0]:
        raise ValueError(f"Cube has {cube.shape[0]} slices but the frame table {len(frames)} rows")
    header = fits.Header() if header is None else clean_header(header)
    for key, value in (extra or {}).items():
        header[key] = value
    primary = fits.PrimaryHDU(np.asarray(cube, dtype=dtype), header=header)
    table = fits.BinTableHDU(Table.from_pandas(frames.reset_index(drop=True)), name="FRAMES")
    fits.HDUList([primary, table]).writeto(path, overwrite=True)


def read_cube(path, memmap=False):
    '''
    Read a cube written by ``write_cube``.

    INPUTS:
    - path (str): FITS file
    - memmap (bool): Memory-map the data (read-only) instead of loading it

    OUTPUTS:
    - cube (numpy array): The data (float32 unless written otherwise)
    - frames (DataFrame): The per-slice frame table
    - header (Header): Primary header
    '''
    with fits.open(path, memmap=memmap) as hdul:
        data = hdul[0].data
        cube = np.array(data) if not memmap else data
        header = hdul[0].header.copy()
        frames = Table(hdul["FRAMES"].data).to_pandas()
    for col in frames.columns:
        if frames[col].dtype == object:
            frames[col] = frames[col].str.decode("utf-8") if isinstance(frames[col].iat[0], bytes) else frames[col]
    return cube, frames, header


def frames_table(frame_nums, pas, **cols):
    '''
    Build a frame table for ``write_cube``.

    INPUTS:
    - frame_nums (sequence of int): Frame numbers
    - pas (sequence of float): Parallactic angles (deg)
    - **cols: Further columns of the same length

    OUTPUTS:
    - frames (DataFrame): Columns ``frame_num``, ``pa`` and any others
    '''
    return pd.DataFrame({"frame_num": np.asarray(frame_nums, dtype=np.int64),
                         "pa": np.asarray(pas, dtype=np.float64), **cols})
