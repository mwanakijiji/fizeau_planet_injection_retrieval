"""
Which pipeline stages run, and where each one writes its products.

Adapted from ``procyon_fizeau/modules/preprocessing/stage_plan.py``. The ``[pipeline]`` config
section has a True/False flag for every stage in ``STAGES``:

    host_basis         build the host-star PCA basis from the HOST_BASIS_SELECT frames
    host_fit           fit the basis to every science frame (SCIENCE_SELECT); write
                       reconstructions, residuals, fit masks, derotated residuals and the
                       host-only ADI image
    amplitude_sweep    inject a planet at every position into all science frames, retrieve it,
                       and search the amplitude at which its S/N reaches SN_TARGET (in memory;
                       no injected cubes are written)
    contrast_curve_1d  combine the sweep results over angle into contrast vs. radius; write a
                       table and a plot
    contrast_map_2d    STUB (no map yet): 2D color map of the retrievable contrast at every
                       position, from the sweep results
    fixed_amplitude_check
                       optional cross-check: inject at one amplitude (AMPL), retrieve, measure
                       S/N; optionally write the injected cubes (large)

Each stage writes to ``DIR_WRITE/<NN>_<stem>/``; ``NN`` is the stage's fixed index in
``STAGES`` (so turning a stage on or off never moves the products of the others), and ``<stem>`` comes from ``[stage_dirs]``.

``START_STAGE`` is the first stage to run; enabled stages before it are taken as done and their
products are read from disk. ``START_DIR``, if set, replaces the product directory of the last
enabled stage before ``START_STAGE`` (e.g. a basis made in another run). ``CLOBBER = True``
deletes the output directories of the stages that run before running them.

No numpy here, so scripts can import this before setting BLAS thread limits.
"""

import os

STAGES = ["host_basis", "host_fit", "amplitude_sweep", "contrast_curve_1d", "contrast_map_2d",
          "fixed_amplitude_check"]

# stage -> stages that must also be enabled (their products are read)
REQUIRES = {
    "host_fit": ["host_basis"],
    "amplitude_sweep": ["host_basis", "host_fit"],
    "contrast_curve_1d": ["amplitude_sweep"],
    "contrast_map_2d": ["amplitude_sweep"],
    "fixed_amplitude_check": ["host_basis", "host_fit"],
}

DEFAULT_STEMS = {s: s for s in STAGES}


class StagePlan:
    '''
    The enabled stages, the ones to run now, and their product directories.
    '''

    def __init__(self, flags, dir_write, start_stage, stems=None, start_dir=None, clobber=False):
        '''
        Validate the chain.

        INPUTS:
        - flags (dict): Stage name -> bool, for every stage in ``STAGES``
        - dir_write (str): Root of the stage directories
        - start_stage (str): First stage to run (must be enabled)
        - stems (dict or None): Stage -> directory stem (default ``DEFAULT_STEMS``)
        - start_dir (str or None): Replaces the product directory of the last enabled stage
          before ``start_stage``
        - clobber (bool): Delete the output directories of the stages that run, before running

        OUTPUTS:
        - None (raises ValueError if the configuration is inconsistent)
        '''
        unknown = set(flags) - set(STAGES)
        missing = set(STAGES) - set(flags)
        if unknown or missing:
            raise ValueError(f"[pipeline] flags: unknown {sorted(unknown)}, missing {sorted(missing)}; "
                             f"need one True/False flag per stage in {STAGES}")
        self.flags = {s: bool(flags[s]) for s in STAGES}
        self.enabled_stages = [s for s in STAGES if self.flags[s]]
        self.stems = {**DEFAULT_STEMS, **(stems or {})}
        self.dir_write = dir_write
        self.clobber = bool(clobber)

        if start_stage not in STAGES:
            raise ValueError(f"START_STAGE {start_stage!r} is not a stage; choose from {STAGES}")
        if not self.flags[start_stage]:
            raise ValueError(f"START_STAGE {start_stage!r} is not enabled in [pipeline]")
        self.start_stage = start_stage
        for stage, needed in REQUIRES.items():
            for n in needed:
                if self.flags[stage] and not self.flags[n]:
                    raise ValueError(f"stage {stage!r} needs stage {n!r} to be enabled too "
                                     f"(set START_STAGE after it to reuse its products)")
        self.to_run = [s for s in self.enabled_stages if STAGES.index(s) >= STAGES.index(start_stage)]

        before = [s for s in self.enabled_stages if STAGES.index(s) < STAGES.index(start_stage)]
        self.start_dir = start_dir or None
        self.start_dir_stage = before[-1] if (self.start_dir and before) else None
        if self.start_dir and not before:
            raise ValueError(f"START_DIR is set but no enabled stage comes before START_STAGE {start_stage!r}")
        if self.start_dir and not os.path.isdir(self.start_dir):
            raise ValueError(f"START_DIR does not exist: {self.start_dir}")

    @classmethod
    def from_config(cls, config, start_stage=None):
        '''
        Build the plan from the merged config (``[pipeline]``, ``[stage_dirs]``, ``[data_dirs]``).

        INPUTS:
        - config (ConfigParser): Merged base + dataset config
        - start_stage (str or None): Overrides ``START_STAGE``

        OUTPUTS:
        - plan (StagePlan): The plan
        '''
        sec = config["pipeline"]
        reserved = {"start_stage", "start_dir", "clobber"}
        flags = {k: sec.getboolean(k) for k in sec if k not in reserved}
        stems = {k: v.strip() for k, v in config["stage_dirs"].items()} if config.has_section("stage_dirs") else {}
        stems = {k: v for k, v in stems.items() if k in STAGES}
        return cls(flags, config["data_dirs"]["DIR_WRITE"],
                   start_stage=(start_stage or sec.get("START_STAGE", STAGES[0])).strip(),
                   stems=stems,
                   start_dir=sec.get("START_DIR", "", vars=dict(config["data_dirs"])).strip() or None,
                   clobber=sec.getboolean("CLOBBER", fallback=False))

    def default_dir(self, stage):
        '''
        ``DIR_WRITE/<NN>_<stem>/`` of a stage (ignoring ``START_DIR``).

        INPUTS:
        - stage (str): Stage name

        OUTPUTS:
        - path (str): Directory (with trailing slash)
        '''
        return os.path.join(self.dir_write, f"{STAGES.index(stage):02d}_{self.stems[stage]}", "")

    def product_dir(self, stage):
        '''
        Where the products of ``stage`` are (read by later stages, written by ``stage``).

        INPUTS:
        - stage (str): Stage name

        OUTPUTS:
        - path (str): ``START_DIR`` if it replaces this stage's products, else ``default_dir``
        '''
        if stage == self.start_dir_stage:
            return os.path.join(self.start_dir, "")
        return self.default_dir(stage)

    def clobber_dirs(self):
        '''
        The output directories of the stages that run (what ``CLOBBER`` deletes).

        INPUTS:
        - None

        OUTPUTS:
        - dirs (list of str): Directories; raises ValueError if one is outside ``DIR_WRITE``
          or is ``START_DIR``
        '''
        dirs = [self.default_dir(s) for s in self.to_run]
        root = os.path.realpath(self.dir_write)
        for d in dirs:
            real = os.path.realpath(d)
            if real == root or os.path.commonpath([real, root]) != root:
                raise ValueError(f"refusing to clobber {d}: not inside DIR_WRITE ({self.dir_write})")
            if self.start_dir and real == os.path.realpath(self.start_dir):
                raise ValueError(f"refusing to clobber {d}: it is START_DIR")
        return dirs

    def describe(self):
        '''
        A table of the enabled stages, whether they run, and their product directories.

        INPUTS:
        - None

        OUTPUTS:
        - text (str): Multi-line table
        '''
        w = max(len(s) for s in STAGES) + 2
        lines = [f"{'stage':<{w}}{'run':<6}products"]
        for s in self.enabled_stages:
            lines.append(f"{s:<{w}}{'yes' if s in self.to_run else 'done':<6}{self.product_dir(s)}")
        if self.clobber:
            lines.append("CLOBBER = True: the directories of the 'yes' stages are deleted first")
        return "\n".join(lines)
