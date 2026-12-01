"""Fake-planet injection-and-retrieval entrypoint.

Runs the stages of modules/pipeline.py (host_basis, host_fit, amplitude_sweep,
contrast_curve_1d, contrast_map_2d, fixed_amplitude_check) for one dataset. The dataset is described by
scripts/config_files/datasets/<name>.ini (the complete config of the run) and its blocks CSV.

Which stages run is set in the ``[pipeline]`` section of the dataset .ini (True/False per
stage, START_STAGE, START_DIR, CLOBBER). See modules/pipeline_plan.py. --start-stage
overrides START_STAGE.

Examples:
    # the stages enabled in the config, from START_STAGE on
    python scripts/run_injection_retrieval.py --dataset procyon_240131

    # only the amplitude sweep (and what follows), reusing the host basis and fit of an earlier run
    python scripts/run_injection_retrieval.py --dataset procyon_240131 --start-stage amplitude_sweep

    # a quick run on a subset of the science frames (overrides [frames] SCIENCE_SUBSET)
    python scripts/run_injection_retrieval.py --dataset procyon_240131 --frames 501-1500

    # list the stages and their directories without running anything
    python scripts/run_injection_retrieval.py --dataset procyon_240131 --dry-run
"""
import argparse
import datetime
import logging
import multiprocessing
import os
import sys
from pathlib import Path

# Allow running as ``python scripts/run_injection_retrieval.py`` from the repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _limit_blas_threads(ncpu):
    '''
    Give each of the ``ncpu`` workers an equal share of the cores for BLAS (numpy/scipy).
    Must run before numpy is imported.

    INPUTS:
    - ncpu (int): Number of worker processes

    OUTPUTS:
    - None
    '''
    n = str(max(1, multiprocessing.cpu_count() // ncpu))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, n)


def main():
    '''
    Parse the command line and run the enabled stages for one dataset.

    INPUTS:
    - None (command-line arguments; see the module docstring)

    OUTPUTS:
    - None
    '''
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1])
    parser.add_argument("--dataset", required=True,
                        help="dataset name in scripts/config_files/datasets/ (e.g. procyon_240131) or path to its .ini")
    parser.add_argument("--start-stage", default=None,
                        help="first stage to run (overrides [pipeline] START_STAGE)")
    parser.add_argument("--frames", default=None,
                        help="science frame ranges, e.g. 501-1500,11501-11600 (overrides [frames] SCIENCE_SUBSET)")
    parser.add_argument("--ncpu", type=int, default=None,
                        help="worker processes (overrides [run] N_PROCESSES)")
    parser.add_argument("--dry-run", action="store_true", help="print the stage plan and exit")
    args = parser.parse_args()

    # the worker count must be known before numpy is imported (BLAS thread limits)
    from modules.shared.dataset import load_dataset_config
    config = load_dataset_config(args.dataset)
    ncpu = args.ncpu if args.ncpu is not None else config.getint("run", "N_PROCESSES", fallback=1)
    ncpu = max(1, min(ncpu, multiprocessing.cpu_count()))
    _limit_blas_threads(ncpu)

    from modules.pipeline import InjectionRetrievalPipeline

    handlers = [logging.StreamHandler(sys.stdout)]
    log_file = None
    if not args.dry_run:
        log_dir = Path(config["data_dirs"]["DIR_WRITE"]) / "logs"
        os.makedirs(log_dir, exist_ok=True)
        log_file = log_dir / f"injection_retrieval_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", handlers=handlers)

    pipeline = InjectionRetrievalPipeline(config, start_stage=args.start_stage, science_subset=args.frames,
                                          n_proc=ncpu)
    if args.dry_run:
        print(pipeline.plan.describe())
        print(f"\n{len(pipeline.settings.positions)} injection positions:")
        print(pipeline.settings.positions.to_string(index=False))
        return
    logging.info("Dataset %s (%s); %d processes", config["dataset"]["NAME"], config["dataset"]["INI_PATH"], ncpu)
    pipeline.run()
    logging.info("Done; log in %s", log_file)


# entry point
if __name__ == '__main__':
    main()
