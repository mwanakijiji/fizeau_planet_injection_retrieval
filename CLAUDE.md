# CLAUDE.md

## Read-only reference directories

These directories are **read-only references**:

- `/home/eckhart/Documents/git.repos/lbti_altair_fizeau`
- `/home/eckhart/Documents/git.repos/procyon_fizeau`
- `/home/eckhart/Documents/git.repos/ab_aur`

For each of them:

- Read, search, and quote code from them freely to understand existing methods (e.g. the LBTI/LMIRCam Altair and Procyon Fizeau pipelines, PCA basis construction, fake-planet injection, PynPoint usage).
- **Never** modify, create, delete, move, or rename anything inside them. This includes edits, writes, `git` operations (commit, checkout, stash, reset, etc.), and running scripts or notebooks that write outputs into them.
- When code from them is needed here, copy or adapt it into this repository (`fizeau_planet_injection_retrieval`) instead of changing them in place.

## Environment and tests

- Use the conda env `procyon`: `~/miniconda3/envs/procyon/bin/python`.
- Tests: `~/miniconda3/envs/procyon/bin/python -m pytest tests/` (synthetic data only, a few seconds).
- Process pools use `fork` with BLAS threads limited (`threadpoolctl`); without that limit, forked workers deadlock.
