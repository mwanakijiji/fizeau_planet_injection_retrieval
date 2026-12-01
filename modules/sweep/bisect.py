"""
Search for the companion amplitude (contrast) at which the retrieved S/N reaches a target.

Replaces the step-down search of ``lbti_altair_fizeau/modules/injection_ADI.py`` (which had no
stopping rule and could go negative) with a bracketing + bisection in log10(amplitude):

1. Evaluate S/N at ``a0``. Multiply (S/N below target) or divide (above) by ``factor`` until
   the target is bracketed, staying within ``[a_min, a_max]``.
2. Bisect in log10(amplitude) (geometric mean of the bracket) until
   ``|S/N - target| <= tol`` (``converged``), ``max_trials`` amplitudes have been tried (``max_trials``),
   or the bracket is narrower than ``precision_dex`` dex (``bracket_collapsed``).

Other end states: ``no_bracket_high`` (S/N still below target at ``a_max``), ``no_bracket_low``
(still above at ``a_min``), ``snr_nan`` (an evaluation gave NaN S/N, so the direction is unknown).

The amplitude is always positive. ``ampl_final`` is the converged amplitude, or, if the target
is bracketed but not converged, the log-linear interpolation of the bracket to the target.
"""

import numpy as np


def log_bisect(evaluate, a0, target, tol=0.1, factor=10., max_trials=30, a_min=1e-9, a_max=1.,
               precision_dex=1e-3):
    '''
    Find the amplitude where ``evaluate(a)['s2n']`` reaches ``target`` (S/N assumed to increase
    with amplitude).

    INPUTS:
    - evaluate (callable): ``evaluate(ampl) -> dict`` with at least ``s2n``
    - a0 (float): Starting amplitude (> 0)
    - target (float): Target S/N
    - tol (float): Convergence tolerance on S/N
    - factor (float): Bracketing step (> 1)
    - max_trials (int): Maximum number of trial amplitudes
    - a_min, a_max (float): Amplitude limits (> 0)
    - precision_dex (float): Stop when the bracket log10(hi/lo) is narrower than this

    OUTPUTS:
    - history (list of dict): One entry per trial amplitude: ``trial``, ``ampl`` and the keys
      returned by ``evaluate``
    - result (dict): ``status``, ``ampl_final``, ``s2n_final``, ``ampl_lo``, ``ampl_hi``,
      ``s2n_lo``, ``s2n_hi``, ``n_eval``
    '''
    if not (a0 > 0 and a_min > 0 and a_max > a_min and factor > 1):
        raise ValueError("Need a0 > 0, 0 < a_min < a_max and factor > 1")
    a0 = float(np.clip(a0, a_min, a_max))
    history = []
    lo = hi = None  # (ampl, s2n) with s2n < target, >= target

    def run(a):
        res = dict(evaluate(a))
        res["ampl"] = a
        res["trial"] = len(history)
        history.append(res)
        return res["s2n"]

    def finish(status, a=np.nan, s=np.nan):
        if status != "converged" and lo is not None and hi is not None:
            la, ha = np.log10(lo[0]), np.log10(hi[0])
            frac = (target - lo[1]) / (hi[1] - lo[1]) if hi[1] != lo[1] else 0.5
            a = 10 ** (la + np.clip(frac, 0, 1) * (ha - la))
        return history, {"status": status, "ampl_final": a, "s2n_final": s,
                         "ampl_lo": lo[0] if lo else np.nan, "ampl_hi": hi[0] if hi else np.nan,
                         "s2n_lo": lo[1] if lo else np.nan, "s2n_hi": hi[1] if hi else np.nan,
                         "n_eval": len(history)}

    a = a0
    while True:
        s = run(a)
        if not np.isfinite(s):
            return finish("snr_nan")
        if abs(s - target) <= tol:
            return finish("converged", a, s)
        if s < target:
            lo = (a, s)
        else:
            hi = (a, s)
        if lo is not None and hi is not None:
            break
        if len(history) >= max_trials:
            return finish("max_trials")
        if hi is None:
            if a >= a_max:
                return finish("no_bracket_high")
            a = min(a * factor, a_max)
        else:
            if a <= a_min:
                return finish("no_bracket_low")
            a = max(a / factor, a_min)

    while len(history) < max_trials:
        if np.log10(hi[0] / lo[0]) < precision_dex:
            return finish("bracket_collapsed")
        a = float(np.sqrt(lo[0] * hi[0]))
        s = run(a)
        if not np.isfinite(s):
            return finish("snr_nan")
        if abs(s - target) <= tol:
            return finish("converged", a, s)
        if s < target:
            lo = (a, s)
        else:
            hi = (a, s)
    return finish("max_trials")
