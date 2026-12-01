"""
1D contrast curve: the contrast at which an injected planet reaches S/N = SN_TARGET, as a
function of radius, from the per-position results of the sweep (``amplitude_sweep_results.csv``).

Only positions where the sweep converged (``status == 'converged'``, i.e.
``|S/N - SN_TARGET| <= SN_TOL``) are used. Positions are grouped by radius (``rad_pix``,
rounded to ``RAD_DECIMALS``), and the contrasts at each radius are combined over angle by
median, mean, or ``worst`` (the highest contrast, i.e. the least sensitive angle).
"""

import numpy as np
import pandas as pd

COMBINERS = {"median": np.median, "mean": np.mean, "worst": np.max}
X_UNITS = {"asec": ("rad_asec", "Radius (arcsec)"),
           "lambda_over_D": ("rad_lod", r"Radius ($\lambda/D$)"),
           "pix": ("rad_pix", "Radius (pix)")}


def reached_target(results):
    '''
    Which sweep positions reached the target S/N.

    INPUTS:
    - results (DataFrame): ``amplitude_sweep_results.csv`` (``status``, ``ampl_final``)

    OUTPUTS:
    - reached (numpy array): bool, one per row
    '''
    ampl = results["ampl_final"].to_numpy(float)
    return ((results["status"] == "converged").to_numpy() & np.isfinite(ampl) & (ampl > 0))


def delta_mag(contrast):
    '''
    Contrast (planet / host flux) in magnitudes.

    INPUTS:
    - contrast (float or array)

    OUTPUTS:
    - dmag (float or array): -2.5 log10(contrast); NaN where contrast <= 0 or NaN
    '''
    c = np.asarray(contrast, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, -2.5 * np.log10(np.where(c > 0, c, 1.)), np.nan)


def contrast_curve_1d(results, combine="median", rad_decimals=3):
    '''
    Combine the sweep results at each radius into a 1D contrast curve.

    INPUTS:
    - results (DataFrame): ``amplitude_sweep_results.csv`` (``rad_pix``, ``rad_asec``, ``rad_lod``,
      ``status``, ``ampl_final``)
    - combine (str): ``median``, ``mean`` or ``worst`` (highest contrast over angle)
    - rad_decimals (int): ``rad_pix`` is rounded to this many decimals to group positions

    OUTPUTS:
    - curve (DataFrame): One row per radius, sorted by radius: ``rad_pix``, ``rad_asec``,
      ``rad_lod``, ``n_positions``, ``n_reached`` (positions that reached the target S/N),
      ``contrast`` (combined; NaN if no position reached it), ``contrast_min``,
      ``contrast_max``, ``delta_mag``
    '''
    if combine not in COMBINERS:
        raise ValueError(f"combine must be one of {sorted(COMBINERS)}, not {combine!r}")
    df = results.assign(_reached=reached_target(results), _rad=results["rad_pix"].round(rad_decimals))
    rows = []
    for _, g in df.groupby("_rad", sort=True):
        ok = g.loc[g["_reached"], "ampl_final"].to_numpy(float)
        rows.append({"rad_pix": g["rad_pix"].mean(), "rad_asec": g["rad_asec"].mean(),
                     "rad_lod": g["rad_lod"].mean(), "n_positions": len(g), "n_reached": ok.size,
                     "contrast": COMBINERS[combine](ok) if ok.size else np.nan,
                     "contrast_min": ok.min() if ok.size else np.nan,
                     "contrast_max": ok.max() if ok.size else np.nan})
    curve = pd.DataFrame(rows, columns=["rad_pix", "rad_asec", "rad_lod", "n_positions", "n_reached",
                                        "contrast", "contrast_min", "contrast_max"])
    curve["delta_mag"] = delta_mag(curve["contrast"])
    return curve


def plot_contrast_curve_1d(curve, results, path, x_unit="asec", sn_target=5., combine="median", title=None,
                           dark_fringes=None, dark_rings=None):
    '''
    Plot the 1D contrast curve: the combined contrast per radius (line), and the contrast of
    every position that reached the target S/N (points). Contrast on a log axis on the left,
    the same values in magnitudes on the right. Optional vertical dashed lines mark the dark
    Fizeau fringes and the dark Airy rings (those inside the plotted radius range).

    INPUTS:
    - curve (DataFrame): Output of ``contrast_curve_1d``
    - results (DataFrame): ``amplitude_sweep_results.csv``
    - path (str): Output file (format from the extension)
    - x_unit (str): ``asec``, ``lambda_over_D`` or ``pix``
    - sn_target (float): Target S/N (for the labels)
    - combine (str): How the curve was combined (for the legend)
    - title (str or None): Plot title
    - dark_fringes (array or None): Distances of the dark Fizeau fringes along the baseline, in
      ``x_unit`` (``geometry.fizeau_dark_fringe_radii``)
    - dark_rings (array or None): Radii of the dark Airy rings of one aperture, in ``x_unit``
      (``geometry.airy_dark_ring_radii``)

    OUTPUTS:
    - None (writes ``path``)
    '''
    from matplotlib.figure import Figure  # no pyplot: no GUI backend needed
    from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

    if x_unit not in X_UNITS:
        raise ValueError(f"x_unit must be one of {sorted(X_UNITS)}, not {x_unit!r}")
    col, xlabel = X_UNITS[x_unit]
    pts = results[reached_target(results)]
    good = curve[np.isfinite(curve["contrast"])]

    fig = Figure(figsize=(6.4, 4.4), layout="constrained")
    ax = fig.add_subplot()
    ax.scatter(pts[col], pts["ampl_final"], s=16, color="0.6", linewidths=0, zorder=2,
               label="individual positions")
    ax.plot(good[col], good["contrast"], "-o", color="#2a5db0", lw=2, ms=5, zorder=3,
            label=f"{combine} over angle")
    missing = curve[curve["n_reached"] < curve["n_positions"]]
    for _, r in missing.iterrows():
        ax.annotate(f"{int(r['n_reached'])}/{int(r['n_positions'])}", (r[col], 0), xycoords=("data", "axes fraction"),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, color="0.35")
    ax.set_yscale("log")
    xs = np.concatenate([pts[col].to_numpy(float), good[col].to_numpy(float)])
    if xs.size:
        lo, hi = np.nanmin(xs), np.nanmax(xs)
        pad = 0.05 * (hi - lo) if hi > lo else 0.1 * max(hi, 1e-3)
        ax.set_xlim(lo - pad, hi + pad)
    x0, x1 = ax.get_xlim()
    for radii, style, label in ((dark_fringes, dict(color="#c2571a", ls=(0, (2, 2)), lw=0.9),
                                 "dark Fizeau fringes (along baseline)"),
                                (dark_rings, dict(color="#6b3fa0", ls=(0, (6, 3)), lw=1.1),
                                 "dark Airy rings (one aperture)")):
        inside = [r for r in np.atleast_1d(radii if radii is not None else []) if x0 <= r <= x1]
        for k, r in enumerate(inside):
            ax.axvline(r, zorder=1, alpha=0.8, label=label if k == 0 else None, **style)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Contrast at S/N = {sn_target:g}")
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    sec = ax.secondary_yaxis("right", functions=(lambda c: -2.5 * np.log10(np.clip(c, 1e-300, None)),
                                                 lambda m: 10 ** (-0.4 * m)))
    sec.set_ylabel(r"$\Delta$mag")
    sec.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    sec.yaxis.set_major_formatter(ScalarFormatter())
    sec.yaxis.set_minor_locator(NullLocator())
    if len(missing):
        ax.plot([], [], " ", label=f"n/m: positions at that radius reaching S/N = {sn_target:g}")
    if len(good) or len(pts):
        leg = ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", edgecolor="none",
                        framealpha=0.92)
        leg.set_zorder(5)
    if title:
        ax.set_title(title, fontsize=10)
    fig.savefig(path, dpi=150)
