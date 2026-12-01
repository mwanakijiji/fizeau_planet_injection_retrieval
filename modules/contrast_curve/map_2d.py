"""
2D contrast map (STUB): the retrievable contrast, i.e. the amplitude at which an injected planet
reaches S/N = SN_TARGET, at every injection position, shown as a color map on the sky.

Not implemented yet. The ``contrast_map_2d`` stage (``modules/pipeline.py``) reads the sweep
results and logs that no map is made.
"""


def plot_contrast_map_2d(results, path, x_unit="asec", sn_target=5., title=None):
    '''
    STUB. Plot the contrast at S/N = ``sn_target`` of every position where the sweep converged,
    as a 2D color map (North up, East left).

    INPUTS:
    - results (DataFrame): ``amplitude_sweep_results.csv`` (``x_sky_pix``, ``y_sky_pix``,
      ``rad_pix``, ``angle_deg``, ``status``, ``ampl_final``)
    - path (str): Output file (format from the extension)
    - x_unit (str): Unit of the sky offsets: ``asec``, ``lambda_over_D`` or ``pix``
    - sn_target (float): Target S/N (for the labels)
    - title (str or None): Plot title

    OUTPUTS:
    - None (writes ``path``)
    '''
    raise NotImplementedError("plot_contrast_map_2d is a stub")
