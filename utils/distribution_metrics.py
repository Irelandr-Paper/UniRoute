"""Count-based histogram evaluation for road trajectories."""
import numpy as np
from scipy.spatial.distance import jensenshannon


def histogram_js_distance(gen, gt, bins=100):
    """JS distance (natural-log base) between histogram probability masses.

    For nonconstant ground truth, `bins` counts equally spaced edges from
    its minimum to its maximum. The last interior bin includes the maximum.
    Two additional bins count values below and above this range. For constant
    ground truth, the three bins count values below, equal to and above it.
    """
    gen = np.asarray(gen, dtype=np.float64).ravel()
    gt = np.asarray(gt, dtype=np.float64).ravel()
    if gen.size == 0 or gt.size == 0:
        raise ValueError("JS distance requires nonempty generated and ground-truth samples.")
    if not np.isfinite(gen).all() or not np.isfinite(gt).all():
        raise ValueError("JS distance requires finite samples.")
    if not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2 (number of GT-defined edges).")

    lower, upper = gt.min(), gt.max()
    edges = np.linspace(lower, upper, bins) if lower != upper else None

    def probability_mass(values):
        below = np.count_nonzero(values < lower)
        above = np.count_nonzero(values > upper)
        if edges is None:
            interior = np.array([np.count_nonzero(values == lower)])
        else:
            in_range = values[(values >= lower) & (values <= upper)]
            interior, _ = np.histogram(in_range, bins=edges, density=False)
        counts = np.concatenate(([below], interior, [above])).astype(np.float64)
        return counts / counts.sum()

    # SciPy handles zero-probability bins; no pseudocounts are needed.
    return float(jensenshannon(probability_mass(gen), probability_mass(gt)))
