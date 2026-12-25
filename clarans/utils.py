from __future__ import annotations

import threading
import warnings
from typing import TYPE_CHECKING, Any, Callable, Sequence
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import issparse
from sklearn.metrics import DistanceMetric, pairwise_distances

if TYPE_CHECKING:
    from scipy.sparse import spmatrix

try:
    from . import _core

    HAS_CYTHON = _core is not None
except ImportError:
    _core = None  # type: ignore[assignment]
    HAS_CYTHON = False

_cython_warning_issued = False
_cython_warning_lock = threading.Lock()


class EfficiencyWarning(UserWarning):
    """Warning issued when falling back to pure Python/NumPy implementation."""


def _warn_cython_unavailable() -> None:
    """Issue an EfficiencyWarning once per session if Cython core is missing."""
    global _cython_warning_issued
    if not HAS_CYTHON and not _cython_warning_issued:
        with _cython_warning_lock:
            if not _cython_warning_issued:
                _cython_warning_issued = True
                warnings.warn(
                    "Compiled Cython extensions (_core) are not available; falling back to "
                    "pure Python/NumPy implementation. Performance will be significantly slower. "
                    "To enable C-extension acceleration, install a pre-built wheel, build from "
                    "source with `pip install .`, or use `pip install --no-build-isolation -e .` "
                    "after installing meson-python, ninja, cython, and numpy.",
                    EfficiencyWarning,
                    stacklevel=3,
                )


__all__ = [
    "calculate_cost",
    "check_medoids",
    "EfficiencyWarning",
    "HAS_CYTHON",
]

_SCIPY_METRIC_MAP = {
    "manhattan": "cityblock",
    "l1": "cityblock",
    "l2": "euclidean",
    "infinity": "chebyshev",
    "sokalmichener": "matching",
    "p": "minkowski",
}


def _pairwise_fast(
    X: Any,
    Y: Any = None,
    metric: str | Callable = "euclidean",
    metric_params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Unified 3-tier distance dispatcher: cdist -> DistanceMetric -> pairwise_distances."""
    params = metric_params if metric_params is not None else {}
    Y_eff = X if Y is None else Y
    if not issparse(X) and not issparse(Y_eff) and isinstance(metric, str):
        mapped = _map_scipy_metric(metric)
        try:
            return cdist(X, Y_eff, metric=mapped, **params)
        except Exception:
            pass
    if not issparse(X) or isinstance(metric, str):
        try:
            dm = DistanceMetric.get_metric(metric, **params)
            return dm.pairwise(X) if Y is None else dm.pairwise(X, Y_eff)
        except Exception:
            pass
    return pairwise_distances(X, Y, metric=metric, **params)


def _to_dense(arr: Any) -> np.ndarray:
    """Convert an array or sparse matrix to a dense NumPy array."""
    return arr.toarray() if hasattr(arr, "toarray") else np.asarray(arr)


def _nan_safe_argmin(D: np.ndarray) -> np.ndarray:
    """Return column index of minimum distance per row, treating NaNs as +inf."""
    if np.issubdtype(D.dtype, np.floating) and np.isnan(D).any():
        return np.argmin(np.where(np.isnan(D), np.inf, D), axis=1)
    return np.argmin(D, axis=1)


def _nan_safe_min(D: np.ndarray) -> np.ndarray:
    """Return minimum distance per row, treating NaNs as +inf."""
    if np.issubdtype(D.dtype, np.floating) and np.isnan(D).any():
        return np.min(np.where(np.isnan(D), np.inf, D), axis=1)
    return np.min(D, axis=1)


def _is_valid_int(val: Any, min_val: int | None = 1, allow_bool: bool = False) -> bool:
    """Check if value is a valid integer >= min_val and optionally allow booleans."""
    if isinstance(val, (bool, np.bool_)):
        return bool(allow_bool and (min_val is None or val >= min_val))
    return bool(isinstance(val, (int, np.integer)) and (min_val is None or val >= min_val))


def _map_scipy_metric(metric: str | Callable) -> str | Callable:
    """Map metric name to SciPy cdist compatible metric identifier."""
    return _SCIPY_METRIC_MAP.get(metric, metric) if isinstance(metric, str) else metric


def check_medoids(
    medoid_indices: Sequence[int] | np.ndarray,
    n_samples: int | None = None,
) -> np.ndarray:
    """Validate and convert medoid indices to a 1D NumPy array of integers.

    Parameters
    ----------
    medoid_indices : array-like of shape (n_clusters,)
        Indices representing medoid observations.

    n_samples : int, optional
        Total number of samples in the dataset. If provided, ensures that all
        medoid indices satisfy 0 <= idx < n_samples.


    Returns
    -------
    medoids_arr : np.ndarray of shape (n_clusters,) and dtype np.intp
        Validated 1D array of unique medoid indices.

    Raises
    ------
    ValueError
        If `medoid_indices` is empty, contains duplicate indices, has invalid dimensions,
        contains negative indices, or has indices outside the valid range [0, n_samples - 1].
    TypeError
        If `medoid_indices` contains non-integer elements.

    Examples
    --------
    >>> from clarans import check_medoids
    >>> check_medoids([0, 2, 4], n_samples=6).tolist()
    [0, 2, 4]
    """
    if medoid_indices is None:
        raise ValueError("medoid_indices cannot be empty.")

    arr = np.asarray(medoid_indices)

    if arr.ndim != 1:
        raise ValueError(f"medoid_indices must be 1-dimensional, got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError("medoid_indices cannot be empty.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"medoid_indices must contain integers, got dtype {arr.dtype}")

    arr = arr.astype(np.intp, copy=False)
    if len(np.unique(arr)) != len(arr):
        raise ValueError("medoid_indices must not contain duplicate elements.")
    if np.any(arr < 0):
        raise ValueError(f"All medoid indices must be non-negative (>= 0), got min={arr.min()}.")
    if n_samples is not None and np.any(arr >= n_samples):
        raise ValueError(
            f"All medoid indices must be within [0, {n_samples - 1}], "
            f"got min={arr.min()}, max={arr.max()}."
        )

    return arr


def calculate_cost(
    X: np.ndarray | spmatrix,
    medoid_indices: Sequence[int] | np.ndarray,
    metric: str | Callable = "euclidean",
    metric_params: dict | None = None,
) -> float:
    """Calculate the total cost (sum of distances) for a given set of medoids.

    Parameters
    ----------
    X : {array-like, sparse matrix} of shape (n_samples, n_features)
        or shape (n_samples, n_samples) if metric='precomputed'.
        The input samples.

    medoid_indices : array-like of shape (n_clusters,)
        Indices of the medoids in the dataset X.

    metric : str or callable, default='euclidean'
        The metric to use when calculating distance between instances.

    metric_params : dict, default=None
        Additional keyword arguments for the metric function.

    Returns
    -------
    cost : float
        The total sum of distances from each point to its nearest medoid.

    Examples
    --------
    >>> import numpy as np
    >>> from clarans import calculate_cost
    >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
    >>> calculate_cost(X, [0, 2])
    2.0
    """
    medoid_indices = check_medoids(medoid_indices, n_samples=X.shape[0])

    if metric == "precomputed":
        dist_sub = _to_dense(X[:, medoid_indices])
        return float(np.sum(_nan_safe_min(dist_sub), dtype=np.float64))

    medoids = X[medoid_indices]
    D = _pairwise_fast(X, medoids, metric=metric, metric_params=metric_params)
    return float(np.sum(_nan_safe_min(D), dtype=np.float64))


def _nonfinite_swap_components(
    near_dist: np.ndarray,
    second_dist: np.ndarray,
    d_xc: np.ndarray,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Compute exact (inf_delta, finite_delta) terms when deltas contain inf or NaN."""
    d1 = np.where(np.isnan(near_dist), np.inf, near_dist)
    d2 = np.where(np.isnan(second_dist), np.inf, second_dist)
    dc = np.where(np.isnan(d_xc), np.inf, d_xc)

    closer = dc < d1
    d1_inf = np.isinf(d1)

    base_inf = -int(np.count_nonzero(closer & d1_inf))
    with np.errstate(invalid="ignore"):
        fin_closer = np.where(closer, np.where(d1_inf, dc, dc - d1), 0.0)
    base_fin = float(np.sum(fin_closer, dtype=np.float64))

    stay = ~closer
    new_d = np.minimum(dc, d2)
    new_inf = np.isinf(new_d)
    inf_w = np.where(
        stay & d1_inf & ~new_inf,
        -1,
        np.where(stay & ~d1_inf & new_inf, 1, 0),
    )
    with np.errstate(invalid="ignore"):
        fin_w = np.where(
            stay,
            np.where(
                d1_inf & ~new_inf,
                new_d,
                np.where(
                    ~d1_inf & new_inf,
                    -d1,
                    np.where(d1_inf & new_inf, 0.0, new_d - d1),
                ),
            ),
            0.0,
        )
    return base_inf, base_fin, inf_w, fin_w
