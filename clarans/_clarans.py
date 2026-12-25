from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from numpy.typing import ArrayLike
from joblib import Parallel, delayed, effective_n_jobs
from scipy.spatial.distance import cdist
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.metrics import DistanceMetric, pairwise_distances
from sklearn.metrics.pairwise import distance_metrics
from sklearn.utils.validation import check_array, check_is_fitted, check_random_state

try:
    from sklearn.utils.validation import validate_data
except ImportError:
    validate_data = None

from ._initialization import (
    initialize_build,
    initialize_from_array,
    initialize_heuristic,
    initialize_k_medoids_plus_plus,
)
from .utils import (
    _SCIPY_METRIC_MAP,
    _core,
    _is_valid_int,
    _map_scipy_metric,
    _nan_safe_argmin,
    _nan_safe_min,
    _nonfinite_swap_components,
    _pairwise_fast,
    _to_dense,
    _warn_cython_unavailable,
    calculate_cost,
)

_EXCLUDED_METRICS = {"kulczynski1", "wminkowski"}

_VALID_INIT_METHODS = ("build", "heuristic", "k-medoids++", "random")

_SCIPY_METRICS = frozenset(
    {
        "braycurtis",
        "canberra",
        "chebyshev",
        "correlation",
        "dice",
        "hamming",
        "jaccard",
        "jensenshannon",
        "mahalanobis",
        "matching",
        "minkowski",
        "rogerstanimoto",
        "russellrao",
        "seuclidean",
        "sokalsneath",
        "sqeuclidean",
        "yule",
    }
)

_ALL_VALID_METRICS = frozenset(
    (
        set(distance_metrics().keys())
        | _SCIPY_METRICS
        | {"precomputed"}
        | set(_SCIPY_METRIC_MAP.keys())
    )
    - _EXCLUDED_METRICS
)

if TYPE_CHECKING:
    from scipy.sparse import spmatrix


class CLARANS(ClusterMixin, TransformerMixin, BaseEstimator):
    """Clustering Large Applications based on RANdomized Search (CLARANS).

    CLARANS is an efficient k-medoids clustering algorithm that searches for
    optimal medoids by examining a randomized subset of neighboring medoid
    configurations on the graph G_{n, k}.

    Parameters
    ----------
    n_clusters : int, default=8
        The number of clusters to form (also the number of medoids to
        generate).

    num_local : int, default=2
        The number of local searches to perform.
        CLARANS runs the search process ``num_local`` times starting from
        different random nodes to reduce the chance of getting stuck in
        poor local minima. Increasing this improves solution quality but
        increases runtime.

    max_neighbors : int, str or None, default=None
        The maximum number of neighbors (random swaps) to examine during
        each step. If ``None`` (default), it defaults to ``max(250, 1.25% of k*(n-k))``
        as recommended in the original paper (Ng & Han, 2002). This adaptive
        default balances runtime and solution quality automatically without
        requiring manual tuning. Higher values make the algorithm behave more
        like PAM (checking more neighbors); lower values make it faster.
        The option ``'auto'`` is deprecated in version 0.4.1 and will be removed
        in version 0.5.0; use ``None`` instead.

        .. note::
            In CLARANS, each neighbor evaluation tests a single randomly chosen
            pair ``(medoid, candidate)``. Setting a very small integer (e.g.
            ``max_neighbors=40``) checks only a tiny fraction of the
            ``k * (n - k)`` search space, which often causes CLARANS to fail
            consecutive tests early and stop prematurely after only a few swaps.
            Contrast this with ``FastCLARANS``, where each candidate step checks
            all ``k`` medoids simultaneously via FastPAM1 delta caching.


    init : {'k-medoids++', 'random', 'heuristic', 'build', array-like}, default='k-medoids++'
        Strategy for selecting initial medoids (adapted from scikit-learn-extra):

        - ``'k-medoids++'``: Optimized probabilistic initialization (similar
          to k-means++) for faster convergence.
        - ``'random'``: Selects ``n_clusters`` random points. Fast but can
          result in poor starting points.
        - ``'heuristic'``: Selects points that are "central" to the data
          (minimizing distance to all others).
        - ``'build'``: The greedy initialization from the original PAM
          algorithm. High quality but slow (O(N^2)).
        - array-like: If an array is passed, it should be of shape
          ``(n_clusters, n_features)`` giving the initial centers, or
          ``(n_clusters,)`` of integer indices if ``metric='precomputed'``.

    metric : str or callable, default='euclidean'
        The distance metric to use. Supports all metrics from
        ``sklearn.metrics.pairwise_distances``, ``scipy.spatial.distance.cdist``,
        and ``sklearn.metrics.DistanceMetric`` (e.g., 'euclidean',
        'manhattan', 'cosine', 'chebyshev', 'precomputed') or a callable.

    metric_params : dict, default=None
        Additional keyword arguments for the metric function.

    random_state : int, RandomState instance or None, default=None
        Determines random number generation for medoid swaps and random
        initialization. Pass an int for reproducible output across multiple
        function calls.

    cost_evaluation : {'delta', 'brute_force'}, default='delta'
        Strategy for evaluating candidate neighbor medoid swaps:

        - ``'delta'``: Uses FastPAM1-style nearest and second-nearest distance
          tracking (d1, d2) to evaluate swaps in O(n*d) without recalculating
          the full clustering cost. Recommended for optimal performance.
        - ``'brute_force'``: Recalculates the total clustering cost from scratch
          in O(n*k*d) at each candidate swap, following the original classic
          CLARANS algorithm (Ng & Han, 2002).

    verbose : int, default=0
        Verbosity mode. Controls the level of progress messages printed during
        fitting:

        - ``0``: Silent (default).
        - ``1``: Prints progress for each local search iteration (start, completion,
          cost, elapsed time, swaps performed, and candidates evaluated).
        - ``>=2``: Additionally prints details on each successful medoid swap.

    n_jobs : int, default=None
        The number of parallel jobs to run across ``num_local`` local search
        restarts during ``fit``. ``None`` means 1 unless in a
        ``joblib.parallel_backend`` context. ``-1`` means using all
        processors.

    Attributes
    ----------
    cluster_centers_ : {ndarray, sparse matrix} of shape (n_clusters, n_features)
        Coordinates of cluster centers (medoids). Defined only when
        ``metric != 'precomputed'`` (precomputed distance matrices do not carry
        feature coordinates; use ``medoid_indices_`` instead).

    labels_ : ndarray of shape (n_samples,)
        Labels of each point indicating the nearest medoid.

    medoid_indices_ : ndarray of shape (n_clusters,)
        Indices of the medoids in the training set X.

    inertia_ : float
        Sum of distances of samples to their closest cluster center.

    max_neighbors_ : int
        Effective maximum number of non-improving neighbors examined per
        local search before concluding convergence.

    neighborhood_size_ : int
        Total number of neighbor transitions in the search graph G_{n, k},
        equal to ``n_clusters * (n_samples - n_clusters)``.

    n_iter_ : int
        Number of candidate graph edges (medoid, non-medoid pairs) evaluated
        during the best local search restart.

    n_swaps_ : int
        Number of successful medoid swaps performed during the best local search
        restart.

    n_features_in_ : int
        Number of features seen during :term:`fit`. For ``metric='precomputed'``,
        this equals the number of training samples (the column dimension of the
        distance matrix).

    Notes
    -----
    - Time complexity: In each local search, random candidate neighbor swaps
      are evaluated on the search graph G_{n,k}. The search terminates when
      ``max_neighbors`` consecutive non-improving swaps are tested. With S
      successful swaps and distance evaluation cost O(n * k * d), runtime per
      local search is bounded by O((S + max_neighbors) * n * k * d), repeated
      ``num_local`` times.
    - Memory complexity: Distances are computed on-the-fly, keeping memory
      usage at O(n) instead of O(n^2). Note that initialization methods
      such as ``'build'`` and ``'heuristic'`` compute full pairwise distance
      matrices and therefore have O(n^2) time and memory costs.
    - Compared with ``FastCLARANS``: This class implements the classic
      randomized search from Ng & Han (2002). For faster execution on larger
      datasets, consider ``FastCLARANS``, which tests swaps with all k medoids
      simultaneously using FastPAM1 delta calculations.

    References
    ----------
    * Ng, R. T., & Han, J. (2002). CLARANS: A method for clustering objects for
      spatial data mining. IEEE Transactions on Knowledge and Data Engineering,
      14(5), 1003-1016.
    * scikit-learn-extra contributors. KMedoids clustering implementation
      and initialization strategies ('k-medoids++', 'heuristic', 'build').
      https://scikit-learn-extra.readthedocs.io/en/stable/generated/sklearn_extra.cluster.KMedoids.html

    Examples
    --------
    >>> import numpy as np
    >>> from clarans import CLARANS
    >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
    >>> model = CLARANS(n_clusters=2, random_state=0).fit(X)
    >>> model.labels_.shape
    (4,)
    >>> len(model.medoid_indices_)
    2
    """

    cluster_centers_: Any

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        num_local: int = 2,
        max_neighbors: int | str | None = None,
        init: str | ArrayLike = "k-medoids++",
        metric: str | Any = "euclidean",
        metric_params: dict[str, Any] | None = None,
        random_state: int | np.random.RandomState | None = None,
        cost_evaluation: str = "delta",
        verbose: int = 0,
        n_jobs: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.num_local = num_local
        self.max_neighbors = max_neighbors
        self.init = init
        self.metric = metric
        self.metric_params = metric_params
        self.random_state = random_state
        self.cost_evaluation = cost_evaluation
        self.verbose = verbose
        self.n_jobs = n_jobs

    def _prepare_initial_medoids(
        self, X: np.ndarray | "spmatrix", random_state: np.random.RandomState
    ) -> np.ndarray | None:
        """Pre-compute initial medoids if the initialization strategy is deterministic.

        For deterministic strategies ('build', 'heuristic', or explicit array),
        computing initial medoids once before the ``num_local`` loop avoids costly
        O(N^2) recalculations across local search restarts.
        """
        is_deterministic = (
            isinstance(self.init, str) and self.init in ("build", "heuristic")
        ) or not isinstance(self.init, str)
        if is_deterministic:
            if self.num_local > 1:
                subject = (
                    f"The '{self.init}' initialization is deterministic"
                    if isinstance(self.init, str)
                    else "An explicit init array was provided"
                )
                warnings.warn(
                    f"{subject}, so all {self.num_local} local searches start from the "
                    f"exact same initial medoids. While randomized neighbor sampling still "
                    f"explores different search paths, consider 'random' or 'k-medoids++' for "
                    f"diverse starting points or num_local=1 to save computation.",
                    UserWarning,
                    stacklevel=2,
                )
            return self._initialize_medoids(X, random_state)
        return None

    def _initialize_medoids(
        self, X: np.ndarray | "spmatrix", random_state: np.random.RandomState
    ) -> np.ndarray:
        """Select initial medoid indices according to ``self.init``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The validated data matrix.

        random_state : RandomState
            The random state instance to use.

        Returns
        -------
        current_medoids_indices : ndarray of shape (n_clusters,)
            Indices of the initial medoids.
        """
        n_samples, n_features = X.shape

        if isinstance(self.init, str):
            if self.init == "random":
                return random_state.choice(n_samples, self.n_clusters, replace=False)
            elif self.init == "k-medoids++":
                return initialize_k_medoids_plus_plus(
                    X, self.n_clusters, random_state, self.metric, metric_params=self.metric_params
                )
            elif self.init == "heuristic":
                return initialize_heuristic(
                    X, self.n_clusters, self.metric, metric_params=self.metric_params
                )
            elif self.init == "build":
                return initialize_build(
                    X, self.n_clusters, self.metric, metric_params=self.metric_params
                )
            else:
                options_repr = "{" + ", ".join(repr(m) for m in _VALID_INIT_METHODS) + "}"
                raise ValueError(
                    f"Unknown init method: {self.init!r}. "
                    f"Expected one of {options_repr} or an array-like."
                )

        return initialize_from_array(
            self.init,
            X,
            random_state,
            self.n_clusters,
            metric=self.metric,
            metric_params=self.metric_params,
        )

    def __sklearn_tags__(self):
        """Declare estimator capabilities for scikit-learn's check_estimator.

        CLARANS can accept CSR/CSC sparse matrices as input.
        """
        if not hasattr(super(), "__sklearn_tags__"):
            return super().__sklearn_tags__()  # pragma: no cover
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.allow_nan = self.metric == "nan_euclidean"
        if self.metric == "precomputed":
            tags.input_tags.pairwise = True
        return tags

    def _more_tags(self):
        return {
            "pairwise": self.metric == "precomputed",
            "allow_nan": self.metric == "nan_euclidean",
        }

    def _init_search_budget(self, n_samples: int) -> None:
        """Initialize max_neighbors_ and neighborhood_size_ search budget."""
        if self.max_neighbors is None or self.max_neighbors == "auto":
            self.max_neighbors_ = max(
                250, int(0.0125 * self.n_clusters * (n_samples - self.n_clusters))
            )
        else:
            self.max_neighbors_ = int(self.max_neighbors)

        self.neighborhood_size_ = self.n_clusters * (n_samples - self.n_clusters)

    def _allocate_search_buffers(self, X: Any, n_samples: int) -> np.ndarray:
        """Pre-allocate reusable scratch buffers for neighbor evaluations."""
        buf_dtype = (
            np.float32
            if (self.metric == "precomputed" and getattr(X, "dtype", None) == np.float32)
            else np.float64
        )
        return np.empty(n_samples, dtype=buf_dtype)

    @staticmethod
    def _delta_tolerance(cost: float, dtype: Any = np.float64) -> float:
        """Calculate the negative tolerance threshold for improving swaps."""
        eps = float(np.finfo(dtype).eps) if np.issubdtype(dtype, np.floating) else 1e-16
        if not np.isfinite(cost):
            return -eps
        rel_tol = max(eps * 10.0, 1e-12)
        return -max(eps, rel_tol * abs(cost))

    @staticmethod
    def _update_candidate_pool(
        non_medoid_mask: np.ndarray,
        old_medoid: int,
        new_medoid: int,
    ) -> np.ndarray:
        """Update boolean non-medoid mask after a swap and return available candidate indices."""
        non_medoid_mask[old_medoid] = True
        non_medoid_mask[new_medoid] = False
        return np.flatnonzero(non_medoid_mask)

    def _can_use_cython(
        self,
        d_xc_buf: Any,
        near_idx_map: Any,
        near_dist: Any,
        second_dist: Any,
    ) -> bool:
        """Check if Cython fast kernels can be used for neighbor evaluation."""
        return (
            _core is not None
            and self.n_clusters > 1
            and isinstance(d_xc_buf, np.ndarray)
            and d_xc_buf.flags.c_contiguous
            and d_xc_buf.dtype in (np.float64, np.float32)
            and isinstance(near_dist, np.ndarray)
            and near_dist.flags.c_contiguous
            and isinstance(second_dist, np.ndarray)
            and second_dist.flags.c_contiguous
            and near_dist.dtype == d_xc_buf.dtype
            and isinstance(near_idx_map, np.ndarray)
            and near_idx_map.flags.c_contiguous
        )

    def fit(self, X: ArrayLike | "spmatrix", y: Any = None) -> "CLARANS":
        """
        Compute CLARANS clustering.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_samples, n_features)
            Training instances to cluster. Accepts CSR/CSC sparse matrices.

        y : Ignored, default=None
            Not used, present here for API consistency with scikit-learn
            pipelines and ClusterMixin.

        Returns
        -------
        self : CLARANS
            Fitted estimator. Attributes set on the estimator include
            ``medoid_indices_``, ``cluster_centers_``, and ``labels_``.

        Raises
        ------
        ValueError
            If ``n_clusters >= n_samples``, or if an explicit ``init`` array
            has an incompatible shape, or if not enough unique points exist
            to initialize the requested number of clusters.

        Notes
        -----
        - Time complexity: each local search evaluates up to ``max_neighbors``
          candidate swaps, and each cost evaluation is O(n * k) (distance
          to medoids), so the worst-case runtime is roughly
          O(num_local * max_neighbors * n * k).
        - Initialization methods such as ``'heuristic'`` and ``'build'``
          may compute the full pairwise distance matrix and therefore have
          O(n^2) time and memory costs.
        - Both ``CLARANS`` and ``FastCLARANS`` avoid storing full distance
          matrices, maintaining a strict O(n) memory footprint. ``FastCLARANS``
          evaluates swaps across all medoids simultaneously via FastPAM1,
          reducing distance computations by a factor of k.

        Examples
        --------
        >>> import numpy as np
        >>> from clarans import CLARANS
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
        >>> model = CLARANS(n_clusters=2, random_state=0)
        >>> _ = model.fit(X)
        >>> model.inertia_
        2.0
        """
        _warn_cython_unavailable()
        X, random_state, n_samples, n_features = self._validate_input_and_params(X)

        self._init_search_budget(n_samples)

        best_cost = np.inf
        best_medoids = None
        best_loc_idx = 0
        best_eval_count = 0
        best_swap_count = 0
        total_eval_count = 0
        total_swap_count = 0

        deterministic_medoids = self._prepare_initial_medoids(X, random_state)
        self._setup_distance_engine(X)
        try:
            if self.verbose:
                _name = self.__class__.__name__
                tot_nb = self.neighborhood_size_
                pct = (self.max_neighbors_ / tot_nb * 100) if tot_nb > 0 else 100.0
                print(
                    f"[{_name}] n={n_samples}, k={self.n_clusters}, "
                    f"metric={self.metric}, num_local={self.num_local}, "
                    f"max_neighbors={self.max_neighbors_}/{tot_nb} ({pct:.1f}%)"
                )
                if self.verbose < 2:
                    print(f"{'':>4}#  {'Cost':>14}  {'Swaps':>5}  {'Evals':>5}  {'Time(s)':>8}")

            start_fit_time = time.perf_counter()

            # Deterministic seed splitting ensures reproducible results regardless of parallelism
            seeds = random_state.randint(0, np.iinfo(np.int32).max, size=self.num_local)

            def _run_single_search_restart(
                loc_idx: int,
                seed: int,
                preallocated_buffer: np.ndarray | None = None,
            ) -> tuple[float, np.ndarray, int, int, float]:
                loc_start = time.perf_counter()
                worker_rng = np.random.RandomState(seed)
                d_xc_buf = (
                    preallocated_buffer
                    if preallocated_buffer is not None
                    else self._allocate_search_buffers(X, n_samples)
                )
                cost, medoids_idx, eval_cnt, swap_cnt = self._single_local_search(
                    X,
                    worker_rng,
                    deterministic_medoids,
                    d_xc_buf=d_xc_buf,
                    loc_idx=loc_idx + 1,
                )
                loc_time = time.perf_counter() - loc_start
                return cost, medoids_idx, eval_cnt, swap_cnt, loc_time

            n_jobs_eff = effective_n_jobs(self.n_jobs)
            if self.num_local == 1 or n_jobs_eff == 1:
                # Fast sequential path: allocate scratch buffer once and reuse across restarts
                d_xc_buf = self._allocate_search_buffers(X, n_samples)
                results = [
                    _run_single_search_restart(
                        loc_idx, seeds[loc_idx], preallocated_buffer=d_xc_buf
                    )
                    for loc_idx in range(self.num_local)
                ]
            else:
                # Parallel path: run restarts concurrently using lightweight threads
                results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                    delayed(_run_single_search_restart)(loc_idx, seeds[loc_idx])
                    for loc_idx in range(self.num_local)
                )

            for loc_idx, (
                current_cost,
                current_medoids_indices,
                eval_count,
                swap_count,
                loc_elapsed,
            ) in enumerate(results):
                total_eval_count += eval_count
                total_swap_count += swap_count

                tol = self._delta_tolerance(current_cost)
                if (
                    loc_idx == 0
                    or not np.isfinite(best_cost)
                    or (np.isfinite(current_cost) and current_cost < best_cost + tol)
                ):
                    best_cost = current_cost
                    best_medoids = current_medoids_indices.copy()
                    best_loc_idx = loc_idx
                    best_eval_count = eval_count
                    best_swap_count = swap_count

            if best_medoids is None or not np.isfinite(best_cost):
                raise ValueError(
                    f"Clustering failed: all local search iterations produced non-finite "
                    f"costs ({best_cost}). Check input data or distance metric."
                )

            self.n_iter_ = best_eval_count
            self.n_swaps_ = best_swap_count

            if self.verbose:
                for loc_idx, (
                    current_cost,
                    _,
                    eval_count,
                    swap_count,
                    loc_elapsed,
                ) in enumerate(results):
                    stop = (
                        "exhausted"
                        if (eval_count - swap_count) < self.max_neighbors_
                        else "converged"
                    )
                    star = "*" if loc_idx == best_loc_idx else " "
                    if self.verbose >= 2:
                        print(
                            f"    {loc_idx + 1:>2}  {current_cost:>14.5f}{star} "
                            f" swaps={swap_count}, evals={eval_count}, "
                            f"{loc_elapsed:.3f}s ({stop})"
                        )
                    else:
                        print(
                            f"    {loc_idx + 1:>1}  {current_cost:>14.5f}{star} "
                            f"{swap_count:>5}  {eval_count:>5}  "
                            f"{loc_elapsed:>7.3f}s  {stop}"
                        )

                total_elapsed = time.perf_counter() - start_fit_time
                print(
                    f"  Best: #{best_loc_idx + 1} | "
                    f"Totals: {total_swap_count} swaps, "
                    f"{total_eval_count} evals, {total_elapsed:.3f}s"
                )

            return self._finalize_fit(X, best_cost, best_medoids)
        finally:
            if hasattr(self, "_X_csc"):
                del self._X_csc

    def _sample_candidate(
        self,
        available_candidates: np.ndarray,
        random_state: np.random.RandomState,
    ) -> tuple[int, int | None]:
        """Sample a random neighbor edge (medoid_pos, candidate_idx) for CLARANS."""
        random_medoid_pos = int(random_state.randint(0, self.n_clusters))
        random_non_medoid_candidate = int(
            available_candidates[random_state.randint(0, len(available_candidates))]
        )
        return random_non_medoid_candidate, random_medoid_pos

    def _evaluate_candidate_swap(
        self,
        d_xc: np.ndarray,
        near_idx_map: np.ndarray | None,
        near_dist: np.ndarray | None,
        second_dist: np.ndarray | None,
        current_cost: float,
        can_use_cython: bool,
        n_samples: int,
        medoid_pos: int | None = None,
        delta_arr_buf: np.ndarray | None = None,
    ) -> tuple[int, float]:
        """Evaluate a candidate swap for classic CLARANS (single random edge)."""
        if can_use_cython and self.n_clusters > 1:
            assert (
                near_idx_map is not None
                and near_dist is not None
                and second_dist is not None
                and medoid_pos is not None
            )
            total_delta = float(
                _core.clarans_delta(
                    near_idx_map,
                    near_dist,
                    second_dist,
                    d_xc,
                    medoid_pos,
                    n_samples,
                )
            )
            return medoid_pos, total_delta
        if self.n_clusters == 1:
            assert medoid_pos is not None
            clean_d = np.where(np.isnan(d_xc), np.inf, d_xc) if np.isnan(d_xc).any() else d_xc
            candidate_cost = float(np.sum(clean_d))
            if not np.isfinite(current_cost) and np.isfinite(candidate_cost):
                return medoid_pos, -np.inf
            if not np.isfinite(current_cost) and not np.isfinite(candidate_cost):
                return medoid_pos, 0.0
            return medoid_pos, candidate_cost - current_cost

        assert (
            near_idx_map is not None
            and near_dist is not None
            and second_dist is not None
            and medoid_pos is not None
        )
        is_assigned_to_m = near_idx_map == medoid_pos
        with np.errstate(invalid="ignore"):
            delta_assigned = (
                np.fmin(second_dist[is_assigned_to_m], d_xc[is_assigned_to_m])
                - near_dist[is_assigned_to_m]
            )
            delta_others = np.fmin(
                0.0,
                d_xc[~is_assigned_to_m] - near_dist[~is_assigned_to_m],
            )
            total_delta = float(
                np.sum(delta_assigned, dtype=np.float64) + np.sum(delta_others, dtype=np.float64)
            )
        if not np.isfinite(total_delta):
            base_inf, base_fin, inf_w, fin_w = _nonfinite_swap_components(
                near_dist, second_dist, d_xc
            )
            tot_inf = base_inf + int(np.sum(inf_w[is_assigned_to_m]))
            if tot_inf < 0:
                total_delta = -np.inf
            elif tot_inf > 0:
                total_delta = np.inf
            else:
                total_delta = base_fin + float(np.sum(fin_w[is_assigned_to_m], dtype=np.float64))
        return medoid_pos, total_delta

    def _single_local_search(
        self,
        X: np.ndarray | "spmatrix",
        random_state: np.random.RandomState,
        deterministic_medoids: np.ndarray | None,
        d_xc_buf: np.ndarray | None = None,
        delta_arr_buf: np.ndarray | None = None,
        loc_idx: int = 1,
        **kwargs: Any,
    ) -> tuple[float, np.ndarray, int, int]:
        """Perform a single local search from initial medoids to a local optimum."""
        n_samples = X.shape[0]
        if deterministic_medoids is not None:
            current_medoids_indices = deterministic_medoids.copy()
        else:
            current_medoids_indices = self._initialize_medoids(X, random_state)
        current_medoids_indices.sort()

        if self.cost_evaluation == "delta":
            medoids_dist = self._compute_medoids_distances(X, current_medoids_indices)
            if not medoids_dist.flags.c_contiguous:
                medoids_dist = np.ascontiguousarray(medoids_dist)
            near_idx_map, near_dist, second_dist = self._compute_2min(medoids_dist)
            current_cost = float(np.sum(near_dist))
        else:
            medoids_dist = None
            current_cost = calculate_cost(
                X, current_medoids_indices, self.metric, metric_params=self.metric_params
            )
            near_idx_map = None
            near_dist = None
            second_dist = None

        if self.verbose >= 2:
            print(f"  Restart {loc_idx}/{self.num_local} (init cost: {current_cost:.5f}):")

        # Track non-medoid candidates to avoid picking an existing medoid
        non_medoid_mask = np.ones(n_samples, dtype=bool)
        non_medoid_mask[current_medoids_indices] = False
        available_candidates = np.flatnonzero(non_medoid_mask)

        can_use_cython = self._can_use_cython(d_xc_buf, near_idx_map, near_dist, second_dist)
        if delta_arr_buf is None:
            buf_dtype = (
                d_xc_buf.dtype
                if (d_xc_buf is not None and hasattr(d_xc_buf, "dtype"))
                else np.float64
            )
            delta_arr_buf = np.zeros(self.n_clusters, dtype=buf_dtype)

        d_xc_buf_2d = (
            d_xc_buf.reshape(1, -1)
            if (
                d_xc_buf is not None
                and isinstance(d_xc_buf, np.ndarray)
                and d_xc_buf.dtype == np.float64
                and d_xc_buf.flags.c_contiguous
            )
            else None
        )
        is_precomputed = self.metric == "precomputed"
        buf_dtype = d_xc_buf.dtype if d_xc_buf is not None else np.float64
        delta_tol = self._delta_tolerance(current_cost, buf_dtype)

        i = 0
        swap_count = 0
        eval_count = 0

        while i < self.max_neighbors_:
            eval_count += 1
            if available_candidates.size == 0:
                break

            candidate_idx, medoid_pos = self._sample_candidate(available_candidates, random_state)

            if self.cost_evaluation == "delta":
                cand_row = None if is_precomputed else X[candidate_idx : candidate_idx + 1]
                d_xc = self._compute_1_vs_n(
                    cand_row,
                    X,
                    out=d_xc_buf,
                    candidate_idx=candidate_idx,
                    out_2d=d_xc_buf_2d,
                )

                swap_medoid_pos, total_delta = self._evaluate_candidate_swap(
                    d_xc,
                    near_idx_map,
                    near_dist,
                    second_dist,
                    current_cost,
                    can_use_cython,
                    n_samples,
                    medoid_pos,
                    delta_arr_buf,
                )

                if total_delta < delta_tol:
                    old_medoid = current_medoids_indices[swap_medoid_pos]
                    current_medoids_indices[swap_medoid_pos] = candidate_idx

                    assert medoids_dist is not None
                    medoids_dist[:, swap_medoid_pos] = d_xc
                    near_idx_map, near_dist, second_dist = self._compute_2min(
                        medoids_dist,
                        near_idx_map_buf=near_idx_map,
                        near_dist_buf=near_dist,
                        second_dist_buf=second_dist,
                    )
                    current_cost = float(np.sum(near_dist))
                    delta_tol = self._delta_tolerance(current_cost, buf_dtype)

                    available_candidates = self._update_candidate_pool(
                        non_medoid_mask, old_medoid, candidate_idx
                    )

                    i = 0
                    swap_count += 1
                    if self.verbose >= 2:
                        print(
                            f"      swap {swap_count:3d} | eval {eval_count:5d} | "
                            f"cost {current_cost:14.5f} | diff {total_delta:12.5f}"
                        )
                else:
                    i += 1
            else:
                assert medoid_pos is not None
                neighbor_medoids_indices = current_medoids_indices.copy()
                neighbor_medoids_indices[medoid_pos] = candidate_idx

                neighbor_cost = calculate_cost(
                    X,
                    neighbor_medoids_indices,
                    self.metric,
                    metric_params=self.metric_params,
                )

                if neighbor_cost < current_cost + delta_tol:
                    old_medoid = current_medoids_indices[medoid_pos]
                    current_medoids_indices = neighbor_medoids_indices
                    delta_cost = neighbor_cost - current_cost
                    current_cost = neighbor_cost
                    delta_tol = self._delta_tolerance(current_cost, np.float64)

                    available_candidates = self._update_candidate_pool(
                        non_medoid_mask, old_medoid, candidate_idx
                    )

                    i = 0
                    swap_count += 1
                    if self.verbose >= 2:
                        print(
                            f"      swap {swap_count:3d} | eval {eval_count:5d} | "
                            f"cost {current_cost:14.5f} | diff {delta_cost:12.5f}"
                        )
                else:
                    i += 1

        return current_cost, current_medoids_indices, eval_count, swap_count

    def _setup_distance_engine(self, X: np.ndarray | "spmatrix") -> None:
        """Determine the most efficient distance calculation engine.

        Priority:
        1. 'precomputed': distance matrix is already computed.
        2. 'cdist': SciPy C-kernel for dense arrays (Euclidean, Manhattan, Chebyshev, etc.).
        3. 'distance_metric': Scikit-Learn DistanceMetric for sparse matrices or callables.
        4. 'pairwise': Fallback using pairwise_distances.
        """
        self._X_csc = None
        if self.metric == "precomputed":
            self._dist_engine = "precomputed"
            self._scipy_metric = None
            self._dm_instance = None
            if not issparse(X):
                n_s = X.shape[0]
                if (
                    _core is not None
                    and hasattr(_core, "is_matrix_symmetric")
                    and isinstance(X, np.ndarray)
                    and X.flags.c_contiguous
                    and X.dtype in (np.float64, np.float32)
                ):
                    try:
                        is_sym = _core.is_matrix_symmetric(X, n_s, 1e-5, 1e-8)
                    except Exception:
                        is_sym = bool(np.allclose(X, X.T, rtol=1e-5, atol=1e-8))
                else:
                    is_sym = bool(np.allclose(X, X.T, rtol=1e-5, atol=1e-8))

                self._precomputed_is_sym = bool(is_sym)
            else:
                try:
                    diff = X - X.T
                    if diff.nnz == 0:
                        is_sym = True
                    else:
                        is_sym = bool(np.all(np.abs(diff.data) <= 1e-8))
                except Exception:
                    is_sym = False

                self._precomputed_is_sym = bool(is_sym)
                if not self._precomputed_is_sym and hasattr(X, "tocsc"):
                    self._X_csc = X.tocsc()
                else:
                    self._X_csc = None
            return

        params = self.metric_params if self.metric_params is not None else {}

        # Dense arrays: prefer SciPy cdist
        if isinstance(X, np.ndarray) and not issparse(X) and isinstance(self.metric, str):
            mapped_metric = _map_scipy_metric(self.metric)
            try:
                cdist(X[:1], X[:1], metric=mapped_metric, **params)
                self._dist_engine = "cdist"
                self._scipy_metric = mapped_metric
                self._dm_instance = None
                return
            except Exception:
                pass

        # Sparse arrays with string metric or dense arrays with custom metrics: DistanceMetric.
        # Note: PyFuncDistance in DistanceMetric does not support sparse matrices (returns -999.0).
        if not issparse(X) or isinstance(self.metric, str):
            try:
                self._dm_instance = DistanceMetric.get_metric(self.metric, **params)
                test_dist = self._dm_instance.pairwise(X[:1], X[:1])
                if not (test_dist == -999.0).any():
                    self._dist_engine = "distance_metric"
                    self._scipy_metric = None
                    return
            except Exception:
                pass

        # Fallback to pairwise_distances
        self._dist_engine = "pairwise"
        self._scipy_metric = None
        self._dm_instance = None

    def _compute_1_vs_n(
        self,
        cand_row: Any,
        X: np.ndarray | "spmatrix",
        out: np.ndarray | None = None,
        candidate_idx: int | None = None,
        out_2d: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute distances from all samples in X to a single candidate sample."""
        engine = getattr(self, "_dist_engine", "pairwise")
        params = self.metric_params if self.metric_params is not None else {}
        if engine == "cdist":
            if out is not None and out.dtype == np.float64 and out.flags.c_contiguous:
                dest = out_2d if out_2d is not None else out.reshape(1, -1)
                cdist(
                    cand_row,
                    X,
                    metric=self._scipy_metric,
                    out=dest,
                    **params,
                )
                return out
            res = cdist(cand_row, X, metric=self._scipy_metric, **params)[0]
        elif engine == "precomputed":
            if candidate_idx is not None:
                if getattr(self, "_precomputed_is_sym", False):
                    if isinstance(X, np.ndarray):
                        row_data = X[candidate_idx]
                        if (
                            out is not None
                            and isinstance(out, np.ndarray)
                            and out.shape[0] == row_data.shape[0]
                        ):
                            if out.dtype != row_data.dtype or not row_data.flags.c_contiguous:
                                np.copyto(out, row_data)
                                return out
                        return (
                            row_data
                            if row_data.flags.c_contiguous
                            else np.ascontiguousarray(row_data)
                        )
                    if hasattr(X, "format") and X.format == "csc":
                        col_data = X[:, candidate_idx]
                    else:
                        col_data = X[candidate_idx]
                    res = _to_dense(col_data).ravel()
                else:
                    mat = getattr(self, "_X_csc", None)
                    if mat is not None and mat.shape == X.shape:
                        col_data = mat[:, candidate_idx]
                    else:
                        col_data = X[:, candidate_idx]
                    res = _to_dense(col_data).ravel()
            else:
                res = _to_dense(cand_row).ravel()
        elif engine == "distance_metric" and self._dm_instance is not None:
            res = self._dm_instance.pairwise(X, cand_row).ravel()
        else:
            res = pairwise_distances(X, cand_row, metric=self.metric, **params).ravel()

        if out is not None and out.shape[0] == res.shape[0]:
            if out is not res:
                np.copyto(out, res)
            return out
        return res if res.flags.c_contiguous else np.ascontiguousarray(res)

    def _compute_medoids_distances(
        self, X: np.ndarray | "spmatrix", medoids_indices: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """Compute distances from all samples in X to the given medoids."""
        if self.metric == "precomputed":
            return _to_dense(X[:, medoids_indices])
        return _pairwise_fast(
            X, X[medoids_indices], metric=self.metric, metric_params=self.metric_params
        )

    def _compute_2min(
        self,
        subD: np.ndarray,
        near_idx_map_buf: np.ndarray | None = None,
        near_dist_buf: np.ndarray | None = None,
        second_dist_buf: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute nearest and second-nearest medoid info from subD distance matrix."""
        n_samples = subD.shape[0]
        if self.n_clusters < 2:
            near_dist = subD[:, 0]
            second_dist = np.full(n_samples, np.inf, dtype=subD.dtype)
            near_idx_map = np.zeros(n_samples, dtype=int)
            return near_idx_map, near_dist, second_dist

        if (
            _core is not None
            and isinstance(subD, np.ndarray)
            and subD.flags.c_contiguous
            and subD.dtype in (np.float64, np.float32)
        ):
            has_nan = 1 if self.metric == "nan_euclidean" else 0
            return _core.update_cache_2min(
                subD,
                n_samples,
                self.n_clusters,
                near_idx_map_buf,
                near_dist_buf,
                second_dist_buf,
                has_nan,
            )

        # Fallback path: replace NaNs with inf before partitioning
        clean_subD = np.where(np.isnan(subD), np.inf, subD) if np.isnan(subD).any() else subD
        part_idx = np.argpartition(clean_subD, 1, axis=1)[:, :2]
        smallest_idx = part_idx[:, 0]
        second_smallest_idx = part_idx[:, 1]
        row_arange = np.arange(n_samples)
        swap_mask = (
            clean_subD[row_arange, smallest_idx] > clean_subD[row_arange, second_smallest_idx]
        )
        if np.any(swap_mask):
            smallest_idx[swap_mask], second_smallest_idx[swap_mask] = (
                second_smallest_idx[swap_mask],
                smallest_idx[swap_mask],
            )
        near_dist = clean_subD[row_arange, smallest_idx]
        second_dist = clean_subD[row_arange, second_smallest_idx]
        return smallest_idx, near_dist, second_dist

    def _validate_data_compat(
        self,
        X: Any,
        reset: bool = False,
        ensure_min_samples: int = 1,
    ) -> Any:
        """Validate input data across different scikit-learn versions."""
        allow_nan = self.metric == "nan_euclidean"
        finite_kw = {"ensure_all_finite": "allow-nan" if allow_nan else True}
        try:
            if validate_data is not None:
                return validate_data(
                    self,
                    X=X,
                    reset=reset,
                    ensure_min_samples=ensure_min_samples,
                    accept_sparse=["csr", "csc"],
                    **finite_kw,
                )
            return self._validate_data(
                X,
                reset=reset,
                ensure_min_samples=ensure_min_samples,
                accept_sparse=["csr", "csc"],
                **finite_kw,
            )
        except ValueError as err:
            if not allow_nan and self.metric != "precomputed" and "NaN" in str(err):
                raise ValueError(
                    f"Input X contains NaN, which is not supported by {self.__class__.__name__} "
                    f"with metric={self.metric!r}. Use metric='nan_euclidean' to cluster data "
                    f"with missing values, or impute/remove NaN values first."
                ) from err
            raise

    def _validate_params(self) -> None:
        """Validate estimator hyperparameters according to scikit-learn standards."""
        if not _is_valid_int(self.n_clusters, min_val=1):
            raise ValueError(f"n_clusters must be an integer >= 1; got {self.n_clusters!r}")
        if not _is_valid_int(self.num_local, min_val=1):
            raise ValueError(f"num_local must be an integer >= 1; got {self.num_local!r}")
        if isinstance(self.init, str) and self.init not in _VALID_INIT_METHODS:
            options_repr = "{" + ", ".join(repr(m) for m in _VALID_INIT_METHODS) + "}"
            raise ValueError(
                f"Unknown init method: {self.init!r}. "
                f"Expected one of {options_repr} or an array-like."
            )
        if self.max_neighbors == "auto":
            warnings.warn(
                "The 'auto' option for max_neighbors is deprecated in version 0.4.1 "
                "and will be removed in version 0.5.0. Use max_neighbors=None instead.",
                FutureWarning,
                stacklevel=2,
            )
        elif self.max_neighbors is not None and not _is_valid_int(self.max_neighbors, min_val=1):
            raise ValueError(
                f"max_neighbors must be an integer >= 1, 'auto' (deprecated), or None; "
                f"got {self.max_neighbors!r}"
            )
        if self.cost_evaluation not in {"delta", "brute_force"}:
            raise ValueError(
                f"The 'cost_evaluation' parameter of {self.__class__.__name__} must be a str among "
                f"{{'brute_force', 'delta'}}. Got {self.cost_evaluation!r} instead."
            )

        if not _is_valid_int(self.verbose, min_val=0, allow_bool=True):
            raise ValueError(
                f"The 'verbose' parameter of {self.__class__.__name__} "
                f"must be an integer >= 0 or a bool. Got {self.verbose!r} instead."
            )

        if self.n_jobs is not None:
            if not _is_valid_int(self.n_jobs, min_val=None):
                raise ValueError(
                    f"The 'n_jobs' parameter of {self.__class__.__name__} "
                    f"must be an integer or None. Got {self.n_jobs!r} instead."
                )
            if self.n_jobs == 0:
                raise ValueError(
                    f"The 'n_jobs' parameter of {self.__class__.__name__} must not be 0."
                )

        if self.metric_params is not None and not isinstance(self.metric_params, dict):
            raise ValueError(
                f"The 'metric_params' parameter of {self.__class__.__name__} "
                f"must be a dict or None. Got {self.metric_params!r} instead."
            )

        if self.metric == "mahalanobis":
            if not self.metric_params or "VI" not in self.metric_params:
                raise ValueError(
                    "The 'mahalanobis' metric requires the inverse covariance matrix 'VI' "
                    "to be specified in 'metric_params' (e.g. metric_params={'VI': VI})."
                )

        if not callable(self.metric):
            if not isinstance(self.metric, str) or self.metric not in _ALL_VALID_METRICS:
                options_repr = "{" + ", ".join(repr(m) for m in sorted(_ALL_VALID_METRICS)) + "}"
                raise ValueError(
                    f"The 'metric' parameter of {self.__class__.__name__} must be a str among "
                    f"{options_repr} or a callable. Got {self.metric!r} instead."
                )

    def _validate_input_and_params(
        self, X: ArrayLike | "spmatrix"
    ) -> tuple[np.ndarray | "spmatrix", np.random.RandomState, int, int]:
        """Validate estimator parameters and input data array."""
        self._validate_params()

        X_validated = self._validate_data_compat(X, reset=True, ensure_min_samples=2)

        random_state = check_random_state(self.random_state)
        n_samples, n_features = X_validated.shape

        if self.n_clusters >= n_samples:
            raise ValueError(
                f"n_clusters must be less than n_samples ({n_samples}); got {self.n_clusters}"
            )

        if self.metric == "precomputed":
            if n_samples != n_features:
                raise ValueError(
                    f"Precomputed distance matrix must be square "
                    f"(got shape ({n_samples}, {n_features}))"
                )

        return X_validated, random_state, n_samples, n_features

    def _assign_cluster_labels(self, X: Any) -> np.ndarray:
        """Assign each sample in X to the nearest cluster center."""
        D = _pairwise_fast(
            X, self.cluster_centers_, metric=self.metric, metric_params=self.metric_params
        )
        return _nan_safe_argmin(D)

    def _finalize_fit(
        self,
        X: np.ndarray | "spmatrix",
        best_cost: float,
        best_medoids: np.ndarray,
    ) -> "CLARANS":
        """Set fitted attributes and assign cluster labels."""
        self.inertia_ = float(best_cost)
        self.medoid_indices_ = np.sort(best_medoids)
        self._n_features_out = self.n_clusters

        if self.metric == "precomputed":
            if hasattr(self, "cluster_centers_"):
                del self.cluster_centers_
            dist_to_medoids = _to_dense(X[:, self.medoid_indices_])
            self.labels_ = _nan_safe_argmin(dist_to_medoids)
            if hasattr(self, "_X_csc"):
                del self._X_csc
        else:
            self.cluster_centers_ = X[self.medoid_indices_]
            self.labels_ = self._assign_cluster_labels(X)

        return self

    def _validate_precomputed_input(self, X: Any) -> np.ndarray:
        """Validate precomputed distance matrix for predict/transform
        and extract medoid distances.
        """
        X_arr = check_array(X, accept_sparse=["csr", "csc"])
        n_train_samples = len(self.labels_)
        if X_arr.shape[1] == n_train_samples:
            dist_to_medoids = X_arr[:, self.medoid_indices_]
        elif X_arr.shape[1] == self.n_clusters:
            dist_to_medoids = X_arr
        else:
            raise ValueError(
                f"Precomputed X has {X_arr.shape[1]} columns; expected either "
                f"{n_train_samples} (samples) or {self.n_clusters} (clusters)."
            )
        return _to_dense(dist_to_medoids)

    def predict(self, X: ArrayLike | "spmatrix") -> np.ndarray:
        """
        Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_samples, n_features)
            New data to predict. Accepts CSR/CSC sparse matrices.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.

        Raises
        ------
        ValueError
            If the number of features in ``X`` does not match the number of
            features seen during fitting.

        Notes
        -----
        This method computes distances to fitted medoids using the configured
        distance engine and assigns each sample to the nearest medoid via ``argmin``.

        Examples
        --------
        >>> import numpy as np
        >>> from clarans import CLARANS
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
        >>> model = CLARANS(n_clusters=2, random_state=0).fit(X)
        >>> model.predict([[0.2, 0.0], [10.2, 0.0]]).tolist()
        [0, 1]
        """
        check_is_fitted(self)

        if self.metric == "precomputed":
            dist_to_medoids = self._validate_precomputed_input(X)
            return _nan_safe_argmin(dist_to_medoids)

        X = self._validate_data_compat(X, reset=False, ensure_min_samples=1)
        return self._assign_cluster_labels(X)

    def transform(self, X: ArrayLike | "spmatrix") -> np.ndarray:
        """
        Transform X to a cluster-distance space.

        In the new space, each dimension is the distance to the cluster centers.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_clusters)
            X transformed in the new space.

        Examples
        --------
        >>> import numpy as np
        >>> from clarans import CLARANS
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
        >>> model = CLARANS(n_clusters=2, random_state=0).fit(X)
        >>> model.transform(X).shape
        (4, 2)
        """
        check_is_fitted(self)

        if self.metric == "precomputed":
            return self._validate_precomputed_input(X)

        X = self._validate_data_compat(X, reset=False, ensure_min_samples=1)

        params = self.metric_params if self.metric_params is not None else {}
        return _pairwise_fast(X, self.cluster_centers_, metric=self.metric, metric_params=params)

    def score(self, X: ArrayLike | "spmatrix", y: Any = None) -> float:
        """Opposite of the total distance of samples to their closest cluster center.

        Enables direct integration with GridSearchCV and cross_val_score.
        Uses transform(X) to evaluate distances to learned medoids on both
        train and unseen test data.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            or (n_samples, n_train_samples) if metric='precomputed'.
            New data to score.

        y : Ignored, default=None
            Not used, present here for API consistency with scikit-learn.

        Returns
        -------
        score : float
            Opposite of the total cost (sum of distances to the closest center).

        Examples
        --------
        >>> import numpy as np
        >>> from clarans import CLARANS
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
        >>> model = CLARANS(n_clusters=2, random_state=0).fit(X)
        >>> model.score(X)
        -2.0
        """
        check_is_fitted(self)
        return -float(np.sum(_nan_safe_min(self.transform(X)), dtype=np.float64))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """
        Get output feature names for transformation.

        The feature names out will be prefixed by the lowercased class name.
        For example, if the transformer outputs 3 features, then the feature names
        out are: `["clarans0", "clarans1", "clarans2"]` (or `fastclarans0`, etc.).

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Only used to validate feature names with the names seen in `fit`.

        Returns
        -------
        feature_names_out : ndarray of str objects
            Transformed feature names.

        Examples
        --------
        >>> import numpy as np
        >>> from clarans import CLARANS
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]])
        >>> model = CLARANS(n_clusters=2, random_state=0).fit(X)
        >>> model.get_feature_names_out().tolist()
        ['clarans0', 'clarans1']
        """
        check_is_fitted(self, "_n_features_out")
        if input_features is not None and hasattr(self, "feature_names_in_"):
            if len(input_features) != len(self.feature_names_in_):
                raise ValueError(
                    f"input_features should have length equal to the number of "
                    f"features ({len(self.feature_names_in_)}), got {len(input_features)}"
                )
        class_name = self.__class__.__name__.lower()
        return np.asarray(
            [f"{class_name}{i}" for i in range(self._n_features_out)],
            dtype=object,
        )
