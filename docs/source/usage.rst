User guide
==========

``scikit-clarans`` provides estimators for :math:`k`-medoids clustering. This guide covers algorithm selection, parameter tuning, and search mechanics.

Why use k-medoids?
------------------

Standard :math:`k`-means calculates cluster centers by averaging coordinates in Euclidean space, which creates synthetic centroids. In contrast, :math:`k`-medoids restricts cluster centers to actual observations from the dataset:

* Outlier resistance: Medoids minimize absolute pairwise distances (:math:`\sum d`) rather than squared Euclidean distances (:math:`\sum d^2`), keeping centers stable when the dataset contains extreme values.
* Custom distance metrics: Supports metrics such as Manhattan distance, cosine dissimilarity, or precomputed distance matrices, whereas standard :math:`k`-means requires Euclidean space.
* Interpretability: Every medoid corresponds to a real record in the input data, such as a patient profile, an exemplary document, or a molecule.

.. math::

   \min_{M \subset X, |M|=k} \sum_{i=1}^n \min_{m \in M} d(x_i, m)

.. figure:: auto_examples/robustness/images/sphx_glr_plot_outlier_robustness_001.png
   :align: center
   :alt: Outlier robustness: K-Means vs. CLARANS (k-medoids)

   **Outlier resistance**: While K-Means (left) has its centroids pulled away by extreme anomalies due to squared Euclidean loss, CLARANS (right) keeps medoids firmly anchored in dense data clusters. See :ref:`sphx_glr_auto_examples_robustness_plot_outlier_robustness.py` for the complete example.

.. note::

   In ``scikit-learn``'s ``KMeans``, ``inertia_`` represents the sum of squared Euclidean distances. In ``scikit-clarans``, ``inertia_`` represents the sum of unsquared distances from each sample to its assigned medoid according to the chosen metric.

Quick start
-----------

Clustering with ``CLARANS``:

.. code-block:: python

    from clarans import CLARANS
    from sklearn.datasets import make_blobs

    # 1. Generate sample data
    X, _ = make_blobs(n_samples=1000, centers=4, n_features=2, random_state=42)

    # 2. Instantiate and fit model
    model = CLARANS(
        n_clusters=4,
        num_local=3,
        init='k-medoids++',
        random_state=42
    )
    model.fit(X)

    # 3. Inspect results
    print("Medoid Indices:", model.medoid_indices_)
    print("Medoid Coordinates:\n", model.cluster_centers_)
    print("Labels (first 10):", model.labels_[:10])
    print("Inertia (Total Distance Cost):", model.inertia_)

Choosing an estimator
---------------------

``scikit-clarans`` includes two estimators:

.. list-table::
   :widths: 25 35 40
   :header-rows: 1

   * - Feature
     - CLARANS
     - FastCLARANS
   * - Reference
     - Ng & Han (2002)
     - Schubert & Rousseeuw (2021)
   * - Candidate sampling
     - Random (medoid, non-medoid) pairs
     - Non-medoid samples tested against all :math:`k` medoids
   * - Swap evaluation
     - Single swap evaluation (:math:`O(n)` with ``cost_evaluation='delta'``, :math:`O(n \cdot k)` with ``cost_evaluation='brute_force'``)
     - FastPAM1 vectorized delta cost across all :math:`k` medoids
   * - Working memory
     - :math:`O(n)`
     - :math:`O(n)`
   * - Primary use
     - Baseline and algorithm comparison
     - General clustering workflows and benchmarks

.. figure:: auto_examples/benchmarks/images/sphx_glr_plot_clarans_vs_fastclarans_001.png
   :align: center
   :alt: Runtime and inertia comparison between CLARANS and FastCLARANS

   **Performance benchmark**: On synthetic data (:math:`N=1500, k=6`), FastCLARANS is significantly faster than classic CLARANS while achieving comparable clustering cost. See :ref:`sphx_glr_auto_examples_benchmarks_plot_clarans_vs_fastclarans.py`.

.. note::
   Both estimators compute distances dynamically with an :math:`O(n)` memory footprint rather than storing an :math:`O(n^2)` matrix. They run in a single process and typically handle tens of thousands of samples efficiently.

FastCLARANS example:

.. code-block:: python

    from clarans import FastCLARANS

    fast_model = FastCLARANS(n_clusters=4, num_local=3, random_state=42)
    fast_model.fit(X)

Configuration and parameter tuning
----------------------------------

Both estimators share core parameters, with ``CLARANS`` providing an additional ``cost_evaluation`` option:

.. list-table::
   :widths: 18 15 15 52
   :header-rows: 1

   * - Parameter
     - Estimator
     - Default
     - Description
   * - ``n_clusters``
     - Both
     - ``8``
     - Number of clusters (medoids) to find (:math:`k`).
   * - ``num_local``
     - Both
     - ``2``
     - Number of local searches (random restarts). Higher values explore more local minima.
   * - ``max_neighbors``
     - Both
     - ``None``
     - Maximum non-improving neighbors to check per search. Defaults to ``None`` (adaptive formula: :math:`\max(250, 1.25\% \times k(n-k))` in CLARANS and :math:`\max(1, \lfloor 250/k \rfloor, 2.5\% \times (n-k))` in FastCLARANS). Note that ``'auto'`` is deprecated in 0.4.1 and will be removed in 0.5.0.
   * - ``init``
     - Both
     - ``'k-medoids++'``
     - Initialization strategy (``'k-medoids++'``, ``'random'``, ``'build'``, ``'heuristic'``, or array-like).
   * - ``metric``
     - Both
     - ``'euclidean'``
     - Distance metric to use (e.g., ``'euclidean'``, ``'manhattan'``, ``'cosine'``).
   * - ``metric_params``
     - Both
     - ``None``
     - Additional keyword arguments for the metric function (e.g., ``{"p": 3}`` for Minkowski).
   * - ``cost_evaluation``
     - CLARANS only
     - ``'delta'``
     - Swap evaluation method (``'delta'`` for :math:`O(n)` evaluations using distance caching; ``'brute_force'`` for recalculating total cost in :math:`O(n \cdot k)`).
   * - ``verbose``
     - Both
     - ``0``
     - Verbosity level (``0`` for silent, ``1`` for per-search progress summary, ``>=2`` for per-swap details).
   * - ``n_jobs``
     - Both
     - ``None``
     - Number of parallel jobs to run across ``num_local`` restarts during ``fit``. ``None`` means 1 unless in a ``joblib.parallel_backend`` context; ``-1`` uses all available CPU threads.

Tuning guidelines
^^^^^^^^^^^^^^^^^

Cost evaluation in CLARANS:
  ``CLARANS`` supports ``cost_evaluation='delta'`` (default) and ``cost_evaluation='brute_force'``. FastCLARANS does not expose this parameter because its FastPAM1 formulation always calculates deltas.
  
  * ``cost_evaluation='delta'`` caches nearest (:math:`d_1`) and second-nearest (:math:`d_2`) medoid distances for all samples. Each candidate swap runs in :math:`O(n \cdot d)` operations without recomputing distances to unchanged medoids. This gives a 1.5x to 2.5x speedup with identical clustering results.
  * ``cost_evaluation='brute_force'`` recalculates total clustering cost from scratch in :math:`O(n \cdot k \cdot d)`, reproducing the original formulation of Ng & Han (2002).

Initialization strategy (``init``):
  * ``'k-medoids++'`` (default): Selects initial medoids probabilistically based on squared distances. Fast and requires :math:`O(n \cdot k)` memory.
  * ``'random'``: Uniform random sampling. Very fast, though it may require increasing ``num_local`` to reach comparable solution quality.
  * ``'build'``: Greedy initialization from classic PAM. Provides good starting points on small datasets, but computes the full pairwise distance matrix (:math:`O(n^2)` time and memory). Avoid for datasets larger than 5,000 samples.
  * ``'heuristic'``: Selects the :math:`k` samples with the smallest sum of distances to all other points (:math:`O(n^2)` time and memory). Avoid for datasets larger than 5,000 samples.
  * Array-like: User-provided array of initial medoid coordinates of shape ``(n_clusters, n_features)``, or 1D integer indices of shape ``(n_clusters,)`` when ``metric='precomputed'``.

    * **Coordinate Snapping**: Because medoids must be actual observations from the training dataset :math:`X`, user-provided coordinates are automatically snapped to their nearest unique training sample using the configured distance metric.
    * **Duplicate Back-filling**: If multiple coordinates snap to the same training sample, ``scikit-clarans`` issues a ``UserWarning`` and automatically back-fills the missing slots with randomly chosen available training points, guaranteeing exactly :math:`k` distinct medoids without breaking downstream pipelines.

Number of restarts (``num_local``):
  For randomized initialization (``'k-medoids++'`` or ``'random'``), increasing ``num_local`` to 3 to 5 helps find better local minima when solutions vary across runs.
  
  .. note::
     Deterministic initialization methods such as ``'build'``, ``'heuristic'``, or explicit coordinate arrays always produce the same starting points. ``scikit-clarans`` pre-computes and caches these initial medoids once before the search loop to avoid redundant :math:`O(n^2)` recalculations across restarts. Set ``num_local=1`` to save computation.

Neighbor sampling (``max_neighbors``):
  The default ``max_neighbors=None`` (formerly ``'auto'``, deprecated in version 0.4.1 and to be removed in 0.5.0) scales with the dataset size according to formulas from the original papers (:math:`\max(250, 1.25\% \times k(n-k))` in CLARANS and :math:`\max(1, \lfloor 250/k \rfloor, 2.5\% \times (n-k))` in FastCLARANS). An explicit integer value (such as ``max_neighbors=200``) is mainly useful when you need a fixed ceiling on search steps for very large inputs.

Parallel execution (``n_jobs``):
  When ``num_local > 1``, setting ``n_jobs`` (e.g., ``n_jobs=-1`` or ``n_jobs=4``) parallelizes independent local search restarts across worker threads using ``joblib.Parallel(prefer="threads")``.

  * **GIL release & speedup**: Because the core swap evaluation loops run in Cython with ``nogil`` blocks, multithreaded restarts achieve true multicore speedups without inter-process communication (IPC) or data serialization overhead.
  * **Bit-for-bit reproducibility**: Seeds for each local search are partitioned deterministically from ``random_state`` before parallel dispatch, ensuring identical clustering results regardless of the ``n_jobs`` setting (e.g., ``n_jobs=1`` and ``n_jobs=-1`` yield bit-for-bit identical outputs).
  * **Zero-overhead sequential fast path**: When ``num_local=1`` or the effective job count is 1, execution avoids worker thread dispatch overhead completely.

Distance metrics and routing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``scikit-clarans`` automatically routes distance computations based on the input data type, matrix sparsity, and chosen metric:

1. **Dense array metrics**:
   Standard distance functions (``'euclidean'``, ``'manhattan'``, ``'cosine'``, ``'chebyshev'``, ``'minkowski'``, ``'mahalanobis'``) are routed to SciPy's optimized ``cdist``. Metric aliases are mapped automatically (such as ``'cityblock'`` and ``'l1'`` to ``'manhattan'``, or ``'l2'`` to ``'euclidean'``). Keyword parameters such as ``{'p': 3}`` or ``{'VI': VI}`` are passed via ``metric_params``.

2. **Sparse matrix inputs (scipy.sparse)**:
   When ``X`` is a CSR or CSC sparse matrix, distance evaluations are routed to scikit-learn's ``DistanceMetric`` without densifying the full matrix, maintaining an :math:`O(n)` memory footprint.

3. **Missing data (NaN) handling**:
   When inputs contain missing values (NaN), configure ``metric='nan_euclidean'``. Any dimension where either sample is missing is excluded from the distance sum, and the Euclidean distance is scaled by :math:`\sqrt{d / d_{\text{valid}}}`.

4. **Custom callable functions**:
   Supply any Python distance function ``metric=func`` accepting two 1D vectors ``(u, v) -> float``. For example, a custom Haversine function can cluster geographical latitude and longitude coordinates on the Earth's surface.

5. **Precomputed distance matrices**:
   Pass a pairwise distance matrix with ``metric='precomputed'``. The algorithm validates symmetry using fast Cython kernels (``is_matrix_symmetric``) and handles both symmetric and directed/asymmetric matrices (:math:`D \neq D^T`). When performing inference with ``predict()`` or ``transform()`` on new query points, you can provide either the full matrix of shape :math:`(n_{\text{test}}, n_{\text{train}})` or a compact submatrix of shape :math:`(n_{\text{test}}, k)` matching only the :math:`k` medoids.

Fitted attributes
-----------------

After calling ``fit(X)``, both ``CLARANS`` and ``FastCLARANS`` store the clustering results and search statistics in estimator attributes:

.. list-table::
   :widths: 20 20 60
   :header-rows: 1

   * - Attribute
     - Type
     - Description
   * - ``cluster_centers_``
     - {ndarray, sparse matrix}
     - Coordinates of the selected medoids with shape ``(n_clusters, n_features)``. Defined only when ``metric != 'precomputed'``.
   * - ``medoid_indices_``
     - ndarray
     - Row indices of the selected medoids in the training data ``X`` with shape ``(n_clusters,)``.
   * - ``labels_``
     - ndarray
     - Cluster labels assigned to each sample in the training set with shape ``(n_samples,)``.
   * - ``inertia_``
     - float
     - Sum of distances from each point to its assigned medoid according to the chosen metric.
   * - ``max_neighbors_``
     - int
     - Effective threshold of non-improving neighbor evaluations per restart. Equals the resolved integer value when ``max_neighbors=None`` (or deprecated ``'auto'``).
   * - ``neighborhood_size_``
     - int
     - Search neighborhood size: :math:`k(n-k)` in ``CLARANS`` (graph transitions) or :math:`n-k` in ``FastCLARANS`` (candidate points).
   * - ``n_iter_``
     - int
     - Candidate evaluations tested during best restart: graph edges in ``CLARANS`` or candidate points (each checking :math:`k` medoids) in ``FastCLARANS``.
   * - ``n_swaps_``
     - int
     - Number of accepted medoid swaps performed during the best local search restart.
   * - ``n_features_in_``
     - int
     - Number of input features seen during ``fit``. When ``metric='precomputed'``, equals the number of training samples (column dimension).

Attribute details and conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inertia calculation:
  ``inertia_`` represents the sum of unsquared distances :math:`\sum_{i=1}^n \min_{m \in M} d(x_i, m)` using the chosen distance metric. Standard ``KMeans`` in scikit-learn computes the sum of squared Euclidean distances (:math:`\sum d^2`). When comparing inertia across estimators or distance functions, account for the difference between linear and squared scale.

Coordinates with precomputed metrics:
  When ``metric='precomputed'``, the input ``X`` is a distance matrix of shape ``(n_samples, n_samples)``. Because the original feature coordinates are not passed to ``fit``, ``cluster_centers_`` is not defined (hasattr returns ``False``). Use ``medoid_indices_`` to retrieve the row positions of the selected medoids in your original data.

Precomputed inference and best practices:
  When serving models with ``metric='precomputed'``, ``predict()`` and ``transform()`` accept two matrix shapes:

  * **Full matrix** of shape ``(n_test, n_train)``: Distance matrix from query samples to all training samples.
  * **Compact matrix** of shape ``(n_test, k)``: Distance matrix from query samples directly to the ``k`` fitted medoids. This reduces distance evaluations and memory consumption by a factor of :math:`n_{\text{train}} / k` (typically 10x to 1000x faster).

  .. warning::
     **Important considerations when using precomputed inference:**

     1. **Medoid preservation**: Because the model only receives distance matrices during ``fit()``, it does not store the original raw objects. You must retain your original training items and extract the medoids using ``model.medoid_indices_`` in order to compute query distances later.
     2. **Column alignment**: When passing a compact matrix of shape ``(n_test, k)``, column ``j`` must strictly correspond to medoid ``model.medoid_indices_[j]``. A mismatched column order will cause silent misclassifications. Using a ``pandas.DataFrame`` with matching column names is recommended to guard against accidental column reordering.
     3. **Alternative for non-vector data**: If your dataset consists of complex domain objects (e.g., DNA sequences, graphs, raw strings), consider passing a custom distance callable (``metric=func``) directly to the estimator instead of precomputing distance matrices. When using a callable metric, ``cluster_centers_`` automatically stores the raw medoid objects, enabling standard ``predict(X_test)`` where distances are computed internally without manual matrix management.

Neighbor attributes and auto-scaling:
  The constructor parameter ``max_neighbors`` accepts an integer or ``None`` (or deprecated ``'auto'``). The fitted attribute ``max_neighbors_`` (with a trailing underscore) always stores the concrete integer limit used during the search.

  The total neighborhood size ``neighborhood_size_`` differs between estimators because of their search formulation:

  * In ``CLARANS``, each search step samples a pair of (medoid, non-medoid), so ``neighborhood_size_`` equals the number of edges in graph :math:`G_{n,k}`, namely :math:`k(n-k)`.
  * In ``FastCLARANS``, each step samples a non-medoid candidate point and evaluates all :math:`k` medoid swaps simultaneously, so ``neighborhood_size_`` equals :math:`n-k`.

Iteration and swap counters:
  In accordance with scikit-learn clustering conventions (e.g., ``KMeans``, ``KMedoids``), ``n_iter_`` and ``n_swaps_`` record the candidate evaluations and accepted medoid swaps performed during the best local search restart (the run that achieved minimum ``inertia_``).

  Note that the unit of ``n_iter_`` reflects each algorithm's search space formulation:

  * In ``CLARANS``, ``n_iter_`` counts individual graph edge evaluations (single medoid-candidate pairs).
  * In ``FastCLARANS``, ``n_iter_`` counts non-medoid candidate points sampled, where each iteration evaluates swaps across all :math:`k` medoids simultaneously via FastPAM1 (exploring :math:`k` edges per iteration).

Monitoring search progress
--------------------------

Both ``CLARANS`` and ``FastCLARANS`` provide console logging through the ``verbose`` parameter to monitor local searches during ``fit``.

Summary table (verbose=1)
^^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``verbose=1`` (or ``verbose=True``) prints a configuration header, a summary table with one row per local search, and a final line marking the best restart:

.. code-block:: text

    [CLARANS] n=1000, k=4, metric=euclidean, num_local=3, max_neighbors=250/3984 (6.3%)
        #            Cost  Swaps  Evals   Time(s)
        1      1244.02885*    10    585    0.041s  converged
        2      1262.18250      6    534    0.023s  converged
        3      1259.42783     17    933    0.026s  converged
      Best: #1 | Totals: 33 swaps, 2052 evals, 0.091s

The header reports the dataset size (:math:`n`), number of clusters (:math:`k`), distance metric, total restarts (``num_local``), and the sampled neighbor budget (``max_neighbors``) relative to the total neighborhood size.

Table columns:

* ``#``: 1-based index of the restart.
* ``Cost``: Final clustering inertia (sum of distances) for that restart. An asterisk (``*``) flags the best restart achieving the lowest overall cost across all runs.
* ``Swaps``: Number of accepted medoid swaps.
* ``Evals``: Total candidate evaluations tested during the restart.
* ``Time(s)``: Wall-clock duration of the restart.
* Stopping status:

  * ``converged``: The search evaluated ``max_neighbors`` consecutive non-improving candidates without finding a cost reduction.
  * ``exhausted``: The search tested every available non-medoid sample before reaching ``max_neighbors``.

The summary footer displays the restart index that achieved the lowest cost, followed by cumulative totals for accepted swaps, evaluations, and overall execution time.

Step-by-step traces (verbose=2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``verbose=2`` prints each accepted swap in real time:

.. code-block:: text

    [CLARANS] n=1000, k=4, metric=euclidean, num_local=2, max_neighbors=250/3984 (6.3%)
      Restart 1/2 (init cost: 1631.96688):
          swap   1 | eval     3 | cost     1586.72523 | diff    -45.24165
          swap   2 | eval     9 | cost     1476.88742 | diff   -109.83780
          swap   3 | eval    10 | cost     1378.45157 | diff    -98.43585
          swap   4 | eval    15 | cost     1336.04321 | diff    -42.40836
          swap   5 | eval    25 | cost     1331.62554 | diff     -4.41767
          swap   6 | eval   137 | cost     1312.97674 | diff    -18.64881
          swap   7 | eval   139 | cost     1249.57941 | diff    -63.39732
          swap   8 | eval   154 | cost     1248.96432 | diff     -0.61509
          swap   9 | eval   219 | cost     1246.84113 | diff     -2.12319
          swap  10 | eval   335 | cost     1244.02885 | diff     -2.81227
      Restart 2/2 (init cost: 1544.06473):
          swap   1 | eval    19 | cost     1452.41323 | diff    -91.65150
          swap   2 | eval    41 | cost     1312.29154 | diff   -140.12169
          swap   3 | eval    75 | cost     1297.06375 | diff    -15.22779
          swap   4 | eval   104 | cost     1272.34972 | diff    -24.71403
          swap   5 | eval   156 | cost     1271.63127 | diff     -0.71846
          swap   6 | eval   284 | cost     1262.18250 | diff     -9.44877
         1      1244.02885*  swaps=10, evals=585, 0.042s (converged)
         2      1262.18250   swaps=6, evals=534, 0.029s (converged)
      Best: #1 | Totals: 16 swaps, 1119 evals, 0.072s

In addition to the restart summary, this level records:

* ``init cost``: Starting inertia computed right after medoid initialization.
* ``swap``: Sequence number of the accepted swap within the current restart.
* ``eval``: Running count of neighbor evaluations examined when the improving swap was found.
* ``cost``: New total distance cost after making the swap.
* ``diff``: Cost change (:math:`\Delta < 0`) produced by the swap.

.. figure:: auto_examples/benchmarks/images/sphx_glr_plot_search_trajectory_001.png
   :align: center
   :alt: FastCLARANS search trajectory, evaluation effort, and fitted clusters across restarts

   **Visualizing search trajectory and restarts**: Solution quality across multiple local restarts (``num_local``), search effort tracking (candidate evaluations vs. accepted swaps), and the final fitted cluster partition with medoids marked with :math:`\times`. See :ref:`sphx_glr_auto_examples_benchmarks_plot_search_trajectory.py`.

Search mechanics
----------------

The k-medoids search space can be viewed as an undirected graph :math:`G_{n,k} = (V, E)`:

* Vertices: Each vertex :math:`v \in V` represents a set of :math:`k` medoids from :math:`n` samples. The total number of vertices is :math:`\binom{n}{k}`.
* Edges: An edge connects two vertices if their medoid sets differ by exactly one point (one swap :math:`m_j \leftrightarrow x_c`). Each vertex has :math:`k(n-k)` neighbors.
* Exhaustive search: Standard PAM checks all :math:`k(n-k)` neighbors at each step to find the steepest descent, which costs :math:`O(k(n-k)^2)` per iteration.
* CLARANS search: CLARANS checks randomly sampled neighbors. As soon as a neighbor reduces total distance cost, it makes the swap immediately (first-choice hill climbing). If ``max_neighbors`` consecutive samples yield no improvement, the search stops at a local minimum.
* FastCLARANS search: FastCLARANS samples candidate replacement points and evaluates the swap delta against all :math:`k` current medoids simultaneously using FastPAM1 equations. A single :math:`O(n)` pass over the data evaluates :math:`k` neighbors at once.
