# scikit-clarans

> Scikit-learn compatible implementation of CLARANS and FastCLARANS for $k$-medoids clustering.

[![PyPI version](https://img.shields.io/pypi/v/scikit-clarans.svg)](https://pypi.org/project/scikit-clarans/)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/scikit-clarans.svg)](https://anaconda.org/conda-forge/scikit-clarans)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/github/license/ThienNguyen3001/scikit-clarans)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18366801.svg)](https://doi.org/10.5281/zenodo.18366801)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/194aBBu0wZotnun25dXqlOrDj3HYHKo-a?usp=sharing)

[![Test Suite](https://img.shields.io/github/actions/workflow/status/ThienNguyen3001/scikit-clarans/test_suite.yml?branch=main&label=Test%20Suite)](https://github.com/ThienNguyen3001/scikit-clarans/actions/workflows/test_suite.yml)
[![Quality Check](https://img.shields.io/github/actions/workflow/status/ThienNguyen3001/scikit-clarans/lint_cov_check.yml?branch=main&label=Quality%20Check)](https://github.com/ThienNguyen3001/scikit-clarans/actions/workflows/lint_cov_check.yml)
[![Docs](https://readthedocs.org/projects/scikit-clarans/badge/?version=latest)](https://scikit-clarans.readthedocs.io/en/latest/?badge=latest)
[![Coverage](https://img.shields.io/codecov/c/github/ThienNguyen3001/scikit-clarans?branch=main&label=Coverage&logo=codecov)](https://codecov.io/gh/ThienNguyen3001/scikit-clarans)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/scikit-clarans?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/scikit-clarans)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/scikit-clarans.svg)](https://anaconda.org/conda-forge/scikit-clarans)
[![GitHub Stars](https://img.shields.io/github/stars/ThienNguyen3001/scikit-clarans?style=social)](https://github.com/ThienNguyen3001/scikit-clarans/stargazers)

> [!NOTE]
> This library is designed for academic research, algorithm study, and coursework. It compiles Cython C-extensions for speed (with a runtime pure-Python fallback when the compiled extension is unavailable) and maintains an $O(n)$ working memory footprint instead of allocating an $O(n^2)$ pairwise distance matrix.

scikit-clarans implements $k$-medoids clustering in Python using the scikit-learn estimator interface. While $k$-means calculates artificial cluster centroids, $k$-medoids picks actual data points from the dataset as cluster centers.

### Why use k-medoids?
* Outlier resistance: Medoids minimize absolute distances ($\sum d$) rather than squared Euclidean distances ($\sum d^2$), keeping centers stable when the dataset contains extreme values.
* Custom distance metrics: Supports metrics such as Manhattan, cosine, or precomputed distances, whereas standard $k$-means requires Euclidean space.
* Direct interpretability: Every cluster center corresponds to a real record in the input data.

### Choosing between CLARANS and FastCLARANS
* FastCLARANS: Evaluates swaps across all $k$ medoids in a single pass using FastPAM1 delta calculations (Schubert & Rousseeuw, 2021). It uses $O(n)$ memory and is faster for most workloads.
* CLARANS: The classic randomized search algorithm from Ng & Han (2002). It supports delta cost evaluations with cached distances as well as brute-force recalculation.

---

## Features

* Scikit-learn compatibility: Extends `BaseEstimator` and `ClusterMixin` for use in `Pipeline`, `GridSearchCV`, and model evaluation workflows.
* C acceleration: Core delta computations run in Cython with a pure Python and NumPy fallback.
* Parallel restarts: Accelerate `num_local` local search restarts using multithreaded `n_jobs` execution over Cython `nogil` blocks with deterministic reproducibility.
* Distance routing: Automatically routes distance calculations to SciPy `cdist` for dense arrays, scikit-learn `DistanceMetric` for sparse matrices, or `pairwise_distances`.
* Missing values support: Native clustering of incomplete data (containing `NaN`) via `metric='nan_euclidean'`.
* Custom callable metrics: Pass user-defined distance functions (`metric=callable`) to cluster domain objects (e.g., GPS coordinates via Haversine, text sequences via Levenshtein).
* Precomputed & directed distances: Full support for symmetric and asymmetric dissimilarity matrices ($D \neq D^T$) and fast compact $(n_{\text{test}}, k)$ inference.
* Low memory overhead: Computes distances as needed with $O(n)$ working memory instead of storing a full $O(n^2)$ matrix.
* Initialization options: Supports `k-medoids++`, `build`, `heuristic`, uniform random sampling, or user-supplied medoid indices.

## Installation

Install from PyPI (pre-built binary wheels):
```bash
pip install scikit-clarans
```

Install via conda-forge:
```bash
conda install -c conda-forge scikit-clarans
```

Install from source (requires a C99 compiler such as `gcc`, `clang`, or MSVC):
```bash
git clone https://github.com/ThienNguyen3001/scikit-clarans.git
cd scikit-clarans
pip install .
```

Editable install for development (requires a C99 compiler and `--no-build-isolation` so `meson-python` retains the local `ninja` executable for incremental rebuilds):
```bash
pip install meson-python ninja "cython>=3.0" "numpy>=2.0.0"
pip install --no-build-isolation -e ".[dev]"
```

## Quick Start

### CLARANS

```python
from clarans import CLARANS
from sklearn.datasets import make_blobs

# 1. Create dummy data
X, _ = make_blobs(n_samples=1000, centers=5, random_state=42)

# 2. Initialize CLARANS
clarans = CLARANS(n_clusters=5, num_local=3, init='k-medoids++', cost_evaluation='delta', random_state=42)

# 3. Fit
clarans.fit(X)

# 4. Results
print("Medoid Indices:", clarans.medoid_indices_)
print("Labels:", clarans.labels_)
```

### FastCLARANS

FastCLARANS evaluates swaps across all $k$ medoids simultaneously using the FastPAM1 formulation from Schubert & Rousseeuw (2021):

```python
from clarans import FastCLARANS

fast_model = FastCLARANS(n_clusters=5, num_local=3, random_state=42)
fast_model.fit(X)
```

Differences from CLARANS:
- Samples non-medoid candidates instead of medoid-candidate pairs.
- Evaluates swaps against all $k$ medoids in a single pass ($O(k)$ fewer distance queries).
- Operates in $O(n)$ memory instead of $O(n^2)$.

## Examples

Runnable plotting scripts are located in the `examples/` directory (requires `matplotlib`, or `pip install "scikit-clarans[docs]"` for all gallery dependencies):

```bash
python examples/cluster_geometry/plot_clusters_blobs.py
```

## Related Packages

Several libraries in Python and neighboring ecosystems implement $k$-medoids or randomized medoid search with different trade-offs:

| Package | Algorithms | Language | Working Memory | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `scikit-clarans` | CLARANS, FastCLARANS | Python, Cython | $O(n)$ | Scikit-learn estimator API; dense, sparse, `nan_euclidean`, callable, and precomputed distances |
| [`scikit-learn-extra`](https://github.com/scikit-learn-contrib/scikit-learn-extra) | PAM, Alternating $k$-medoids, CLARA | Python, Cython | $O(n^2)$ (PAM) | Scikit-learn compatible; initialization methods in `scikit-clarans` are adapted from `KMedoids` |
| [`kmedoids`](https://github.com/kno10/python-kmedoids) | FasterPAM, FastPAM1, PAM, Alternating | Python, Rust | $O(n^2)$ | Fast greedy solvers operating on precomputed dissimilarity matrices |
| [`aeon`](https://github.com/aeon-toolkit/aeon) | TimeSeriesCLARANS | Python, Numba | $O(n)$ | Specialized for 3D time-series collections with elastic distance measures |
| [`pyclustering`](https://github.com/annoviko/pyclustering) | CLARANS | Python, C++ | $O(n)$ | Custom non-sklearn interface; repository unmaintained since 2020 |
| [`fastkmedoids`](https://cran.r-project.org/package=fastkmedoids) | FastPAM, FastCLARA, FastCLARANS | R, C++ | $O(n^2)$ | R wrapper requiring an explicit pairwise distance matrix |
| [`ELKI`](https://elki-project.github.io/) | PAM, CLARA, CLARANS, FastCLARANS | Java | $O(n)$ | Reference Java data-mining framework by Schubert & Rousseeuw |

Use `kmedoids` (FasterPAM) or `scikit-learn-extra` when an $n \times n$ dissimilarity matrix fits comfortably in memory and deterministic greedy local optima are preferred. `scikit-clarans` targets tabular, sparse, or custom-metric datasets where materializing an $O(n^2)$ distance matrix is impractical and scikit-learn pipeline integration (`Pipeline`, `GridSearchCV`, `n_jobs`) is needed.

## Documentation

Full API documentation and guides are available at https://scikit-clarans.readthedocs.io.

## Contributing

Contributions and bug reports are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and testing instructions. All contributors are expected to adhere to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If you use `scikit-clarans` in your research or software, please cite:

```bibtex
@software{scikit_clarans,
  author       = {Nguyen, Ngoc Thien},
  title        = {scikit-clarans: A Python Library for CLARANS Clustering},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18366801},
  url          = {https://github.com/ThienNguyen3001/scikit-clarans}
}
```

### Academic References

The core algorithms implemented in this package originate from:

* **CLARANS:**
  > Ng, R. T., & Han, J. (2002). *CLARANS: A method for clustering objects for spatial data mining.* IEEE Transactions on Knowledge and Data Engineering, 14(5), 1003-1016. [doi:10.1109/TKDE.2002.1033770](https://doi.org/10.1109/TKDE.2002.1033770)
* **FastCLARANS & FastPAM1:**
  > Schubert, E., & Rousseeuw, P. J. (2021). *Fast and eager k-medoids clustering: O(k) runtime improvement of the PAM, CLARA, and CLARANS algorithms.* Information Systems, 101, 101804. [doi:10.1016/j.is.2021.101804](https://doi.org/10.1016/j.is.2021.101804). The original reference implementation in Java is part of the [ELKI open-source data mining framework](https://elki-project.github.io/).
* **Seeding & Initialization:**
  > Initialization strategies (`k-medoids++`, `heuristic`, `build`) are adapted from the [scikit-learn-extra KMedoids](https://scikit-learn-extra.readthedocs.io/en/stable/generated/sklearn_extra.cluster.KMedoids.html) implementation.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
