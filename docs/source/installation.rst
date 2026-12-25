Installation
============

Requirements
------------

* Python 3.11 or higher
* A C99 compiler (``gcc``, ``clang``, or MSVC) is required only when building from source on platforms without pre-built binary wheels.

Install with pip
----------------

.. code-block:: bash

    pip install scikit-clarans

Install with conda
------------------

.. code-block:: bash

    conda install -c conda-forge scikit-clarans

Install from source
-------------------

Building from source requires a working C99 compiler toolchain. Clone the repository and install the package:

.. code-block:: bash

    git clone https://github.com/ThienNguyen3001/scikit-clarans.git
    cd scikit-clarans
    pip install .

For local development with test and lint dependencies, install the build tools into your active environment first and disable pip build isolation so ``meson-python`` retains the ``ninja`` path for incremental Cython rebuilds:

.. code-block:: bash

    pip install meson-python ninja "cython>=3.0" "numpy>=2.0.0"
    pip install --no-build-isolation -e ".[dev]"
