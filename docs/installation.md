# Installation

`pkpdutils` requires python >= 3.14 and is available from [pypi](https://pypi.python.org/pypi/pkpdutils). It is tested on Linux, macOS and Windows and is itself pure python; its dependencies ship binary wheels for those platforms, the rust kernel of the non-compartmental analysis ([pkpdutils-core](https://pypi.org/project/pkpdutils-core/)) among them, so no compiler is needed.

## With uv

[uv](https://docs.astral.sh/uv/) is the recommended way to install the package. In a project it is added as a dependency:

```bash
uv add pkpdutils
```

Into an existing virtual environment it is installed through the pip interface of uv:

```bash
uv venv --python 3.14
uv pip install pkpdutils
```

## With pip

```bash
pip install pkpdutils
```

## Optional features

The default installation covers non-compartmental analysis, timecourses, summaries and common Student tests. It uses NumPy and the distribution functions already included in pkpdutils-core. Upgrade an existing environment with `uv add "pkpdutils[all]"` to retain every feature available in 2.0.

| Install | Use |
| --- | --- |
| `pip install "pkpdutils[fit]"` | Nonlinear curve fitting, Latin hypercube starts and the Python fallback for monoexponential steady-state fits |
| `pip install "pkpdutils[stats]"` | Rank and permutation tests, power integration, F and chi-square probabilities and Student quantiles outside the kernel domain |
| `pip install "pkpdutils[plot]"` | Native figures and study reports using sbmlsim-core |
| `pip install "pkpdutils[all]"` | All of the above |

Both `fit` and `stats` install SciPy. Its bounded least-squares solver supports robust losses, numerical derivatives and convergence controls. Its integration and distribution routines cover analyses outside the native kernel. The package imports these routines only on demand.

## Development version

The current state of the `develop` branch is installed directly from GitHub:

```bash
uv add "pkpdutils @ git+https://github.com/matthiaskoenig/pkpdutils.git@develop"
```

or, with pip,

```bash
pip install git+https://github.com/matthiaskoenig/pkpdutils.git@develop
```

To work on the repository itself, with the test and documentation tooling, see [Development](development.md).

## Dependencies

| package | used for |
| --- | --- |
| [pkpdutils-core](https://pypi.org/project/pkpdutils-core/) | the rust kernel which runs the non-compartmental analyses it carries (`pkpdutils.nca.engine`), measured against the python core in [Performance](benchmark.md) |
| [numpy](https://numpy.org) | numerics, array operations and regression |
| [scipy](https://scipy.org) (optional) | optimization, integration and advanced statistics |
| [xarray](https://xarray.dev), [pandas](https://pandas.pydata.org) | timecourses and results as labeled arrays and tables |
| [pint](https://pint.readthedocs.io) | units and unit conversions |
| [pydantic](https://docs.pydantic.dev) | validated data structures and options |
| [sbmlsim-core](https://pypi.org/project/sbmlsim-core/) (optional) | figures: the chart builder `sbmlsim_core.chart` and its renderer, which writes SVG and PNG without matplotlib |
| [rich](https://rich.readthedocs.io) | console output of scripts and examples |

## Logging

`pkpdutils` does not configure logging. It logs to loggers below the `pkpdutils` logger and leaves handlers, levels and formatting to the application:

```python
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("pkpdutils").setLevel(logging.WARNING)
```

For scripts and interactive work the rich output of the package can be turned on explicitly:

```python
from pkpdutils import log

log.enable_rich_logging()
```
