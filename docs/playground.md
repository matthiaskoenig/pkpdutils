# Browser scratchpad

Open the [scratchpad on the home page](index.md#try-pkpdutils) to run Python without installing anything. The first run downloads Pyodide, NumPy, pandas, the pkpdutils wheel and the Rust analysis kernel. The caffeine example runs without SciPy. The first fitting example loads SciPy once per worker. For custom code that selects a statistical function dynamically, include `import scipy` in the cell to request it explicitly. The worker reuses these packages for subsequent runs. Your inputs and calculations stay in the browser unless the code you run makes a network request. Run only code you trust.

## Explore the examples

- **Oral caffeine exposure** uses `nca_single` to estimate the peak, exposure and terminal half-life. Change the measurement at 1.5 hours and watch the peak move. The terminal curve comes from the fitted log-linear slope and intercept.
- **Oral absorption and elimination** fits a Bateman model to a single timecourse. Compare the observed samples with the fitted curve and inspect the estimates in **Table**.
- **Concentration and effect** fits an Emax model directly to paired measurements. Change the effects at high concentrations to explore how they influence the estimated maximum.
- **Exponential decay** starts from a known half-life. Change `half_life` and compare the fitted estimate with your input.

**Live** runs after you pause typing. Turn it off to run manually with **Run** or Ctrl+Enter (Cmd+Enter on macOS). Each run starts with an empty set of user variables. **Reset** restores the selected example. Use the chart controls to zoom and the legend to hide a series.

## Use your own data

Set `tc` to a single [Timecourse](timecourses.md) and `result` to an [NCA result](nca.md) or [curve fit](fitting.md). The scratchpad draws the observations and the fit if available. The parameter table reads the quantities and units from `result`. Use `print` to send other values to **Console**. The same code runs in a local Python installation.

```python
from pkpdutils import Timecourse, nca_single

tc = Timecourse(
    time=[0, 1, 2, 3, 4],
    value=[8, 4, 2, 1, 0.5],
    time_unit="hr",
    unit="mg/l",
)
result = nca_single(tc)
print(result.to_quantities()["thalf"])
```

## Browser support

The scratchpad uses Pyodide 314.0.8 (Python 3.14) and the WebAssembly build of pkpdutils-core 0.8.0. The Python package runs its usual data preparation, unit handling, fitting and result APIs. The NCA adapter passes the batch and options to the Rust kernel and reads its numeric columns, units and flags. The [runtime manifest](https://matthiaskoenig.github.io/pkpdutils/playground/runtime.json) identifies the exact wheel versions.

Use a single worker (`n_workers=1`) for analyses. The adapter exposes the NCA batch operation. The interactive plots use the returned observations and model predictions directly in JavaScript. For native chart exports with `pkpdutils.plot`, parallel analyses, or operations that need other compiled bindings, use the [local installation](installation.md).
