"""Run an editable Python cell and project pkpdutils results onto browser charts."""

import ast
import json
import linecache
import math
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import Any

import numpy as np

from pkpdutils import FitResult, NCAResult, Timecourse

# The WebAssembly kernel has the NCA entry point but lacks native distribution
# functions. Load the optional wheel before execution, never replay a user's cell.
_SCIPY_NAMES = {
    "scipy",
    "stats",
    "fit",
    "fit_table",
    "fit_timecourse",
    "fit_timecourses",
    "fit_rows",
    "fit_row",
    "compare_models",
    "compare",
    "meta_analysis",
    "power_tost",
    "sample_size_tost",
    "time_to_steady_state",
    "summarize",
    "ratio",
    "bioequivalence",
    "tost",
    "proportionality_test",
    "ddi_classification",
}


def needs_scipy(source: str) -> bool:
    """Recognize optional imports and API calls, including aliases."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and (
            node.name == "*" or node.name.split(".")[0] in _SCIPY_NAMES
        ):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "scipy"
        ):
            return True
        if isinstance(node, ast.Attribute) and node.attr in _SCIPY_NAMES:
            return True
        if isinstance(node, ast.Name) and node.id in _SCIPY_NAMES:
            return True
    return False


def _series(name: str, x: np.ndarray, y: np.ndarray, mode: str) -> dict[str, Any]:
    """Keep gaps as nulls. JSON has no representation for missing measurements."""
    return {
        "name": name,
        "mode": mode,
        "x": [v if math.isfinite(v) else None for v in x.tolist()],
        "y": [v if math.isfinite(v) else None for v in y.tolist()],
    }


def _timecourse(tc: Timecourse, result: Any) -> dict[str, Any]:
    """Plot observed samples and the estimated log-linear terminal phase."""
    series = [_series("Observed", tc.time, tc.value, "lines+markers")]
    if isinstance(result, NCAResult):
        quantities = result.to_quantities()
        keys = ("lambda_z_t_first", "lambda_z_t_last", "lambda_z_intercept", "lambda_z")
        if all(k in quantities for k in keys):
            start = quantities["lambda_z_t_first"].to(tc.time_unit).magnitude
            end = quantities["lambda_z_t_last"].to(tc.time_unit).magnitude
            intercept = quantities["lambda_z_intercept"].magnitude
            rate = quantities["lambda_z"].to(f"1/({tc.time_unit})").magnitude
            if np.isfinite([start, end, intercept, rate]).all() and start < end:
                t = np.linspace(start, end, 100)
                series.append(
                    _series("Terminal fit", t, np.exp(intercept - rate * t), "lines")
                )
    return {
        "title": tc.label or tc.substance or "Timecourse",
        "xLabel": f"Time ({tc.time_unit})",
        "yLabel": f"Value ({tc.unit})",
        "series": series,
    }


def _fit(result: FitResult) -> dict[str, Any]:
    """Use the fitted model itself to predict on the observed domain."""
    data = result.ds
    attrs = data.attrs
    x = data["x_data"].values
    grid = np.linspace(np.nanmin(x), np.nanmax(x), 240)
    return {
        "title": f"{attrs['model']} fit",
        "xLabel": f"{attrs['x_name']} ({attrs['x_unit']})",
        "yLabel": f"{attrs['y_name']} ({attrs['y_unit']})",
        "series": [
            _series("Observed", x, data["y_data"].values, "markers"),
            _series("Fitted", grid, result.predict(grid), "lines"),
        ],
    }


def _parameters(result: FitResult | NCAResult) -> dict[str, Any]:
    """Report estimates in the units chosen by the analysis."""
    rows = [
        [name, f"{q.magnitude:.6g}", f"{q.units:~P}"]
        for name, q in result.to_quantities().items()
    ]
    return {
        "title": "Parameters",
        "columns": ["Parameter", "Value", "Unit"],
        "rows": rows,
    }


def run_cell(source: str) -> str:
    """Execute the supplied code in a fresh namespace and return JSON for the worker."""
    namespace: dict[str, Any] = {"__name__": "__main__"}
    linecache.cache["<scratchpad>"] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        "<scratchpad>",
    )
    output = StringIO()
    plots = []
    tables = []
    with redirect_stdout(output), redirect_stderr(output):
        exec(compile(source, "<scratchpad>", "exec"), namespace)
        tc = namespace.get("tc")
        result = namespace.get("result")
        if isinstance(result, FitResult):
            plots.append(_fit(result))
        elif isinstance(tc, Timecourse):
            plots.append(_timecourse(tc, result))
        if isinstance(result, NCAResult | FitResult):
            tables.append(_parameters(result))
            if flags := result.flags():
                print("Flags:", ", ".join(flags))
    return json.dumps(
        {
            "plots": plots,
            "tables": tables,
            "messages": output.getvalue(),
            "completions": sorted(
                name for name in namespace if not name.startswith("_")
            ),
        },
        allow_nan=False,
    )
