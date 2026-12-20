"""Translate pkpdutils NCA requests to the browser build of pkpdutils-core.

The package imports this adapter as pkpdutils_core. Its host supplies the
analysis/1 entry point and the typed payload of the Rust WebAssembly runtime.
"""

import json
import math
from typing import Any

import numpy as np
from _pkpdutils_wasm import analyze, version  # ty: ignore[import-not-found]

__version__ = version


class UnsupportedError(ValueError):
    """The Rust kernel declined the analysis. Let pkpdutils select its fallback."""


def is_supported(batch: dict[str, Any], options: dict[str, Any]) -> str | None:
    """Defer capability checks to analyze, the single entry point in WASM."""
    return None


def _array(values: np.ndarray) -> list[float | str]:
    """Encode row-major samples with the kernel's nonfinite number convention."""
    flat = values.ravel()
    if np.isfinite(flat).all():
        return flat.tolist()
    return [
        value if math.isfinite(value) else "NaN" if math.isnan(value) else str(value)
        for value in flat.tolist()
    ]


def analyze_batch(
    batch: dict[str, Any], options: dict[str, Any], *, n_workers: int | None = None
) -> dict[str, Any]:
    """Submit one analysis and restore the six sections of the Python binding."""
    if n_workers not in (1, None):
        raise ValueError("The browser runs NCA on one worker. Set n_workers=1.")
    request = {
        "contract": "analysis/1",
        "batch": {"contract": "batch/1", **batch},
        "options": options,
    }
    # Keep the seed as a 64-bit JSON integer all the way to Rust.
    reply = analyze(json.dumps(request, default=_array, allow_nan=False))
    if reply.error:
        if reply.kind == "refused":
            raise UnsupportedError(reply.error)
        raise ValueError(reply.error)
    header = json.loads(reply.header)
    payload = np.frombuffer(reply.values.to_py(), dtype=np.float64)
    result: dict[str, Any] = {
        "parameters": {},
        "units": {},
        "point_variables": {},
        "booleans": {},
        "texts": {},
    }
    offset = 0
    for column in header["columns"]:
        name, kind = column["name"], column["kind"]
        width = column["width"]
        end = offset + width * header["n_rows"]
        values = payload[offset:end]
        offset = end
        result["units"][name] = column["unit"]
        if kind == "parameter":
            result["parameters"][name] = values
        elif kind == "boolean":
            result["booleans"][name] = values.astype(bool)
        elif kind == "flags":
            result["flags"] = values.astype(np.uint32)
        elif kind == "point":
            result["point_variables"][name] = {
                "dim": column["dim"],
                "size": width,
                "values": values,
            }
        else:
            raise ValueError(f"Unknown pkpdutils-core column kind {kind!r}")
    if offset != payload.size:
        raise ValueError("Unexpected pkpdutils-core result length")
    for column in header["text_variables"]:
        result["texts"][column["name"]] = column["values"]
        result["units"][column["name"]] = column["unit"]
    return result
