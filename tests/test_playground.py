"""Check the code and result payloads used by the browser scratchpad."""

import json

import pytest

from scripts.build_playground import examples
from scripts.playground_runner import run_cell


@pytest.mark.parametrize(("name", "source"), examples().items())
def test_playground_examples(name: str, source: str) -> None:
    """The actual Python examples generate observations, estimates and a curve."""
    output = json.loads(run_cell(source))
    (plot,) = output["plots"]
    observations, fitted = plot["series"]
    assert len(observations["x"]) == len(observations["y"]) > 1
    assert len(fitted["x"]) == len(fitted["y"]) > 10
    assert output["messages"]
    (table,) = output["tables"]
    rows = {key: (value, unit) for key, value, unit in table["rows"]}
    if name == "Oral caffeine exposure":
        assert rows["cmax"] == ("2.9", "mg/l")
        assert rows["tmax"] == ("1.5", "h")
        assert float(rows["auc_last"][0]) == pytest.approx(22.666514, rel=1e-5)
    elif name == "Exponential decay":
        assert rows["thalf"] == ("4", "h")


def test_playground_edits() -> None:
    """Recalculate from edited data without carrying variables between cells."""
    source = examples()["Exponential decay"].replace(
        "half_life = 4.0", "half_life = 6.0"
    )
    result = json.loads(run_cell(source))
    assert "Fitted half-life 6 h" in result["messages"]
    fresh = json.loads(run_cell("print('tc' in globals())"))
    assert fresh["messages"] == "False\n"
    assert not fresh["plots"]
    assert not fresh["tables"]


def test_playground_failure() -> None:
    """Tracebacks reach the web worker without being converted to plot data."""
    with pytest.raises(ValueError, match="bad sample"):
        run_cell("raise ValueError('bad sample')")
