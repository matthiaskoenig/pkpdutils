"""Actionable messages for features with optional scientific backends."""

from importlib.util import find_spec


def require_scipy(extra: str = "stats") -> None:
    """Check availability before entering an optional numerical routine."""
    if find_spec("scipy") is None:
        raise ImportError(
            f"This calculation needs SciPy. Install 'pkpdutils[{extra}]' "
            "or 'pkpdutils[all]'."
        )
