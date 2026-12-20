"""Concentration and effect"""

import numpy as np

from pkpdutils import Emax, FitOptions, fit

concentration = np.array([0.1, 0.3, 1, 3, 10, 30, 100])
effect = np.array([5, 6, 9, 16, 27, 37, 42])

result = fit(
    Emax(),
    concentration,
    effect,
    x_name="concentration",
    y_name="effect",
    x_unit="ng/ml",
    y_unit="mmHg",
    options=FitOptions(seed=1, n_starts=3, n_workers=1),
)
q = result.to_quantities()
print(f"Half-maximal effect at {q['ec50']:.3g~P}")
