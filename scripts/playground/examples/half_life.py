"""Exponential decay"""

import numpy as np

from pkpdutils import MonoExp, Timecourse, fit_timecourse

half_life = 4.0  # hours
time = np.arange(0, 25, 2)
concentration = 12 * 2 ** (-time / half_life)
tc = Timecourse(time=time, value=concentration, time_unit="hr", unit="mg/l")
result = fit_timecourse(MonoExp(), tc)
print(f"Fitted half-life {result.to_quantities()['thalf']:.3g~P}")
