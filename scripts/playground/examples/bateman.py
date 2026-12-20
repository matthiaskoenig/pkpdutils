"""Oral absorption and elimination"""

from pkpdutils import Bateman, FitOptions, Timecourse, fit_timecourse

tc = Timecourse(
    time=[0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24],
    value=[3.7, 5.5, 7.3, 7.5, 6.8, 5.7, 4.7, 2.9, 1.6, 0.65, 0.03],
    time_unit="hr",
    unit="mg/l",
)

result = fit_timecourse(
    Bateman(), tc, options=FitOptions(seed=4, n_starts=3, n_workers=1)
)
print(result.to_dataframe().T)
