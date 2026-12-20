"""Oral caffeine exposure"""

from pkpdutils import Dose, Route, Timecourse, nca_single

tc = Timecourse(
    time=[0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24],
    value=[0.9, 1.7, 2.6, 2.9, 2.8, 2.5, 2.2, 1.6, 1.2, 0.6, 0.1],
    time_unit="hr",
    unit="mg/l",
    substance="caffeine",
    dose=Dose(amount=100, unit="mg", route=Route.ORAL),
)

result = nca_single(tc)
q = result.to_quantities()
print(f"Peak {q['cmax']:.3g~P} at {q['tmax']:.3g~P}")
print(f"Area to last sample {q['auc_last']:.4g~P}")
