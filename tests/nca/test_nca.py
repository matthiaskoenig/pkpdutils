import os

import numpy as np
import pytest

from pkpdutils import Dose, Dosing, Route, Timecourse, Timecourses
from pkpdutils.nca import (
    AUCMethod,
    C0Method,
    Kind,
    NCAOptions,
    NCAResult,
    TerminalMethod,
    TerminalPhase,
    nca,
    nca_single,
)
from pkpdutils.nca.nca import chunk_bounds, run_rows
from pkpdutils.parallel import resolve_workers

K, C0 = 0.5, 10.0
T_DENSE = np.linspace(0, 20, 401)
# frozen model, a module level singleton keeps it out of the argument defaults (B008)
IV_DOSE = Dose(amount=100, unit="mg", route=Route.IV_BOLUS)


def iv_timecourse(dose: Dose | None = IV_DOSE) -> Timecourse:
    t = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12])
    return Timecourse(
        time=t,
        value=C0 * np.exp(-K * t),
        time_unit="hr",
        unit="mg/l",
        dose=dose,
        substance="x",
    )


def oral_timecourse(ka: float = 2.0) -> Timecourse:
    t = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])
    c = C0 * ka / (ka - K) * (np.exp(-K * t) - np.exp(-ka * t))
    return Timecourse(
        time=t,
        value=c,
        time_unit="hr",
        unit="mg/l",
        dose=Dose(amount=100, unit="mg", route=Route.ORAL),
        substance="x",
    )


def test_single_iv_bolus_analytic() -> None:
    result = nca_single(iv_timecourse(), options=NCAOptions(auc_method=AUCMethod.LOG))
    assert isinstance(result, NCAResult)
    assert result.sample_dims == ()
    q = result.to_quantities()
    assert q["lambda_z"].magnitude == pytest.approx(K)
    assert str(q["lambda_z"].units) == "1 / hour"
    assert q["thalf"].magnitude == pytest.approx(np.log(2) / K)
    assert q["c0"].magnitude == pytest.approx(C0)
    # with the log rule and the back extrapolated C0, AUC(0-inf) is exact: c0/k
    assert q["auc_inf_obs"].magnitude == pytest.approx(C0 / K, rel=1e-6)
    assert q["auc_inf_pred"].magnitude == pytest.approx(C0 / K, rel=1e-6)
    assert q["aumc_inf"].magnitude == pytest.approx(C0 / K**2, rel=1e-6)
    assert q["mrt"].magnitude == pytest.approx(1 / K, rel=1e-6)
    assert q["cl"].magnitude == pytest.approx(100 / (C0 / K))
    assert str(q["cl"].units) == "liter / hour"
    assert q["vz"].magnitude == pytest.approx(100 / C0)
    assert str(q["vz"].units) == "liter"
    assert q["vss"].magnitude == pytest.approx(100 / C0, rel=1e-6)
    assert q["auc_inf_dn"].magnitude == pytest.approx(C0 / K / 100)
    assert "cl_f" not in result and "vz_f" not in result
    assert result.flags() == []


def test_c0_first_value() -> None:
    result = nca_single(
        iv_timecourse(), options=NCAOptions(c0_method=C0Method.FIRST_VALUE)
    )
    assert result.to_quantities()["c0"].magnitude == pytest.approx(
        C0 * np.exp(-K * 0.25)
    )


def test_single_oral_names_and_flags() -> None:
    tc = oral_timecourse()
    result = nca_single(tc)
    q = result.to_quantities()
    assert (
        "cl_f" in result
        and "vz_f" in result
        and "vss" not in result
        and "c0" not in result
    )
    assert q["lambda_z"].magnitude == pytest.approx(K, rel=0.02)
    assert q["tmax"].magnitude == pytest.approx(tc.time[np.argmax(tc.value)])
    assert q["cmax"].magnitude == pytest.approx(tc.value.max())
    assert q["tlast"].magnitude == 24.0
    assert q["clast"].magnitude == pytest.approx(tc.value[-1])
    assert 0 < q["tmax_half"].magnitude < q["tmax"].magnitude
    assert q["auc_extrap_fraction"].magnitude < 0.2
    assert result.flags() == []
    assert q["lambda_z_n_points"].magnitude >= 3


def test_extrapolation_flag_and_positive_slope() -> None:
    t = np.array([1, 2, 3, 4, 5.0])
    rising = Timecourse(
        time=t, value=[1, 1.2, 1.5, 1.9, 2.5], time_unit="hr", unit="mg/l"
    )
    result = nca_single(
        rising, options=NCAOptions(terminal=TerminalPhase(exclude_cmax=False))
    )
    assert "POSITIVE_SLOPE" in result.flags()
    assert np.isnan(result.to_quantities()["lambda_z"].magnitude)
    assert np.isnan(result.to_quantities()["auc_inf_obs"].magnitude)
    truncated = Timecourse(
        time=[0.5, 1, 2, 3, 4], value=[2, 5, 4.5, 4, 3.6], time_unit="hr", unit="mg/l"
    )
    flags = nca_single(truncated).flags()
    assert "EXTRAPOLATION_HIGH" in flags


def test_too_few_points_and_no_max() -> None:
    short = Timecourse(time=[1, 2, 3], value=[1, 3, 2], time_unit="hr", unit="mg/l")
    result = nca_single(short)
    assert "TOO_FEW_POINTS" in result.flags()
    assert np.isnan(result.to_quantities()["thalf"].magnitude)
    assert not np.isnan(result.to_quantities()["auc_last"].magnitude)
    still_rising = Timecourse(
        time=[1, 2, 3, 4], value=[1, 2, 3, 4], time_unit="hr", unit="mg/l"
    )
    assert "NO_MAX" in nca_single(still_rising).flags()


def test_no_absorption_flag_only_for_oral() -> None:
    assert (
        "NO_ABSORPTION"
        in nca_single(
            iv_timecourse(dose=Dose(amount=100, unit="mg", route=Route.ORAL))
        ).flags()
    )
    assert "NO_ABSORPTION" not in nca_single(iv_timecourse()).flags()


def test_no_data_sample() -> None:
    tc = Timecourse(
        time=[0, 1, 2], value=[np.nan, np.nan, 1.0], time_unit="hr", unit="mg/l"
    )
    result = nca_single(tc)
    assert result.flags() == ["NO_DATA"]
    assert np.isnan(result.to_quantities()["cmax"].magnitude)


@pytest.mark.parametrize("c0_method", list(C0Method))
def test_a_single_time_point_batch_is_no_data_and_never_raises(
    c0_method: C0Method,
) -> None:
    # a one point curve leaves `bolus_c0` no second point to regress through,
    # and the back extrapolation used to read it anyway: `np.where` guards the
    # value of `tp[:, 1]` and not the read, so a packed array one column wide
    # raised `IndexError` under the default method while `FIRST_VALUE` and
    # `NONE` already returned `NaN`. The row is `NO_DATA` whichever method is
    # asked for, so every method has to agree on `NaN` rather than one of them
    # crashing. `Timecourse` refuses a single point, so only a batch reaches
    # this, which is right: one subject of an event table with a single sample
    # must not refuse the whole batch.
    batch = Timecourses.from_arrays(
        time=np.array([2.0]),
        values=np.array([[8.0]]),
        time_unit="hr",
        unit="mg/l",
        dose=IV_DOSE,
        dims=("individual",),
    )
    result = nca(batch, options=NCAOptions(c0_method=c0_method))
    flags = result.flag_table()
    assert flags["NO_DATA"].tolist() == [True]
    others = [c for c in flags.columns if c != "NO_DATA"]
    assert not flags[others].to_numpy().any()
    for name in ("c0", "cmax", "auc_last"):
        assert np.isnan(float(result[name].values[0])), name


def test_lloq_handling() -> None:
    t = np.array([0.5, 1, 2, 4, 8, 12, 24])
    c = np.array([0.05, 2.0, 4.0, 3.0, 1.5, 0.5, 0.05])
    tc = Timecourse(time=t, value=c, time_unit="hr", unit="mg/l")
    nan = nca_single(tc, options=NCAOptions(lloq=0.1, auc_method=AUCMethod.LINEAR))
    assert "BLQ_TRUNCATED" in nan.flags()
    assert nan.to_quantities()["tlast"].magnitude == 12.0
    zero = nca_single(
        tc,
        options=NCAOptions(
            lloq=0.1, auc_method=AUCMethod.LINEAR, blq="zero_before_tmax"
        ),
    )
    # the first point becomes 0 and adds the triangle 0.5*(0+2)*0.5 to the area
    assert zero.to_quantities()["auc_last"].magnitude == pytest.approx(
        nan.to_quantities()["auc_last"].magnitude + 0.5 * 2.0 * 0.5
    )


def test_infusion_mrt_correction() -> None:
    # the grid starts at 0 so that both curves have the same areas: an IV bolus
    # curve starting after 0 gets the back extrapolated C0 inserted at t = 0,
    # which moves its MRT by itself (2.0 instead of the raw 1 + 1/K = 3.0)
    t = np.array([0, 1, 2, 4, 6, 8, 12.0])
    c = C0 * np.exp(-K * t)
    bolus = Timecourse(
        time=t,
        value=c,
        time_unit="hr",
        unit="mg/l",
        dose=Dose(amount=100, unit="mg", route=Route.IV_BOLUS),
    )
    infusion = Timecourse(
        time=t,
        value=c,
        time_unit="hr",
        unit="mg/l",
        dose=Dose(amount=100, unit="mg", route=Route.IV_INFUSION, duration=1.0),
    )
    mrt_bolus = nca_single(bolus).to_quantities()["mrt"].magnitude
    mrt_inf = nca_single(infusion).to_quantities()["mrt"].magnitude
    assert mrt_inf == pytest.approx(mrt_bolus - 0.5)


def test_dose_per_bodyweight_units() -> None:
    tc = iv_timecourse(dose=Dose(amount=2, unit="mg/kg", route=Route.IV_BOLUS))
    q = nca_single(tc).to_quantities()
    assert str(q["cl"].units) == "liter / hour / kilogram"
    assert str(q["vz"].units) == "liter / kilogram"


def test_dose_time_shifts_time_axis() -> None:
    tc = iv_timecourse()
    shifted = tc.model_copy(
        update={
            "time": tc.time + 10.0,
            "dosing": Dosing.single(tc.dose.model_copy(update={"time": 10.0}))
            if tc.dose
            else None,
        }
    )
    a = nca_single(tc).to_quantities()
    b = nca_single(shifted).to_quantities()
    assert b["tmax"].magnitude == pytest.approx(a["tmax"].magnitude)
    assert b["auc_last"].magnitude == pytest.approx(a["auc_last"].magnitude)


def test_batch_equals_loop_over_singles() -> None:
    curves = [oral_timecourse(ka) for ka in (1.0, 2.0, 4.0)] + [
        Timecourse(
            time=[0.5, 1, 2, 4, 8],
            value=[1, 2, 1.5, np.nan, 0.5],
            time_unit="hr",
            unit="mg/l",
            dose=Dose(amount=100, unit="mg", route=Route.ORAL),
            substance="x",
        )
    ]
    batch = Timecourses.from_timecourses(curves, dim="individual")
    result = nca(batch)
    assert result.sample_dims == ("individual",)
    for i, tc in enumerate(curves):
        single = nca_single(tc)
        for name in result.parameters:
            a = float(result[name].values[i])
            b = single.to_quantities()[name].magnitude
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b), name
        assert (
            result.flags(individual=result.ds["individual"].values[i]) == single.flags()
        )


def test_batch_two_sample_dims_and_workers() -> None:
    time = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12])
    ks = np.array([0.3, 0.5, 0.8])
    doses = np.array([50.0, 100.0])
    values = (
        doses[:, None, None] / 10 * np.exp(-ks[None, :, None] * time[None, None, :])
    )
    batch = Timecourses.from_arrays(
        time,
        values,
        time_unit="hr",
        unit="mg/l",
        dims=("dose", "k"),
        coords={"dose": doses, "k": ks},
        dose={"amount": np.broadcast_to(doses[:, None], (2, 3)), "unit": "mg"},
        route=Route.IV_BOLUS,
    )
    serial = nca(batch, options=NCAOptions(auc_method=AUCMethod.LOG))
    assert serial.sample_dims == ("dose", "k")
    np.testing.assert_allclose(
        serial["lambda_z"].values, np.broadcast_to(ks, (2, 3)), rtol=1e-6
    )
    np.testing.assert_allclose(
        serial["cl"].values, np.broadcast_to(ks * 10, (2, 3)), rtol=1e-6
    )
    parallel = nca(batch, options=NCAOptions(auc_method=AUCMethod.LOG, n_workers=2))
    for name in serial.parameters:
        np.testing.assert_allclose(
            parallel[name].values, serial[name].values, equal_nan=True
        )
    np.testing.assert_array_equal(parallel["flags"].values, serial["flags"].values)


def test_cmax_half_only_for_oral() -> None:
    no_dose = Timecourse(
        time=[0.5, 1, 2, 4, 8], value=[1, 2, 1.5, 1.0, 0.5], time_unit="hr", unit="mg/l"
    )
    result = nca_single(no_dose)
    assert "cmax_half" not in result and "tmax_half" not in result
    oral = nca_single(oral_timecourse())
    assert "cmax_half" in oral and "tmax_half" in oral
    iv = nca_single(iv_timecourse())
    assert "cmax_half" not in iv and "tmax_half" not in iv


def test_chunking_matches_one_chunk() -> None:
    curves = [oral_timecourse(ka) for ka in (0.8, 1.0, 2.0, 4.0, 6.0)]
    batch = Timecourses.from_timecourses(curves, dim="individual")
    one = nca(batch, options=NCAOptions(chunk_rows=5000))
    chunked = nca(batch, options=NCAOptions(chunk_rows=2))
    parallel = nca(batch, options=NCAOptions(n_workers=2, chunk_rows=2))
    for other in (chunked, parallel):
        for name in one.parameters:
            np.testing.assert_allclose(
                other[name].values, one[name].values, equal_nan=True
            )
        np.testing.assert_array_equal(other["flags"].values, one["flags"].values)


def bolus_batch(n_rows: int, seed: int = 3) -> Timecourses:
    t = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12])
    k = np.random.default_rng(seed).uniform(0.05, 0.5, size=n_rows)[:, None]
    return Timecourses.from_arrays(
        t,
        C0 * np.exp(-k * t[None, :]),
        time_unit="hr",
        unit="mg/l",
        dims=("individual",),
        dose=IV_DOSE,
        substance="x",
    )


def assert_same_result(a: NCAResult, b: NCAResult) -> None:
    assert set(a.ds.data_vars) == set(b.ds.data_vars)
    for variable in a.ds.data_vars:
        name = str(variable)
        np.testing.assert_allclose(
            a[name].to_numpy(), b[name].to_numpy(), equal_nan=True, err_msg=name
        )


def test_automatic_workers_match_serial_on_a_large_batch() -> None:
    # 30 000 rows is above the threshold of `resolve_workers`, so `n_workers=None`
    # runs the chunks in the shared thread pool
    batch = bolus_batch(30_000)
    options = NCAOptions(auc_method=AUCMethod.LOG)
    assert resolve_workers(options.n_workers, batch.n_samples) == max(
        1, min(os.process_cpu_count() or 1, 8)
    )
    serial = nca(batch, options=options.model_copy(update={"n_workers": 1}))
    assert_same_result(nca(batch, options=options), serial)
    assert_same_result(
        nca(batch, options=options.model_copy(update={"n_workers": 4})), serial
    )


def test_workers_match_serial_on_a_mixed_batch_in_small_chunks() -> None:
    # every chunk carries one row, so the workers see single dose and multiple
    # dose chunks with different variables (`merge_rows`)
    t = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 20, 24.0])
    curves: list[Timecourse] = []
    for index in range(6):
        if index % 2:
            dosing = Dosing.regimen(IV_DOSE, 12.0, 3)
            value = np.zeros_like(t)
            for start in dosing.times:
                value += np.where(t >= start, C0 * np.exp(-K * (t - start)), 0.0)
        else:
            dosing = Dosing.single(IV_DOSE)
            value = C0 * np.exp(-K * t) * (1.0 + 0.1 * index)
        curves.append(
            Timecourse(
                time=t,
                value=value,
                time_unit="hr",
                unit="mg/l",
                dosing=dosing,
                substance="x",
                label=f"s{index}",
            )
        )
    batch = Timecourses.from_timecourses(curves)
    options = NCAOptions(auc_method=AUCMethod.LOG)
    whole = nca(batch, options=options)
    assert whole["n_doses"].to_numpy().tolist() == [1.0, 3.0, 1.0, 3.0, 1.0, 3.0]
    split = nca(
        batch, options=options.model_copy(update={"n_workers": 3, "chunk_rows": 1})
    )
    assert_same_result(split, whole)


def test_effect_kind() -> None:
    t = np.array([0, 1, 2, 4, 6, 8.0])
    e = np.array([10, 14, 20, 16, 12, 10.0])
    tc = Timecourse(time=t, value=e, time_unit="hr", unit="mmHg", substance="effect")
    result = nca_single(tc, options=NCAOptions(kind=Kind.EFFECT, effect_threshold=15.0))
    q = result.to_quantities()
    assert q["e0"].magnitude == 10.0
    assert q["emax_obs"].magnitude == 20.0 and q["temax"].magnitude == 2.0
    assert q["auec_last"].magnitude == pytest.approx(np.trapezoid(e, t))
    assert q["auec_baseline"].magnitude == pytest.approx(np.trapezoid(e - 10, t))
    assert q["emax_baseline"].magnitude == 10.0
    # above 15 from t=1+1/6 (linear between (1,14),(2,20): 14 + 6 dt = 15) to
    # t=4.5 (between (4,16),(6,12): 16 - 2 dt = 15)
    assert q["time_above"].magnitude == pytest.approx(4.5 - (1 + 1 / 6))
    assert "lambda_z" not in result and "cl" not in result
    assert str(q["auec_last"].units) == "hour * millimeter_Hg"


def test_terminal_manual_points() -> None:
    tc = oral_timecourse()
    options = NCAOptions(
        terminal=TerminalPhase(method=TerminalMethod.MANUAL, points=(8, 9, 10, 11))
    )
    q = nca_single(tc, options=options).to_quantities()
    slope, _ = np.polyfit(tc.time[8:], np.log(tc.value[8:]), 1)
    assert q["lambda_z"].magnitude == pytest.approx(-slope)
    assert q["lambda_z_n_points"].magnitude == 4


def test_run_rows_matches_nca_flags_and_shapes() -> None:
    tc = oral_timecourse()
    batch = Timecourses.from_timecourses([tc, tc])
    values = run_rows(
        batch.times,
        batch.values,
        dose_amount=batch.dose_amount,
        dose_time=batch.dose_time,
        dose_duration=batch.dose_duration,
        route=batch.route,
        options=NCAOptions(),
    )
    result = nca(batch)
    assert set(values) == {*result.parameters, "flags", "n"} - {"n"}
    for name in result.parameters:
        assert values[name].shape == (2,)
    np.testing.assert_array_equal(values["flags"], result["flags"].values)


def test_nca_keeps_sample_coordinates() -> None:
    time = np.array([0.5, 1, 2, 4, 8, 12, 24])
    values = np.stack([10 * np.exp(-0.2 * time), 12 * np.exp(-0.25 * time)])
    batch = Timecourses.from_arrays(
        time,
        values,
        time_unit="hr",
        unit="mg/l",
        dims=("individual",),
        coords={"individual": ["a", "b"], "period": ("individual", [1, 2])},
        dose={"amount": np.array([100.0, 100.0]), "unit": "mg"},
        route=Route.IV_BOLUS,
    )
    result = nca(batch)
    assert result.ds["period"].to_numpy().tolist() == [1, 2]
    sample = result.sample("auc_inf_obs", dim="individual")
    assert sample.coords["period"].tolist() == [1, 2]
    assert sample.labels is not None and sample.labels.tolist() == ["a", "b"]


def test_nca_analyses_a_sample_without_a_dose() -> None:
    # a batch of an exchange format may hold a subject whose dose records are
    # missing: its dose-independent parameters are computed on the times as
    # they are, only the dose-dependent ones stay NaN
    time = np.array([0.5, 1, 2, 4, 8, 12, 24])
    values = np.stack([C0 * np.exp(-K * time), 2 * C0 * np.exp(-K * time)])
    batch = Timecourses.from_arrays(
        time,
        values,
        time_unit="hr",
        unit="mg/l",
        dims=("individual",),
        coords={"individual": ["dosed", "undosed"]},
        dose={
            "amount": np.array([[100.0], [np.nan]]),
            "time": np.array([[0.0], [np.nan]]),
            "unit": "mg",
        },
        route=Route.IV_BOLUS,
    )
    result = nca(batch)
    cmax = result["cmax"].to_numpy()
    assert cmax == pytest.approx([C0 * np.exp(-K * 0.5), 2 * C0 * np.exp(-K * 0.5)])
    np.testing.assert_allclose(
        result["lambda_z"].to_numpy(), [K, K], rtol=1e-6, atol=1e-9
    )
    cl = result["cl"].to_numpy()
    assert np.isfinite(cl[0]) and np.isnan(cl[1])
    assert np.isfinite(result["c0"].to_numpy()).all()  # C0 needs no dose
    assert not result.flag_table()["NO_DATA"].any()


def test_nca_rejects_coordinate_named_like_a_variable() -> None:
    time = np.array([0.5, 1, 2, 4, 8, 12, 24])
    values = np.stack([10 * np.exp(-0.2 * time), 12 * np.exp(-0.25 * time)])
    batch = Timecourses.from_arrays(
        time,
        values,
        time_unit="hr",
        unit="mg/l",
        dims=("individual",),
        coords={"individual": ["a", "b"], "n": ("individual", [1, 2])},
        dose={"amount": np.array([100.0, 100.0]), "unit": "mg"},
        route=Route.IV_BOLUS,
    )
    with pytest.raises(ValueError, match="collides"):
        nca(batch)


def multiple_dose_batch() -> Timecourses:
    """Two bolus curves of three doses every 12 h."""
    t = np.arange(0.0, 36.5, 0.5)
    c = sum(np.where(t >= s, C0 * np.exp(-K * (t - s)), 0.0) for s in (0.0, 12.0, 24.0))
    protocol = Dosing.regimen(IV_DOSE, interval=12.0, n_doses=3)
    return Timecourses.from_timecourses(
        [
            Timecourse(
                time=t,
                value=factor * c,
                time_unit="hr",
                unit="mg/l",
                dosing=protocol,
                label=label,
            )
            for label, factor in (("a", 1.0), ("b", 1.2))
        ]
    )


@pytest.mark.parametrize("dim", ["interval", "candidate"])
def test_nca_rejects_a_name_of_the_batch_that_is_a_dimension_of_the_result(
    dim: str,
) -> None:
    """A coordinate or a sample dimension named like `interval` or `candidate` is rejected (#72).

    Without the check the coordinate was silently replaced by the interval
    numbers, and a sample dimension named `interval` silently lost its labels
    and laid the per-interval variables out over `(interval, interval)`.
    """
    if dim == "interval":
        batch, options = multiple_dose_batch(), NCAOptions()
    else:
        batch = iv_timecourse().to_batch(dim="individual", label="a")
        options = NCAOptions(terminal=TerminalPhase(keep_candidates=True))
    reference = nca(batch, options=options)
    extra = {str(d) for d in reference.ds.dims} - set(reference.sample_dims)
    assert extra == {dim}
    labels = np.arange(batch.n_samples, dtype=np.float64)
    labelled = Timecourses(batch.ds.assign_coords({dim: ("individual", labels)}))
    with pytest.raises(
        ValueError,
        match=rf"coordinate \['{dim}'\] of the batch collides with a dimension",
    ):
        nca(labelled, options=options)
    renamed = Timecourses(batch.ds.rename({"individual": dim}))
    with pytest.raises(
        ValueError, match=rf"sample dimension \['{dim}'\] collides with a dimension"
    ):
        nca(renamed, options=options)
    # a batch whose result does not carry the dimension keeps the coordinate
    single = iv_timecourse().to_batch(dim="individual", label="a")
    kept = nca(Timecourses(single.ds.assign_coords({dim: ("individual", [7.0])})))
    assert kept.ds[dim].dims == ("individual",)
    assert float(kept.ds[dim].values[0]) == 7.0


def test_a_partial_area_named_like_a_dimension_of_the_result_raises() -> None:
    options = NCAOptions(partial_aucs={"interval": (0.0, 12.0)})
    with pytest.raises(ValueError, match="carry the name of a variable"):
        nca(multiple_dose_batch(), options=options)


def test_last_n_after_the_maximum_end_to_end() -> None:
    # B18: the analysis of a curve whose maximum is not its first point
    t = np.array([0.5, 1, 2, 4, 8, 12, 24.0])
    c = np.array([1.2, 2.5, 2.1, 1.3, 0.5, 0.2, 0.05])
    tc = Timecourse(time=t, value=c, time_unit="hr", unit="mg/l")
    result = nca_single(
        tc,
        options=NCAOptions(
            terminal=TerminalPhase(
                method=TerminalMethod.LAST_N, n_points=7, exclude_cmax=True
            )
        ),
    )
    assert float(result["lambda_z_n_points"]) == 5
    assert float(result["lambda_z_t_first"]) >= 2.0


def test_zero_dose_gives_nan_dose_parameters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # B19: a placebo arm is encoded as a dose of 0; `cl = 0` and
    # `auc_inf_dn = inf` are plausible looking numbers which are not quantities
    zero = Dose(amount=0.0, unit="mg", route=Route.IV_BOLUS)
    with caplog.at_level("DEBUG", logger="pkpdutils.nca.nca"):
        q = nca_single(iv_timecourse(zero)).to_quantities()
    for name in ("cl", "vz", "vss", "auc_inf_dn", "cmax_dn"):
        assert np.isnan(q[name].magnitude), name
    assert np.isfinite(q["auc_inf_obs"].magnitude)
    assert any("dose" in record.message for record in caplog.records)
    oral = nca_single(
        Timecourse(
            time=np.array([0.5, 1, 2, 4, 8.0]),
            value=np.array([1.2, 2.5, 2.1, 1.3, 0.5]),
            time_unit="hr",
            unit="mg/l",
            dose=Dose(amount=0.0, unit="mg", route=Route.ORAL),
        )
    ).to_quantities()
    assert np.isnan(oral["cl_f"].magnitude) and np.isnan(oral["vz_f"].magnitude)


def effect_timecourse() -> Timecourse:
    return Timecourse(
        time=np.array([0.0, 1, 2, 4, 8]),
        value=np.array([0.0, 5.0, 4.0, 2.0, 1.0]),
        time_unit="hr",
        unit="dimensionless",
    )


def test_effect_applies_lloq_and_blq() -> None:
    # B21: `lloq` and `blq` were accepted and silently discarded for effects
    result = nca_single(
        effect_timecourse(), options=NCAOptions(kind=Kind.EFFECT, lloq=1.5)
    )
    # the values 0 and 1 are below the limit and drop out: the linear area of
    # (1, 5), (2, 4), (4, 2) is 4.5 + 6
    assert float(result["auec_last"]) == pytest.approx(10.5)
    assert float(result["e0"]) == pytest.approx(5.0)
    assert result.flags() == ["BLQ_TRUNCATED"]


def test_effect_area_is_linear_whatever_the_auc_method() -> None:
    for method in AUCMethod:
        options = NCAOptions(kind=Kind.EFFECT, auc_method=method)
        assert float(nca_single(effect_timecourse(), options=options)["auec_last"]) == (
            pytest.approx(19.0)
        )


@pytest.mark.parametrize(
    ("n_rows", "n_chunks"), [(0, 1), (1, 1), (10, 1), (10, 3), (10, 10), (7, 4)]
)
def test_chunk_bounds_cuts_as_array_split(n_rows: int, n_chunks: int) -> None:
    # B1 (F5): the chunks are contiguous ranges, so a chunk of the batch is a
    # view and not a copy; the cuts are the ones `np.array_split` makes
    rows = np.arange(n_rows)
    bounds = chunk_bounds(n_rows, n_chunks)
    expected = np.array_split(rows, n_chunks)
    assert len(bounds) == n_chunks
    assert bounds[-1][1] == n_rows
    for (start, stop), part in zip(bounds, expected, strict=True):
        np.testing.assert_array_equal(rows[start:stop], part)


def test_lambda_z_span_on_an_analytic_curve() -> None:
    # C(t) = 10 exp(-0.5 t) sampled to 12 hr: the window runs from 0.5 hr to
    # 12 hr and the half-life is ln(2)/0.5, so the span is (12 - 0.5) / thalf
    result = nca_single(iv_timecourse())
    q = result.to_quantities()
    assert q["lambda_z_t_first"].magnitude == pytest.approx(0.5)
    assert q["lambda_z_t_last"].magnitude == pytest.approx(12.0)
    assert str(q["lambda_z_t_last"].units) == "hour"
    assert q["lambda_z_span"].magnitude == pytest.approx(11.5 / (np.log(2) / K))
    assert str(q["lambda_z_span"].units) == "dimensionless"
    assert "SPAN_LOW" not in result.flags()


def test_span_low_flag_on_a_short_terminal_phase() -> None:
    # four points over one half-life: the span is 1 and below the limit of 2
    thalf = np.log(2) / K
    t = np.array([0.0, thalf / 3, 2 * thalf / 3, thalf])
    tc = Timecourse(
        time=t,
        value=C0 * np.exp(-K * t),
        time_unit="hr",
        unit="mg/l",
        dose=IV_DOSE,
        substance="x",
    )
    result = nca_single(
        tc, options=NCAOptions(terminal=TerminalPhase(exclude_cmax=False))
    )
    assert result.to_quantities()["lambda_z_span"].magnitude == pytest.approx(1.0)
    assert "SPAN_LOW" in result.flags()


def test_span_is_nan_without_a_terminal_phase() -> None:
    tc = Timecourse(
        time=[0.0, 1.0, 2.0],
        value=[1.0, 2.0, 3.0],
        time_unit="hr",
        unit="mg/l",
        dose=IV_DOSE,
        substance="x",
    )
    result = nca_single(tc)
    q = result.to_quantities()
    assert np.isnan(q["lambda_z_span"].magnitude)
    assert np.isnan(q["lambda_z_t_last"].magnitude)
    assert "SPAN_LOW" not in result.flags()


def test_a_batch_of_no_samples_with_a_dose() -> None:
    # every selection and every filter can leave a batch without a sample, and
    # the width of its dosing protocol is then carried by arrays of no rows,
    # whose `reshape(0, -1)` is ambiguous (`is_multiple_dose`,
    # `reference_dose`): the analysis reports the empty column of every
    # variable rather than raising
    t = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 12])
    empty = Timecourses.from_arrays(
        t,
        np.zeros((0, t.size)),
        time_unit="hr",
        unit="mg/l",
        dims=("subject",),
        coords={"subject": np.array([], dtype=object)},
        dose=IV_DOSE,
    )
    assert empty.n_samples == 0
    result = nca(empty)
    assert result.ds.sizes["subject"] == 0
    for name in ("auc_last", "cmax", "cl", "vz", "flags"):
        assert result.ds[name].to_numpy().shape == (0,), name


def test_terminal_window_is_independent_of_concentration_unit() -> None:
    t = np.linspace(0, 1200, 3001)
    c = 1e-5 * (np.exp(-0.001 * t) - np.exp(-0.05 * t)) + 2e-6 * np.exp(-0.0021 * t)
    for factor, unit in [(1.0, "mM"), (1e3, "µM"), (1e6, "nmol/l")]:
        result = nca_single(
            Timecourse(
                time=t, value=c * factor, time_unit="min", unit=unit, substance="x"
            )
        )
        assert int(result.ds.lambda_z_n_points) == 2304
        assert float(result.ds.lambda_z) == pytest.approx(
            0.00109136883564263, rel=1e-11
        )
        assert float(result.ds.lambda_z_r2_adj) <= 1.0
