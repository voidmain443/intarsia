"""Distributions, arrivals and calendars against scipy and hand-computed values."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim

stats = pytest.importorskip("scipy.stats")  # the oracle of nearly every test here

GRID = np.linspace(0.001, 0.999, 401)

# (distribution, scipy oracle)
CASES = [
    (sim.uniform("1min", "3min"), stats.uniform(60, 120)),
    (sim.exponential("5min"), stats.expon(scale=300)),
    (sim.exponential(rate="12/h"), stats.expon(scale=300)),
    (sim.normal("10min", "2min"), stats.truncnorm(-5, np.inf, loc=600, scale=120)),
    (sim.normal("1min", "2min"), stats.truncnorm(-0.5, np.inf, loc=60, scale=120)),
    (sim.lognormal("2min", 0.6), stats.lognorm(0.6, scale=120)),
    (sim.gamma(4, "30s"), stats.gamma(4, scale=30)),
    (sim.gamma(0.5, "30s"), stats.gamma(0.5, scale=30)),
    (sim.gamma(mean="2min", std="1min"), stats.gamma(4, scale=30)),
    (sim.gamma(250.0, 2.0), stats.gamma(250.0, scale=2.0)),
]
IDS = [repr(d) for d, _ in CASES]


@pytest.mark.parametrize(("dist", "oracle"), CASES, ids=IDS)
def test_quantiles_and_moments_match_scipy(dist: sim.Distribution, oracle: object) -> None:
    np.testing.assert_allclose(dist.quantile(GRID), oracle.ppf(GRID), rtol=2e-6, atol=1e-9)  # type: ignore[attr-defined]
    assert dist.mean() == pytest.approx(oracle.mean(), rel=1e-9)  # type: ignore[attr-defined]
    assert dist.std() == pytest.approx(oracle.std(), rel=1e-9)  # type: ignore[attr-defined]


@pytest.mark.parametrize(("dist", "oracle"), CASES, ids=IDS)
def test_samples_follow_the_distribution(dist: sim.Distribution, oracle: object) -> None:
    sample = dist.sample(7, 40_000)
    assert sample.shape == (40_000,)
    assert (sample >= 0).all()
    assert stats.kstest(sample, oracle.cdf).pvalue > 0.001  # type: ignore[attr-defined]
    assert sample.mean() == pytest.approx(dist.mean(), rel=0.03)
    assert sample.std() == pytest.approx(dist.std(), rel=0.05)
    np.testing.assert_array_equal(sample, dist.sample(7, 40_000))  # same seed, same sample
    assert not np.array_equal(sample, dist.sample(8, 40_000))
    assert pickle.loads(pickle.dumps(dist)) == dist
    assert hash(dist) == hash(pickle.loads(pickle.dumps(dist)))


def test_constant_empirical_mixture_shift() -> None:
    assert sim.constant("90s").sample(1, 3).tolist() == [90.0, 90.0, 90.0]
    assert (sim.constant("90s").mean(), sim.constant("90s").std()) == (90.0, 0.0)

    observed = [60.0, 120.0, 120.0, 600.0]
    emp = sim.empirical(observed)
    assert emp.mean() == pytest.approx(np.mean(observed))
    assert emp.std() == pytest.approx(np.std(observed))
    drawn = emp.sample(3, 20_000)
    assert set(drawn.tolist()) == set(observed)
    assert (drawn == 120.0).mean() == pytest.approx(0.5, abs=0.02)
    smooth = sim.empirical(["1min", "2min", "10min"], smooth=True).sample(3, 1000)
    assert 60 <= smooth.min() < smooth.max() <= 600
    assert len(set(smooth.tolist())) > 900

    mix = sim.mixture((0.8, sim.exponential("1min")), (0.2, sim.constant("1h")))
    assert mix.mean() == pytest.approx(0.8 * 60 + 0.2 * 3600)
    second = 0.8 * 2 * 60**2 + 0.2 * 3600**2
    assert mix.std() == pytest.approx(np.sqrt(second - mix.mean() ** 2))
    sample = mix.sample(5, 50_000)
    assert (sample == 3600).mean() == pytest.approx(0.2, abs=0.01)
    assert sample.mean() == pytest.approx(mix.mean(), rel=0.03)

    shifted = sim.exponential("1min").shifted("30s")
    assert shifted.mean() == pytest.approx(90)
    assert shifted.sample(1, 1000).min() >= 30
    scaled = sim.lognormal("2min", 0.6).scaled(0.5)
    assert scaled.mean() == pytest.approx(sim.lognormal("1min", 0.6).mean())
    assert scaled == sim.lognormal("1min", 0.6)


def test_lognormal_parameterizations_agree() -> None:
    d = sim.lognormal(mean="10min", std="5min")
    assert (d.mean(), d.std()) == pytest.approx((600, 300))
    assert sim.lognormal(mean="10min", sigma=0.5).mean() == pytest.approx(600)
    assert sim.lognormal("2min", 0.6) == sim.lognormal(median="2min", sigma=0.6)


def test_human_strings_and_errors() -> None:
    assert sim.exponential("5min") == sim.exponential(300) == sim.exponential(rate="12/h")
    assert sim.parse_rate("200/day") == pytest.approx(200 / 86_400)
    assert sim.parse_rate("2/h") == pytest.approx(2 / 3600)
    for bad in (lambda: sim.exponential("-5min"), lambda: sim.uniform("3min", "1min"),
                lambda: sim.gamma(-1, "1s"), lambda: sim.lognormal("2min", -0.1),
                lambda: sim.empirical([]), lambda: sim.parse_rate("fast")):  # fmt: skip
        with pytest.raises((ValueError, ia.IntarsiaError)):
            bad()


def test_categorical() -> None:
    cat = sim.categorical({"mobile": 0.7, "desktop": 0.3})
    values = cat.sample(1, 50_000)
    assert (values == "mobile").mean() == pytest.approx(0.7, abs=0.01)
    assert sim.categorical(["a", "b"]).probabilities == (0.5, 0.5)
    assert sim.categorical(["a", "b"], [3, 1]).probabilities == (0.75, 0.25)
    assert sim.bernoulli(0.2).sample(2, 50_000).mean() == pytest.approx(0.2, abs=0.01)
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.categorical({"a": -1.0, "b": 2.0})


def test_by_and_by_bins() -> None:
    rule = sim.by("device", mobile=0.2, desktop=0.5)
    assert rule.attribute == "device"
    assert sim.by("device", {"mobile": 0.2, "desktop": 0.5}) == rule
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.by_bins("amount", [10, 5], [1, 2, 3])
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.by_bins("amount", [10], [1, 2, 3])


# ---------------------------------------------------------------------- arrivals


def test_poisson_arrivals() -> None:
    times = sim.poisson("120/h").sample(50_000, start="2024-01-01", seed=1)
    assert times.dtype == np.dtype("datetime64[ns]")
    gaps = np.diff(times.view(np.int64)) / 1e9
    assert (gaps >= 0).all()
    assert stats.kstest(gaps, stats.expon(scale=30).cdf).pvalue > 0.001
    np.testing.assert_array_equal(
        times, sim.poisson("120/h").sample(50_000, start="2024-01-01", seed=1)
    )
    assert sim.poisson("120/h").mean_rate() == pytest.approx(1 / 30)
    assert sim.poisson("120/h").scaled(2) == sim.poisson("240/h")


def test_seasonal_arrivals_follow_the_pattern_and_keep_the_average_rate() -> None:
    hourly = [0.0] * 9 + [1.0] * 8 + [0.0] * 7  # 09:00-17:00 only
    weekdays = [1, 1, 1, 1, 1, 0, 0]
    arrivals = sim.poisson("100/day", hourly=hourly, weekdays=weekdays)
    times = arrivals.sample(40_000, start="2024-01-01", seed=2)  # a Monday
    hours = times.astype("datetime64[h]").astype(np.int64) % 24
    days = (times.astype("datetime64[D]").astype(np.int64) + 3) % 7
    assert ((hours >= 9) & (hours < 17)).all()
    assert (days < 5).all()
    span = (times[-1] - times[0]) / np.timedelta64(1, "D")
    assert 40_000 / span == pytest.approx(100, rel=0.03)  # the long-run average is the rate
    assert stats.chisquare(np.bincount(hours, minlength=24)[9:17]).pvalue > 0.001
    assert stats.chisquare(np.bincount(days, minlength=7)[:5]).pvalue > 0.001


def test_fixed_and_general_interarrival_times() -> None:
    times = sim.every("10min").sample(4, start="2024-01-01", seed=1)
    assert np.diff(times).astype("timedelta64[s]").astype(int).tolist() == [600, 600, 600]
    gaps = np.diff(
        sim.interarrival(sim.uniform("1min", "3min")).sample(20_000, start="2024-01-01", seed=1)
    )
    seconds = gaps / np.timedelta64(1, "s")
    assert 60 <= seconds.min() < seconds.max() <= 180
    assert seconds.mean() == pytest.approx(120, rel=0.02)


# ---------------------------------------------------------------------- calendars


def test_calendar_arithmetic() -> None:
    office = sim.business_hours("09:00", "17:00")
    assert office.hours_per_week == 40
    stamp = np.datetime64
    assert office.is_working(stamp("2024-01-01T10:00"))  # a Monday
    assert not office.is_working(stamp("2024-01-01T17:00"))
    assert not office.is_working(stamp("2024-01-06T10:00"))  # a Saturday
    assert office.next_working(stamp("2024-01-05T18:30")) == stamp("2024-01-08T09:00")
    assert office.next_working(stamp("2024-01-01T10:00")) == stamp("2024-01-01T10:00")
    # two hours of work starting Friday 16:00 end Monday 10:00
    assert office.add(stamp("2024-01-05T16:00"), "2h") == stamp("2024-01-08T10:00")
    assert office.add(stamp("2024-01-01T09:00"), "80h") == stamp("2024-01-12T17:00")
    assert office.add(stamp("2024-01-01T09:00"), 0) == stamp("2024-01-01T09:00")
    assert office.working_time(stamp("2024-01-05T16:00"), stamp("2024-01-08T10:00")) == 7200
    assert office.working_time(stamp("2024-01-01T00:00"), stamp("2024-01-15T00:00")) == 80 * 3600

    lunch = sim.business_hours("09:00", "17:00", lunch="12:00-13:00")
    assert lunch.hours_per_week == 35
    assert lunch.add(stamp("2024-01-01T11:30"), "1h") == stamp("2024-01-01T13:30")

    shifts = sim.calendar({"mon-fri": "08:00-16:00", "sat": ["09:00-12:00"]})
    assert shifts.hours_per_week == 43
    assert shifts.is_working(stamp("2024-01-06T10:00"))
    assert pickle.loads(pickle.dumps(shifts)) == shifts


def test_calendar_add_is_consistent_with_working_time() -> None:
    office = sim.business_hours("08:30", "17:15", lunch="12:00-12:45")
    rng = np.random.default_rng(1)
    starts = np.datetime64("2024-01-01") + rng.integers(0, 60 * 86_400, 500).astype(
        "timedelta64[s]"
    )
    work = rng.uniform(0, 100 * 3600, 500).round()
    begin = office.next_working(starts)
    done = office.add(starts, work)
    assert (done >= begin).all()
    np.testing.assert_allclose(office.working_time(begin, done), work, atol=1e-6)
    assert office.is_working(done - np.timedelta64(1, "ns"))[work > 0].all()


def test_calendar_errors() -> None:
    night = sim.business_hours("22:00", "06:00", days="mon-thu")  # a shift past midnight
    assert night.hours_per_week == 32
    assert night.is_working(np.datetime64("2024-01-02T03:00"))  # Tuesday, the Monday shift
    assert not night.is_working(np.datetime64("2024-01-01T03:00"))
    assert repr(night) == "Calendar(mon-thu 22:00-06:00)"
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.business_hours("09:00", "09:00")
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.calendar({"someday": "09:00-17:00"})
    with pytest.raises((ValueError, ia.IntarsiaError)):
        sim.calendar({})
