from __future__ import annotations

import csv

import numpy as np
import pytest

from reorder import forecast, policy
from reorder.cli import main
from reorder.samples import SHAPES, WEEKLY, generate


def weekly_series(weeks: int = 20, base: float = 50.0) -> np.ndarray:
    return np.tile(WEEKLY * base, weeks)


def test_samples_have_every_shape_and_are_reproducible():
    a, b = generate(10, days=120, seed=4), generate(10, days=120, seed=4)
    assert {p.shape for p in a} == set(SHAPES)
    assert all(np.array_equal(x.sales, y.sales) for x, y in zip(a, b))
    assert all((p.sales >= 0).all() and 2 <= p.lead_time <= 10 for p in a)


def test_seasonal_naive_and_holt_winters_learn_a_weekly_rhythm():
    history = weekly_series()
    expected = np.tile(WEEKLY * 50, 2)
    assert np.allclose(forecast.seasonal_naive(history, 14), expected)
    assert forecast.wape(expected, forecast.holt_winters(history, 14)) < 0.05


def test_croston_handles_products_that_rarely_sell():
    history = np.zeros(140)
    history[::10] = 3  # three units every ten days: 0.3 a day
    rate = forecast.croston(history, 7)
    assert rate.shape == (7,) and 0.2 < rate[0] < 0.35


@pytest.mark.parametrize("method", list(forecast.METHODS))
def test_every_method_returns_the_horizon_and_never_negative(method):
    history = generate(1, days=200, seed=3)[0].sales
    out = forecast.METHODS[method](history, 10)
    assert out.shape == (10,) and (out >= 0).all()


def test_choose_picks_the_lowest_backtest_error():
    best, scores, errors = forecast.choose(weekly_series(30))
    assert scores[best] == min(scores.values()) and best in ("seasonal_naive", "holt_winters")
    assert errors.shape == (56,)


def test_wape():
    assert forecast.wape(np.array([10.0, 10.0]), np.array([12.0, 8.0])) == pytest.approx(0.2)
    assert forecast.wape(np.zeros(3), np.zeros(3)) == 0


def test_safety_stock_grows_with_uncertainty():
    history = weekly_series()
    calm = policy.target_level(history, "seasonal_naive", np.array([1.0, -1.0] * 25), 5)
    noisy = policy.target_level(history, "seasonal_naive", np.array([10.0, -10.0] * 25), 5)
    assert noisy > calm


def test_simulation_with_perfect_knowledge_never_runs_out():
    history = weekly_series()
    future = np.tile(WEEKLY * 50, 8)
    outcome = policy.simulate(history, future, 4, lambda seen: future.sum())
    assert outcome.fill_rate == 1.0 and outcome.stockout_days == 0


def test_simulation_with_no_stock_serves_nothing():
    outcome = policy.simulate(weekly_series(), np.full(14, 5.0), 3, lambda seen: 0.0)
    assert outcome.served == 0 and outcome.stockout_days == 14 and outcome.fill_rate == 0


def test_command_line(tmp_path):
    assert main(["sample", str(tmp_path)]) == 0
    out = tmp_path / "plan.csv"
    assert main(["plan", str(tmp_path / "sales.csv"), str(tmp_path / "products.csv"), "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 12 and all(int(r["order_now"]) >= 0 for r in rows)
    assert {r["method"] for r in rows} <= set(forecast.METHODS)
