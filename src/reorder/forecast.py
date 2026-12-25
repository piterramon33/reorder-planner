"""Forecasting methods, and choosing one per product by backtest.

Each method takes the daily history and returns a forecast for the next
`horizon` days. They are deliberately simple and transparent: a planner can
check any of them with a spreadsheet.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def seasonal_naive(history: np.ndarray, horizon: int) -> np.ndarray:
    """Next week looks like last week."""
    last = history[-7:]
    return np.resize(last, horizon).astype(float)


def moving_average(history: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    return np.full(horizon, history[-window:].mean())


def holt_winters(history: np.ndarray, horizon: int, alpha: float = 0.15, beta: float = 0.01,
                 gamma: float = 0.1, season: int = 7) -> np.ndarray:
    """Level, trend and a weekly pattern, each updated a little every day (additive)."""
    y = history.astype(float)
    if len(y) < 2 * season:
        return moving_average(y, horizon, min(len(y), 28))
    level = y[:season].mean()
    trend = (y[season:2 * season].mean() - y[:season].mean()) / season
    seasonal = list(y[:season] - level)
    for i in range(len(y)):
        s = seasonal[i % season]
        previous = level
        level = alpha * (y[i] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - previous) + (1 - beta) * trend
        seasonal[i % season] = gamma * (y[i] - level) + (1 - gamma) * s
    n = len(y)
    out = np.array([level + (h + 1) * trend + seasonal[(n + h) % season] for h in range(horizon)])
    return np.clip(out, 0, None)


def croston(history: np.ndarray, horizon: int, alpha: float = 0.1) -> np.ndarray:
    """For products that sell on few days: size of a sale over time between sales (SBA variant)."""
    sales = np.flatnonzero(history > 0)
    if len(sales) < 2:
        return np.full(horizon, history.mean())
    # Start from the first observed gaps between sales, not from the first sale's
    # position: a sale on day one would otherwise start the gap at 1 and inflate demand.
    size, gap, last = history[sales[0]], float(np.diff(sales[:4]).mean()), sales[0]
    for index in sales[1:]:
        size = alpha * history[index] + (1 - alpha) * size
        gap = alpha * (index - last) + (1 - alpha) * gap
        last = index
    return np.full(horizon, (1 - alpha / 2) * size / gap)


METHODS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
    "holt_winters": holt_winters,
    "croston": croston,
}


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error: total units wrong over total units sold."""
    total = actual.sum()
    return float(np.abs(actual - forecast).sum() / total) if total > 0 else float(np.abs(forecast).sum() > 0)


def backtest(history: np.ndarray, method: str, *, horizon: int = 14, origins: int = 4) -> tuple[float, np.ndarray]:
    """WAPE over several rolling origins, and the daily errors (for safety stock)."""
    errors, actual_total, wrong_total = [], 0.0, 0.0
    for k in range(origins, 0, -1):
        cut = len(history) - k * horizon
        actual = history[cut:cut + horizon]
        forecast = METHODS[method](history[:cut], horizon)
        errors.append(actual - forecast)
        actual_total += actual.sum()
        wrong_total += np.abs(actual - forecast).sum()
    score = wrong_total / actual_total if actual_total > 0 else float("inf")
    return score, np.concatenate(errors)


def choose(history: np.ndarray, **kwargs) -> tuple[str, dict[str, float], np.ndarray]:
    """The method with the lowest backtest WAPE, every method's score, and its errors."""
    results = {name: backtest(history, name, **kwargs) for name in METHODS}
    best = min(results, key=lambda name: results[name][0])
    return best, {name: round(r[0], 4) for name, r in results.items()}, results[best][1]
