"""Order-up-to policy, and a day-by-day simulation to check it.

Every week the planner orders enough to bring stock on hand plus stock on order
up to a target S:

    S = forecast demand over (lead time + one week) + safety stock
    safety stock = z * (spread of past daily forecast errors) * sqrt(lead time + one week)

z = 1.645 aims at no stockout in 95% of order cycles. The spread comes from the
chosen method's own backtest errors, so a product that is hard to forecast gets
more cover automatically.

The rule of thumb it is compared with is what many small distributors do: keep
1.5 times the recent average demand for the same period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forecast import METHODS

REVIEW = 7  # days between orders
Z = 1.645  # 95% cycle service level


def target_level(history: np.ndarray, method: str, errors: np.ndarray, lead_time: int) -> float:
    cover = lead_time + REVIEW
    demand = METHODS[method](history, cover).sum()
    return float(demand + Z * errors.std() * np.sqrt(cover))


def rule_of_thumb(history: np.ndarray, lead_time: int) -> float:
    return float(1.5 * history[-28:].mean() * (lead_time + REVIEW))


@dataclass
class Outcome:
    demand: float
    served: float
    stockout_days: int
    days: int
    average_stock: float

    @property
    def fill_rate(self) -> float:
        return self.served / self.demand if self.demand else 1.0


def simulate(history: np.ndarray, future: np.ndarray, lead_time: int, target) -> Outcome:
    """Play the future day by day. `target(history_so_far)` gives S at each review.

    Sales that cannot be served are lost. Orders arrive `lead_time` days after
    they are placed. Stock starts at the first target.
    """
    seen = history.copy()
    on_hand = target(seen)
    arriving: dict[int, float] = {}
    served = stockouts = 0
    stock_total = 0.0
    for day, wanted in enumerate(future):
        on_hand += arriving.pop(day, 0.0)
        if day % REVIEW == 0:
            on_order = sum(arriving.values())
            gap = target(seen) - on_hand - on_order
            if gap > 0:
                arriving[day + lead_time] = arriving.get(day + lead_time, 0.0) + float(np.ceil(gap))
        sold = min(on_hand, wanted)
        served += sold
        stockouts += int(sold < wanted)
        on_hand -= sold
        stock_total += on_hand
        seen = np.append(seen, wanted)
    return Outcome(float(future.sum()), float(served), stockouts, len(future), stock_total / len(future))
