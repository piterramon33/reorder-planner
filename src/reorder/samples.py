"""Two years of fictional daily sales for a food distributor's catalogue.

Products follow five shapes seen in real catalogues: steady sellers with a
weekly rhythm, seasonal ones (ice cream peaks in summer, soup in winter),
growing or shrinking ones, and slow movers that sell a few units on some days
and nothing on most.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("steady", "seasonal", "trend", "slow", "erratic")
WEEKLY = np.array([1.15, 1.05, 1.0, 1.0, 1.25, 0.85, 0.7])  # Monday .. Sunday


@dataclass
class Product:
    sku: str
    name: str
    shape: str
    lead_time: int  # days from order to delivery
    unit_cost: float
    sales: np.ndarray  # units per day


NAMES = ["Rice 1 kg", "Olive oil 1 l", "Pasta 500 g", "Tomato sauce", "Ice cream tub", "Vegetable soup",
         "Coffee 250 g", "Sugar 1 kg", "Flour 1 kg", "Tuna can", "Chickpeas jar", "Milk 1 l", "Yogurt pack",
         "Cookies", "Cereal box", "Saffron", "Vanilla pods", "Anchovies", "Honey jar", "Lentils 1 kg"]


def generate(n_products: int = 40, *, days: int = 730, seed: int = 1) -> list[Product]:
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    weekday = WEEKLY[t % 7]
    products = []
    for i in range(n_products):
        shape = SHAPES[i % len(SHAPES)]
        base = rng.uniform(15, 90)
        if shape == "steady":
            mean = base * weekday
        elif shape == "seasonal":
            phase = rng.choice([0.0, np.pi])  # summer or winter product
            mean = base * weekday * (1 + 0.6 * np.sin(2 * np.pi * t / 365 + phase))
        elif shape == "trend":
            growth = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
            mean = base * weekday * np.clip(1 + growth * t / days, 0.2, None)
        elif shape == "slow":
            mean = np.full(days, rng.uniform(0.15, 0.6))
        else:  # erratic: steady on average, with big swings from week to week
            weekly_shift = np.repeat(rng.lognormal(0, 0.45, days // 7 + 1), 7)[:days]
            mean = base * weekday * weekly_shift
        # Gamma-Poisson: real sales are noisier than a plain Poisson
        sales = rng.poisson(rng.gamma(4.0, mean / 4.0) if shape != "slow" else mean).astype(float)
        products.append(Product(f"SKU{i:03d}", f"{NAMES[i % len(NAMES)]} #{i // len(NAMES) + 1}", shape,
                                int(rng.integers(2, 11)), round(float(rng.uniform(0.5, 12)), 2), sales))
    return products
