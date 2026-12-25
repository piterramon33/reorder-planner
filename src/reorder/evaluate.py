"""How good are the forecasts, and does the reorder plan work?

Each product's history is cut in three:
    ... history ... | 8 weeks used to choose the method | 8 weeks final holdout
The method is chosen on the middle block only. The final 8 weeks are used once,
at the end, for both the forecast accuracy and the simulation. A second
catalogue (seed 2) was generated after the code was frozen.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import forecast, policy
from .samples import Product, generate

HOLDOUT = 56


def assess(products: list[Product]) -> dict[str, Any]:
    chosen = Counter()
    by_shape: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(lambda: [0.0, 0.0])  # method -> [units wrong, units sold]
    sim = {"planner": [], "rule_of_thumb": []}
    for p in products:
        history, future = p.sales[:-HOLDOUT], p.sales[-HOLDOUT:]
        method, _, errors = forecast.choose(history)
        chosen[method] += 1
        for name, fn in forecast.METHODS.items():
            prediction = fn(history, HOLDOUT)
            totals[name][0] += np.abs(future - prediction).sum()
            totals[name][1] += future.sum()
            by_shape[p.shape][name].append(forecast.wape(future, prediction))
        prediction = forecast.METHODS[method](history, HOLDOUT)
        totals["chosen per product"][0] += np.abs(future - prediction).sum()
        totals["chosen per product"][1] += future.sum()
        by_shape[p.shape]["chosen per product"].append(forecast.wape(future, prediction))

        planner = policy.simulate(history, future, p.lead_time,
                                  lambda seen: policy.target_level(seen, method, errors, p.lead_time))
        thumb = policy.simulate(history, future, p.lead_time, lambda seen: policy.rule_of_thumb(seen, p.lead_time))
        for name, outcome in (("planner", planner), ("rule_of_thumb", thumb)):
            sim[name].append((outcome, p.unit_cost))

    def summary(rows):
        demand = sum(o.demand for o, _ in rows)
        return {
            "fill_rate": round(sum(o.served for o, _ in rows) / demand, 4),
            "stockout_days_share": round(sum(o.stockout_days for o, _ in rows) / sum(o.days for o, _ in rows), 4),
            "average_stock_value": round(sum(o.average_stock * cost for o, cost in rows), 0),
            "products_below_95pct": sum(o.fill_rate < 0.95 for o, _ in rows),
        }

    return {
        "products": len(products),
        "wape": {name: round(wrong / sold, 4) for name, (wrong, sold) in totals.items()},
        "wape_by_shape": {shape: {name: round(float(np.median(v)), 3) for name, v in methods.items()}
                          for shape, methods in sorted(by_shape.items())},
        "methods_chosen": dict(chosen),
        "simulation": {name: summary(rows) for name, rows in sim.items()},
    }


def run() -> dict[str, Any]:
    return {"catalogue_1": assess(generate(seed=1)), "catalogue_2_fresh": assess(generate(seed=2))}


def render(r: dict[str, Any]) -> str:
    out = ["# Evaluation", "", f"Final {HOLDOUT} days of each product, used once. WAPE = units wrong / units sold.", ""]
    for key, label in (("catalogue_1", "Catalogue 1"), ("catalogue_2_fresh", "Catalogue 2 (generated after freezing)")):
        a = r[key]
        out += [f"## {label}: {a['products']} products", "", "| Forecast | WAPE |", "|---|---:|"]
        out += [f"| {name} | {value:.1%} |" for name, value in sorted(a["wape"].items(), key=lambda kv: kv[1])]
        out += ["", f"Methods chosen: {a['methods_chosen']}", "", "Median WAPE by product shape:", "",
                "| Shape | " + " | ".join(next(iter(a["wape_by_shape"].values())).keys()) + " |",
                "|---|" + "---:|" * len(next(iter(a["wape_by_shape"].values())))]
        for shape, methods in a["wape_by_shape"].items():
            out.append(f"| {shape} | " + " | ".join(f"{v:.0%}" for v in methods.values()) + " |")
        p, t = a["simulation"]["planner"], a["simulation"]["rule_of_thumb"]
        out += ["", "| Simulated 8 weeks | Planner | Rule of thumb |", "|---|---:|---:|",
                f"| Units served (fill rate) | {p['fill_rate']:.1%} | {t['fill_rate']:.1%} |",
                f"| Product-days out of stock | {p['stockout_days_share']:.1%} | {t['stockout_days_share']:.1%} |",
                f"| Average stock value | {p['average_stock_value']:,.0f} | {t['average_stock_value']:,.0f} |",
                f"| Products below 95% fill rate | {p['products_below_95pct']} | {t['products_below_95pct']} |", ""]
    return "\n".join(out)


def main(out_dir: str = "reports") -> dict[str, Any]:
    report = run()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return report
