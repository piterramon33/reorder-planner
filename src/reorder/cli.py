"""reorder plan FILE.csv | sample FILE.csv | eval

The sales CSV has one row per product and day: sku, date (YYYY-MM-DD), units.
A second file gives each product's lead time and unit cost: sku, lead_time, unit_cost.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np


def plan(sales_path: Path, products_path: Path, stock_path: Path | None, out: Path) -> int:
    from . import forecast, policy

    series: dict[str, dict[date, float]] = defaultdict(dict)
    with sales_path.open(encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                series[row["sku"]][date.fromisoformat(row["date"])] = float(row["units"])
            except (KeyError, ValueError) as exc:
                print(f"{sales_path.name} line {number}: could not read the row ({exc})", file=sys.stderr)
                return 2
    with products_path.open(encoding="utf-8-sig", newline="") as handle:
        info = {row["sku"]: (int(row["lead_time"]), float(row["unit_cost"])) for row in csv.DictReader(handle)}
    stock = {}
    if stock_path:
        with stock_path.open(encoding="utf-8-sig", newline="") as handle:
            stock = {row["sku"]: (float(row["on_hand"]), float(row.get("on_order") or 0)) for row in csv.DictReader(handle)}

    rows = []
    for sku, by_day in sorted(series.items()):
        if sku not in info:
            print(f"{sku}: no lead time in {products_path.name}, skipped", file=sys.stderr)
            continue
        first, last = min(by_day), max(by_day)
        days = (last - first).days + 1
        history = np.array([by_day.get(first + timedelta(d), 0.0) for d in range(days)])  # missing days = no sales
        if days < 8 * 7:
            print(f"{sku}: less than 8 weeks of history, skipped", file=sys.stderr)
            continue
        method, scores, errors = forecast.choose(history)
        lead_time, cost = info[sku]
        target = policy.target_level(history, method, errors, lead_time)
        on_hand, on_order = stock.get(sku, (0.0, 0.0))
        order = max(0.0, np.ceil(target - on_hand - on_order))
        weekly = forecast.METHODS[method](history, 7).sum()
        rows.append([sku, method, f"{scores[method]:.1%}", round(weekly, 1), lead_time, round(target), on_hand,
                     on_order, int(order), round(order * cost, 2)])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku", "method", "backtest_wape", "forecast_next_7_days", "lead_time", "target_level",
                         "on_hand", "on_order", "order_now", "order_value"])
        writer.writerows(rows)
    print(f"{len(rows)} products planned. Written to {out}")
    return 0


def sample(folder: Path) -> None:
    from .samples import generate

    folder.mkdir(parents=True, exist_ok=True)
    products = generate(12, days=200, seed=7)
    start = date(2026, 1, 1)
    with (folder / "sales.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku", "date", "units"])
        for p in products:
            for day, units in enumerate(p.sales):
                writer.writerow([p.sku, (start + timedelta(day)).isoformat(), int(units)])
    with (folder / "products.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku", "name", "lead_time", "unit_cost"])
        writer.writerows([p.sku, p.name, p.lead_time, p.unit_cost] for p in products)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reorder", description="Demand forecasts and reorder quantities")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="what to order now, per product")
    p.add_argument("sales", type=Path)
    p.add_argument("products", type=Path)
    p.add_argument("--stock", type=Path, help="CSV with sku, on_hand, on_order")
    p.add_argument("--out", type=Path, default=Path("plan.csv"))
    s = sub.add_parser("sample", help="write fictional sales and products to a folder")
    s.add_argument("folder", type=Path)
    e = sub.add_parser("eval", help="measure forecasts and simulate the plan")
    e.add_argument("--out", default="reports")
    args = parser.parse_args(argv)
    if args.command == "plan":
        return plan(args.sales, args.products, args.stock, args.out)
    if args.command == "sample":
        sample(args.folder)
        print(f"Written to {args.folder}")
        return 0
    from .evaluate import main as run_eval

    run_eval(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
