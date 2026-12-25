# Evaluation

Final 56 days of each product, used once. WAPE = units wrong / units sold.

## Catalogue 1: 40 products

| Forecast | WAPE |
|---|---:|
| croston | 49.8% |
| moving_average | 50.0% |
| chosen per product | 50.9% |
| holt_winters | 54.9% |
| seasonal_naive | 64.5% |

Methods chosen: {'holt_winters': 12, 'croston': 14, 'moving_average': 11, 'seasonal_naive': 3}

Median WAPE by product shape:

| Shape | seasonal_naive | moving_average | holt_winters | croston | chosen per product |
|---|---:|---:|---:|---:|---:|
| erratic | 65% | 55% | 61% | 55% | 56% |
| seasonal | 61% | 50% | 54% | 50% | 50% |
| slow | 129% | 143% | 130% | 135% | 141% |
| steady | 56% | 44% | 48% | 44% | 46% |
| trend | 57% | 47% | 47% | 46% | 49% |

| Simulated 8 weeks | Planner | Rule of thumb |
|---|---:|---:|
| Units served (fill rate) | 96.2% | 98.3% |
| Product-days out of stock | 3.2% | 1.9% |
| Average stock value | 77,637 | 107,872 |
| Products below 95% fill rate | 14 | 8 |

## Catalogue 2 (generated after freezing): 40 products

| Forecast | WAPE |
|---|---:|
| croston | 53.2% |
| moving_average | 54.6% |
| chosen per product | 56.6% |
| holt_winters | 57.5% |
| seasonal_naive | 68.0% |

Methods chosen: {'holt_winters': 19, 'moving_average': 6, 'croston': 14, 'seasonal_naive': 1}

Median WAPE by product shape:

| Shape | seasonal_naive | moving_average | holt_winters | croston | chosen per product |
|---|---:|---:|---:|---:|---:|
| erratic | 74% | 55% | 59% | 53% | 58% |
| seasonal | 60% | 54% | 54% | 50% | 54% |
| slow | 141% | 140% | 136% | 140% | 158% |
| steady | 63% | 50% | 50% | 49% | 50% |
| trend | 61% | 48% | 49% | 49% | 49% |

| Simulated 8 weeks | Planner | Rule of thumb |
|---|---:|---:|
| Units served (fill rate) | 95.2% | 98.8% |
| Product-days out of stock | 3.8% | 1.9% |
| Average stock value | 78,450 | 104,330 |
| Products below 95% fill rate | 9 | 7 |
