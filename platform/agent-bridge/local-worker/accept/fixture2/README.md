# shipcalc

Shipping cost calculator.

- `calc_cost(weight_kg, zone)` (shipcalc/core.py): cost in EUR of one parcel.
- `parcel_count(weights, zone, budget)`: how many parcels fit in a budget, using `calc_cost`.
- Zone rates live in `shipcalc/zones.py` (`ZONES`, `zone_rate`).
- `cost_table(weights, zone)` (shipcalc/report.py): one `weight<TAB>cost` line per weight.

Command line: `python -m shipcalc.cli WEIGHT ZONE`.
