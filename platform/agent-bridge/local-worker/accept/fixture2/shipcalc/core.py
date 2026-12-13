"""Parcel costs."""
from .zones import zone_rate


def calc_cost(weight_kg, zone):
    """Cost in EUR of one parcel: base 4.0 + weight_kg * zone_rate(zone), rounded to cents."""
    if weight_kg <= 0:
        raise ValueError("weight_kg must be positive")
    return round(4.0 + weight_kg * zone_rate(zone), 2)


def parcel_count(weights, zone, budget):
    """How many parcels from `weights` (in order) fit in `budget`, each priced with calc_cost."""
    total = 0.0
    n = 0
    for w in weights:
        c = calc_cost(w, zone)
        if total + c > budget:
            break
        total += c
        n += 1
    return n
