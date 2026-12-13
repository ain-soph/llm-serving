"""Text reports."""
from .core import calc_cost


def cost_table(weights, zone):
    """Lines 'weight<TAB>cost' for each weight, priced with calc_cost."""
    return [f"{w}\t{calc_cost(w, zone):.2f}" for w in weights]
