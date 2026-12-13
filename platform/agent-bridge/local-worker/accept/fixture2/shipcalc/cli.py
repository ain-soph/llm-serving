"""python -m shipcalc.cli WEIGHT ZONE"""
import sys

from .core import calc_cost
from .zones import ZONES


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    weight, zone = float(argv[0]), argv[1]
    print(f"zone {zone.upper()} rate {ZONES[zone.upper()]}")
    print(f"cost {calc_cost(weight, zone):.2f} EUR")


if __name__ == "__main__":
    main()
