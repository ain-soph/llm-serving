import pytest

from shipcalc import calc_cost, parcel_count
from shipcalc.zones import zone_rate


def test_cost():
    assert calc_cost(2, "DE") == 5.0


def test_rate_case_insensitive():
    assert zone_rate("eu") == 0.8


def test_bad_weight():
    with pytest.raises(ValueError):
        calc_cost(0, "DE")


def test_parcels():
    assert parcel_count([1, 1, 1], "DE", 9.0) == 2
