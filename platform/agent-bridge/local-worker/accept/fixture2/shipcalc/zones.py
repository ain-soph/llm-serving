"""Per-zone rates in EUR per kg."""

ZONES = {"DE": 0.5, "EU": 0.8, "WORLD": 2.25}


def zone_rate(zone):
    """The rate of `zone` (case-insensitive); ValueError for an unknown zone."""
    try:
        return ZONES[zone.upper()]
    except KeyError:
        raise ValueError(f"unknown zone {zone!r}") from None
