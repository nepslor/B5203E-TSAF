"""Bidding zones and default weather locations used by the download scripts.

The six EnergyBench zones (BE, NL, FR, DE_LU, DK1, DK2) plus CH and AT.
Add a zone by appending an entry: the EIC code is on the ENTSO-E Transparency
Platform (https://transparency.entsoe.eu), the Energy-Charts codes on
https://api.energy-charts.info.
"""

ZONES = {
    "BE": {
        "eic": "10YBE----------2",
        "timezone": "Europe/Brussels",
        "ec_bzn": "BE", "ec_country": "be",
        "default_point": ("Brussels", 50.85, 4.35),
    },
    "NL": {
        "eic": "10YNL----------L",
        "timezone": "Europe/Amsterdam",
        "ec_bzn": "NL", "ec_country": "nl",
        "default_point": ("Utrecht", 52.09, 5.12),
    },
    "FR": {
        "eic": "10YFR-RTE------C",
        "timezone": "Europe/Paris",
        "ec_bzn": "FR", "ec_country": "fr",
        "default_point": ("Bourges", 47.08, 2.40),
    },
    "DE_LU": {
        "eic": "10Y1001A1001A82H",
        "timezone": "Europe/Berlin",
        "ec_bzn": "DE-LU", "ec_country": "de",
        "default_point": ("Kassel", 51.31, 9.48),
    },
    "DK1": {
        "eic": "10YDK-1--------W",
        "timezone": "Europe/Copenhagen",
        "ec_bzn": "DK1", "ec_country": None,  # Energy-Charts has prices only
        "default_point": ("Herning", 56.14, 8.97),
    },
    "DK2": {
        "eic": "10YDK-2--------M",
        "timezone": "Europe/Copenhagen",
        "ec_bzn": "DK2", "ec_country": None,
        "default_point": ("Roskilde", 55.64, 12.08),
    },
    "CH": {
        "eic": "10YCH-SWISSGRIDZ",
        "timezone": "Europe/Zurich",
        "ec_bzn": "CH", "ec_country": "ch",
        "default_point": ("Lucerne", 47.05, 8.31),
    },
    "AT": {
        "eic": "10YAT-APG------L",
        "timezone": "Europe/Vienna",
        "ec_bzn": "AT", "ec_country": "at",
        "default_point": ("Linz", 48.31, 14.29),
    },
}

TARGETS = ("price", "load", "wind", "solar")


def get_zone(name: str) -> dict:
    key = name.upper().replace("-", "_")
    if key not in ZONES:
        raise SystemExit(f"Unknown zone {name!r}. Known zones: {', '.join(ZONES)}")
    return ZONES[key] | {"name": key}
