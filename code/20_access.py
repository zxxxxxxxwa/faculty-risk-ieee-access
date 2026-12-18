"""NCES historical release identifiers."""

from ipeds import RAW

DIR = RAW / "access"
URL = "https://nces.ed.gov/ipeds/tablefiles/zipfiles/"
# Internet Archive timestamps come from the stored response to the Wayback availability endpoint.
CAPTURE = {2018: "20201018031313", 2019: "20210321115000", 2020: "", 2021: "20230809021752"}
SOURCES = {y: f"IPEDS_{y}-{(y + 1) % 100}_Provisional.zip" for y in CAPTURE}


def origin(y):
    return URL + SOURCES[y]


def locator(y):
    return "https://web.archive.org/web/" + CAPTURE[y] + "id_/" + origin(y) if CAPTURE[y] else origin(y)
