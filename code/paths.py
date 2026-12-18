"""Study paths. The distributed data and estimates are read-only inputs."""

import csv
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
WORK = ROOT / "work"
RAW = Path(os.environ.get("IPEDS_RAW", ROOT.parent / "ipeds_raw")).resolve()
# Keep the distributed input tree read-only even for a standalone producer.
PRODUCERS = {
    "02_document",
    "03_build",
    "08_vintage_check",
    "08_availability",
    "28_rebuild_features",
    "folds",
    "03_sources",
    "04_ledger",
    "04b_complete",
    "06_demand",
    "15_law",
    "20_activity",
}
building = Path(sys.argv[0]).stem in PRODUCERS
OUT = (WORK if building or os.getenv("USE_REBUILT") == "1" else ROOT) / "data"
if building:
    (OUT / "deepening").mkdir(parents=True, exist_ok=True)
ARCHIVE = ROOT / "results"
RES = WORK / ("training" if os.getenv("TRAINING") == "1" else "prediction")
ANALYSIS = WORK / "analysis"
PRED = WORK / "training" if os.getenv("USE_TRAINED") == "1" else ARCHIVE / "prediction"
for folder in (RES, ANALYSIS, WORK / "tmp"):
    folder.mkdir(parents=True, exist_ok=True)

with (CODE / "sources.csv").open(encoding="utf-8") as stream:
    SOURCES = {row["path"]: row for row in csv.DictReader(stream)}


def metadata(path):
    return SOURCES[path.relative_to(RAW).as_posix()]
