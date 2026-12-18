"""Read archived outputs by default. The check action uses fresh downstream estimates."""

import os
from paths import ARCHIVE, WORK, PRED

fresh = os.getenv("USE_RECALCULATED") == "1"
base = WORK if fresh else ARCHIVE
analysis = base / "analysis"
plot = base / "plot"
scores = base / "prediction"


def result(name):
    """Resolve a figure or table input, without staging renamed copies."""
    if name.startswith(("rq3_", "rq1_")):
        return plot / name
    if name in ("inference.csv", "annual_and_ebm.csv", "bootstrap_recheck.json"):
        return scores / name
    if name.startswith(("paper_", "III", "I_scores", "audit_", "influence_")):
        return analysis / name
    if name in ("reproduction_check.csv", "access_sources.csv", "independent_raw_check.csv"):
        return ARCHIVE / "prediction" / name
    return PRED / name
