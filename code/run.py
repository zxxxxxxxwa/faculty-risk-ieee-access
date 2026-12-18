"""Rebuild or analyze IPEDS. Only the explicit train action fits prediction models."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

code = Path(__file__).resolve().parent
root = code.parent
work = root / "work"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "action", choices=["build", "notices", "history", "analyze", "tables", "figures", "check", "train"]
)
parser.add_argument("--rebuilt", action="store_true", help="Read work/data instead of data")
parser.add_argument(
    "--trained", action="store_true", help="Read work/training instead of archived forecasts"
)
parser.add_argument(
    "--fresh", action="store_true", help="Render tables or figures using the latest analyze outputs"
)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()
if not __debug__ or args.jobs < 1:
    parser.error("Enable Python assertions and use at least one job")
tmp = work / "tmp"
tmp.mkdir(parents=True, exist_ok=True)
if args.trained and args.action not in ("analyze", "check"):
    parser.error("--trained applies to analyze or check")
env = os.environ.copy()
if args.fresh and args.action not in ("tables", "figures"):
    parser.error("--fresh applies to tables or figures")
env["USE_RECALCULATED"] = str(int(args.fresh))
env["LC_TIME"] = "C"
env.update(
    PYTHONHASHSEED="0",
    PYTHONDONTWRITEBYTECODE="1",
    MPLBACKEND="Agg",
    TMPDIR=str(tmp),
    TMP=str(tmp),
    TEMP=str(tmp),
    XDG_CACHE_HOME=str(tmp),
    JOBLIB_TEMP_FOLDER=str(tmp),
    MPLCONFIGDIR=str(tmp / "mpl"),
    USE_REBUILT=str(int(args.rebuilt or args.action in ("build", "notices"))),
    USE_TRAINED=str(int(args.trained or args.action == "train")),
    TRAINING=str(int(args.action == "train")),
)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "1"


def run(script, *options):
    print(">", script, *options, flush=True)
    subprocess.run(
        [sys.executable, "-B", "-u", str(code / (script + ".py")), *options],
        cwd=root,
        env=env,
        check=True,
    )


def steps(names, folder=""):
    for script in names.split():
        run(folder + script)


def verify_inputs(notices=False):
    import filecmp

    inputs = root / "data"
    count = 0
    for f in sorted(inputs.rglob("*")):
        if not f.is_file() or (f.name in {"rolling_dates.csv", "release_evidence.csv"}) != notices:
            continue
        g = work / f.relative_to(root)
        if not filecmp.cmp(f, g, shallow=False):
            raise ValueError(f"Bytes differ in {g}. Check the source vintage and pinned environment.")
        count += 1
    print("Identical processed files:", count)


def build():
    run("sources", "check")
    (work / "data/deepening").mkdir(parents=True, exist_ok=True)
    steps("02_document 03_build 08_vintage_check 28_rebuild_features folds 14_recheck")
    steps("03_sources 04_ledger 04b_complete 06_demand 15_law 20_activity", "deepening/")
    verify_inputs()


def analyze():
    steps("10_evaluate 15_inference_check bootstrap_check")
    steps(
        "02_metrics 05_process 08_process_follow 10_balance 11_events 12_mechanisms "
        "16_groups 18_group_follow 21_activity_match 22_activity_effects 23_flow_audit "
        "25_flow_change 26_rebalance 30_registry 31_independent 32_identity_check",
        "deepening/",
    )
    run("deepening/44_influence", "--record")
    run("figures/prepare_data")


def figures():
    scripts = sorted((code / "figures").glob("fig*.py"))
    assert len(scripts) == 11
    for script in scripts:
        run("figures/" + script.stem)


def train():
    for script in "04_classics 07_validate 24_common_features feature_audit 09_forecast 10_evaluate 11_diagnostics 16_candidates 25_method_intervals 12_refit export_refits 29_replay_dtrf".split():
        opts = ["--jobs", str(args.jobs)] if script[:2] in ("04", "07", "09", "12", "24") else []
        run(script, *opts)


if __name__ == "__main__":
    if args.action == "build":
        build()
    elif args.action == "notices":
        run("sources", "check", "notices")
        run("08_availability")
        verify_inputs(notices=True)
    elif args.action == "history":
        run("sources", "check", "history")
        run("22_crosswalk")
    elif args.action == "train":
        train()
    elif args.action == "tables":
        run("tables")
    elif args.action == "figures":
        figures()
    else:
        analyze()
        if args.action == "check":
            env["USE_RECALCULATED"] = "1"
            run("compare")
            run("tables")
            figures()
