"""Compare the four forecast-year vintages with independent-format provisional NCES databases.
Run mdbtools on a memory-only Linux copy of the ACCDB member. No stored macros or database code run.
Each result row checks one field in one complete table, before any school filtering.
"""

from importlib import import_module
import argparse, csv, datetime, io, json, shutil, subprocess, tempfile
from ipeds import *

source_db = import_module("20_access")
CATS = {"EAP": "EAPCAT", "SIS": "FACSTAT", "EF": "EFALEVEL"}


def exported(db, tab, cols):
    cmd = ["mdb-export", str(db), tab]
    # Process stdout as a stream, never retain unrelated columns from the public Access file.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        frame = pd.read_csv(
            proc.stdout,
            usecols=lambda c: rename(c) in cols,
            dtype=str,
            keep_default_na=False,
            na_values=[".", " ", ""],
            encoding="utf-8",
            low_memory=False,
        )
        if proc.wait() != 0:
            raise RuntimeError(cmd)
    frame = frame.rename(columns=rename)
    assert set(frame) == set(cols), (tab, set(cols) - set(frame))
    for k in cols:
        z = frame[k].str.strip().replace({"": None, ".": None})
        frame[k] = z if k in ("STABBR", "CLOSEDAT") else pd.to_numeric(z, errors="raise")
    return frame[cols]


def compare(y, db, tables, focus):
    records = []
    measures = []
    exceptions = []
    for sec in ("FLAGS", "F2", "F1A", "HD", "IC", "EF", "SIS", "EAP"):
        code = name(y, sec)
        key = ["UNITID"] + ([CATS[sec]] if sec in CATS else [])
        cols = [f for f in FIELDS[sec] if not f.startswith("X") and f not in key]
        orig = read_table(y, sec, [])[key + cols]
        check = exported(db, tables[code.upper()], key + cols)
        assert not check.duplicated(key).any() and check[key].notna().all(axis=None)
        m = orig.merge(
            check, on=key, how="outer", validate="1:1", suffixes=("_csv", "_db"), indicator=True
        )
        common = m._merge.eq("both")
        elig = m.UNITID.isin(focus)
        part = {"year": y, "section": sec, "code": code}
        rec = dict(
            **part,
            csv_rows=len(orig),
            access_rows=len(check),
            unique_key="+".join(key),
            csv_only=int(m._merge.eq("left_only").sum()),
            access_only=int(m._merge.eq("right_only").sum()),
            common=int(common.sum()),
            fields=len(cols),
            cell_pairs=int(common.sum() * len(cols)),
            discrepancy=0,
            eligible_discrepancy=0,
        )

        def add(bad, field):
            for _, row in m.loc[bad].iterrows():
                exceptions.append(
                    dict(
                        **part,
                        UNITID=int(row.UNITID),
                        category=int(row[key[1]]) if len(key) > 1 else "",
                        eligible=bool(row.UNITID in focus),
                        variable=field,
                        csv=row[field + "_csv"] if field else row["_merge"],
                        accdb=row[field + "_db"] if field else "",
                    )
                )

        if not common.all():
            add(~common, "")
        for col in cols:
            a, b = m[col + "_csv"], m[col + "_db"]
            both_empty = a.isna() & b.isna()
            same = a.eq(b).fillna(False) | both_empty
            bad = common & ~same
            rec["discrepancy"] += int(bad.sum())
            rec["eligible_discrepancy"] += int((bad & elig).sum())
            measures.append(
                dict(
                    **part,
                    variable=col,
                    comparisons=int(common.sum()),
                    both_missing=int((both_empty & common).sum()),
                    equal_present=int((same & common & ~both_empty).sum()),
                    different=int(bad.sum()),
                    eligible_comparisons=int((common & elig).sum()),
                    eligible_different=int((bad & elig).sum()),
                )
            )
            if bad.any():
                add(bad, col)
        records.append(rec)
        print(
            y,
            sec,
            len(orig),
            len(check),
            "unmatched",
            int((~common).sum()),
            "cells",
            rec["cell_pairs"],
            "differences",
            rec["discrepancy"],
            "eligible",
            rec["eligible_discrepancy"],
            flush=True,
        )
    return records, measures, exceptions


def main(years, out):
    ddl = ["mdb-export", "mdb-tables"]
    if not all(shutil.which(cmd) for cmd in ddl):
        raise RuntimeError("The separate Access audit requires mdbtools (mdb-export and mdb-tables).")
    out.mkdir(parents=True, exist_ok=True)
    roster = pd.read_parquet(OUT / "baseline.parquet", columns=KEY)
    manifest = []
    summary = []
    details = []
    mismatches = []
    for y in years:
        z = source_db.DIR / source_db.SOURCES[y]
        src = metadata(z)
        assert src["url"] == source_db.locator(y) and sha(z) == src["sha256"]
        import os

        with os.fdopen(os.memfd_create("provisional"), "w+b") as memory:
            db = Path(f"/proc/{os.getpid()}/fd/{memory.fileno()}")
            with zipfile.ZipFile(z) as arc:
                members = [k for k in arc.namelist() if k.lower().endswith(".accdb")]
                assert len(members) == 1
                m = arc.getinfo(members[0])
                stamp = datetime.datetime(*m.date_time).isoformat()
                h = hashlib.sha256()
                with arc.open(m) as original, db.open("wb") as f:
                    for buf in iter(lambda: original.read(2**20), b""):
                        h.update(buf)
                        f.write(buf)
                assert db.stat().st_size == m.file_size
                issued = f"{y + 2}-06-30"
                manifest.append(
                    dict(
                        year=y,
                        origin=source_db.origin(y),
                        retrieval=src["url"],
                        path=src["path"],
                        accessed=src["downloaded"],
                        archive_capture=source_db.CAPTURE[y],
                        size=src["size"],
                        sha256=src["sha256"],
                        access_member=m.filename,
                        member_size=m.file_size,
                        member_sha256=h.hexdigest(),
                        filetime_not_release=stamp,
                        issue_date=issued,
                        member_predates_issue=stamp[:10] < issued,
                        capture_predates_issue=(source_db.CAPTURE[y][:8] < issued.replace("-", ""))
                        if source_db.CAPTURE[y]
                        else "",
                    )
                )
            table_list = subprocess.check_output(["mdb-tables", "-1", str(db)], text=True).splitlines()
            tables = {k.strip().upper(): k.strip() for k in table_list}
            focus = set(roster.loc[roster.year.eq(y), "UNITID"])
            records, fields, deviations = compare(y, db, tables, focus)
            summary.extend(records)
            details.extend(fields)
            mismatches.extend(deviations)
    for name_, table in [
        ("access_sources", manifest),
        ("access_crosswalk", summary),
        ("access_fields", details),
    ]:
        save_csv(pd.DataFrame(table), name_ + ".csv", out)
    save_csv(
        pd.DataFrame(
            mismatches,
            columns=[
                "year",
                "section",
                "code",
                "UNITID",
                "category",
                "eligible",
                "variable",
                "csv",
                "accdb",
            ],
        ),
        "access_discrepancies.csv",
        out,
    )
    print("pairs", sum(m["cell_pairs"] for m in summary), "discrepancies", len(mismatches))


if __name__ == "__main__":
    main(list(source_db.SOURCES), RES)
