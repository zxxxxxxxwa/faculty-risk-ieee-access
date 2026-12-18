"""Independent replication, part 1: read original CSVs with Python's csv module. No study imports."""

import csv, zipfile, io, collections, math, hashlib, json
from pathlib import Path
import pandas as pd

from paths import OUT, RAW, RES


def read(y, stem, cols):
    # Select the member by exact filename, no shared loader, merge, pivot or type coercion.
    with zipfile.ZipFile(RAW / str(y) / (stem + ".zip")) as z:
        (name,) = [f for f in z.namelist() if f.lower() == (stem + ".csv").lower()]
        fh = io.TextIOWrapper(z.open(name), encoding="latin1", newline="")
        it = csv.reader(fh, skipinitialspace=True)
        hdr = [k.strip().lstrip('ï»¿"').strip('"').upper() for k in next(it)]
        index = [hdr.index(c) for c in cols]
        for record in it:
            if record:
                yield tuple(record[i].strip(' "') for i in index)


def number(s):
    return int(s) if s not in (None, "", ".", "NA") else None


def observed(val, flag, amount=False):
    if flag not in {"Z", "R", "C", "G"}:
        return None
    v = number(val)
    if v is None or (flag == "Z" and v != 0) or (not amount and v < 0):
        return None
    return v


def balance(x, total, parts):
    # Solve missing rows from left to right only with a unique feasible nonnegative assignment.
    if x.get(total) is None:
        return False
    present = [k for k in parts if k in x]
    missing = [k for k in parts if k not in x]
    if any(x[k] is None for k in present):
        return False
    residual = x[total] - sum(x[k] for k in present)
    if residual < 0 or (residual > 0 and len(missing) != 1):
        return False
    for k in missing:
        x[k] = residual
    return True


def fiscal(code):
    if not code or code.startswith("-"):
        return None
    m = int(code[:-4])
    y = int(code[-4:])
    return 12 * y + m if 1 <= m <= 12 else None


def reconstruct(y):
    hd = {}
    absorbed = set()
    for u, abbr, sector, active, degree, title, new in read(
        y, f"HD{y}", ["UNITID", "STABBR", "SECTOR", "CYACTIVE", "DEGGRANT", "PSET4FLG", "NEWID"]
    ):
        hd[int(u)] = [abbr, sector, active, degree, title, new]
        if number(new) and int(new) > 0:
            absorbed.add(int(new))
    h = collections.defaultdict(dict)
    fields = "UNITID EAPCAT EAPFT XEAPFT EAPPT XEAPPT EAPTOT XEAPTOT".split()
    valid = {"21000", "21010", "21020", "21030", "21040", "21041", "21042", "21043"}
    for u, category, ft, fx, pt, px, total, tx in read(y, f"EAP{y}", fields):
        if category not in valid:
            continue
        f = observed(ft, fx)
        d = h[int(u)]
        if category == "21000":
            part = observed(pt, px)
            if px == "A" and f is not None and f == observed(total, tx):
                part = 0
            d["pt"] = part
        else:
            d[int(category) - 21000] = f
    stu = {
        int(u): observed(n, flag)
        for u, level, n, flag in read(y, f"EF{y}A", "UNITID EFALEVEL EFTOTLT XEFTOTLT".split())
        if level == "21"
    }
    money = {}
    if y <= 2021:
        for form, suffix, fields in [
            ("4", "F1A", ["F1B01", "F1B11", "F1C011"]),
            ("2", "F2", ["F2D01", "F2D03", "F2E011"]),
        ]:
            for record in read(
                y,
                f"F{y - 2001:02}{y - 2000:02}_{suffix}",
                ["UNITID"] + fields + ["X" + f for f in fields],
            ):
                u = int(record[0])
                assert u not in money
                money[u] = (form,) + tuple(observed(v, f, True) for v, f in zip(record[1:4], record[4:]))
    st = "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
    flcols = "UNITID STAT_EAP STAT_HR STAT_EF PRCH_HR PRCH_EF IDX_HR IDX_EF IMP_HR IMP_EF STAT_F IMP_F IDX_F PRCH_F FORM_F FYBEG FYEND TENURSYS".split()
    data = {}
    for row in read(y, f"FLAGS{y}", flcols):
        u = int(row[0])
        abbr, sector, active, degree, title, new = hd[u]
        if active != "1" or new != "-2" or u in absorbed:
            continue
        if row[1:4] != ("1",) * 3 or row[4:10] != ("-2",) * 6:
            continue
        item = data[u] = {"F": h[u].get(10), "S": stu.get(u), "can_start": False, "can_lag": False}
        if y > 2021 or not item["F"] or not item["S"]:
            continue
        if row[10:14] != ("1", "-2", "-2", "-2"):
            continue
        if u not in money or money[u][0] != row[14] or None in money[u]:
            continue
        start, stop = fiscal(row[15]), fiscal(row[16])
        if None in [start, stop] or stop - start != 11 or not (12 * y - 2 <= stop <= 12 * y + 9):
            continue
        x = h[u]
        if x.get("pt") is None or not balance(x, 10, [20, 30, 40]):
            continue
        item.update(
            T=x[20],
            K=x[30],
            N=x[40],
            PT=x["pt"],
            can_lag=True,
            sector=sector,
            abbr=abbr,
            form=row[14],
            stop=stop,
            tuition=money[u][1],
            state=money[u][2],
            instruction=money[u][3],
        )
        if not (abbr in st and sector in ("1", "2") and degree == title == "1" and row[-1] == "1"):
            continue
        if x[10] < 50 or not (0 < x[40] < x[10]) or not balance(x, 40, [41, 42, 43]):
            continue
        item.update(can_start=True, annual=x[42], short=x[43], other=x[41])
    return data


def main():
    annual = {}
    for y in range(2012, 2025):
        annual[y] = reconstruct(y)
        print("independent reading", y, flush=True)
    rebuilt = {}
    for b in range(2013, 2022):
        for u, cur in annual[b].items():
            if not cur["can_start"]:
                continue
            prev = annual[b - 1].get(u)
            if (
                not prev
                or not prev["can_lag"]
                or not all(prev[k] == cur[k] for k in ("form", "sector", "abbr"))
            ):
                continue
            if prev["stop"] + 12 != cur["stop"]:
                continue
            values = {}
            for k in ["F", "T", "K", "N", "S", "PT", "tuition", "state", "instruction"]:
                values[k] = cur[k]
                values[k + "_lag"] = prev[k]
            for k in ["annual", "short", "other"]:
                values[k] = cur[k]
            values["share_annual"] = cur["annual"] / cur["N"]
            values["share_short"] = cur["short"] / cur["N"]
            values["scorable"] = False
            rebuilt[(u, b)] = values
            if not all(u in annual[z] for z in (b + 1, b + 2, b + 3)):
                continue
            follow = [annual[b + h][u] for h in (2, 3)]
            if any(q[k] is None for k in ("S", "F") for q in follow):
                continue
            f_ok = all(q["F"] <= cur["F"] * 19 // 20 for q in follow)
            s_ok = all(q["S"] >= (cur["S"] * 49 + 49) // 50 for q in follow)
            s_strict = all(q["S"] >= cur["S"] for q in follow)
            values.update(
                scorable=True,
                F_event=int(f_ok),
                S_event=int(s_ok),
                S_strict=int(s_strict),
                Y=int(s_ok and f_ok),
                Y_strict=int(s_strict and f_ok),
                F_h2=follow[0]["F"],
                F_h3=follow[1]["F"],
                S_h2=follow[0]["S"],
                S_h3=follow[1]["S"],
            )
    a = pd.DataFrame.from_dict(rebuilt, orient="index").sort_index()
    b = pd.read_parquet(OUT / "cohort.parquet").set_index(["UNITID", "year"]).sort_index()
    assert len(a.index.symmetric_difference(b.index)) == 0, a.index.symmetric_difference(b.index)[:10]
    rows = []
    for key in a:
        sel = a.scorable if key.endswith(("_h2", "_h3")) else slice(None)
        orig = b.loc[sel, key].astype("float64").fillna(-1e20)
        rep = a.loc[sel, key].astype("float64").fillna(-1e20)
        failures = int((orig.to_numpy() != rep.to_numpy()).sum())
        rows.append(dict(check=key, records=len(orig), failures=failures))
    table = pd.DataFrame(rows)
    table.to_csv(RES / "independent_raw_check.csv", index=False)
    print("records", len(a), "field comparisons", table.records.sum(), "failures", table.failures.sum())
    if table.failures.sum():
        raise AssertionError(table[table.failures > 0])


if __name__ == "__main__":
    main()
