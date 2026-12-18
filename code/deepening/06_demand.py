"""Independent check of enrollment mix using EF A, full-time/part-time splits.
Output has the same keys as the analytical ledger. No selection using new outcomes.
"""

from support import *
import zipfile

m = importlib.import_module("03_sources")
l = importlib.import_module("04_ledger")
FIELDS = {
    1: "all_students",
    21: "full_students",
    41: "part_students",
    2: "undergrad",
    22: "ug_full",
    42: "ug_part",
}


def one(y):
    path = src.source(y, "EF")
    assert src.sha(path) == src.metadata(path)["sha256"]
    with zipfile.ZipFile(path) as z:
        k = src.original(z)
        d = pd.read_csv(
            z.open(k),
            encoding="latin1",
            usecols=lambda c: src.rename(c) in ["UNITID", "EFALEVEL", "EFTOTLT", "XEFTOTLT"],
            skipinitialspace=True,
            keep_default_na=False,
            na_values=[".", " ", ""],
            low_memory=False,
        )
    d.columns = m.cols(d.columns)
    check_key(d, ["UNITID", "EFALEVEL"])
    d["XEFTOTLT"] = d.XEFTOTLT.str.strip()
    v = m.widen(d, "EFALEVEL", "EFTOTLT", FIELDS)
    for pre, terms in [
        ("all_students", ["full_students", "part_students"]),
        ("undergrad", ["ug_full", "ug_part"]),
    ]:
        m.exact(v, y, "EF_A", pre, terms)
        for c in terms:
            v[c] = v[c].where(v["ok_" + pre])
    v["year"] = y
    return v.reset_index()


def main():
    d = order(read("study.parquet"))
    all_annual = order(pd.concat([one(y) for y in range(2012, 2025)], ignore_index=True))
    write(all_annual, "student_mix.parquet", DATA)
    write(m.parts, "mix_audit.csv", DATA)
    fields = [*FIELDS.values()]
    z = d[KEY].merge(all_annual[KEY + fields], on=KEY, how="left", validate="1:1")
    for h in [-1, 1, 2, 3]:
        z = z.merge(l.shift(all_annual, h, fields), on=KEY, how="left", validate="1:1")
    assert d[KEY].equals(z[KEY])

    def fte(s):
        return z["full_students" + s] + z["part_students" + s] / 3

    for tag, field in [("_-1", "S_lag"), ("", "S"), ("_1", "S_1"), ("_2", "S_2"), ("_3", "S_3")]:
        item = z["full_students" + tag]
        assert item.dropna().eq(d.loc[item.notna(), field]).all()
        z["ftemix" + tag] = fte(tag)
    z["partshare"] = z.part_students / z.all_students
    z["ug_prop"] = z.undergrad / z.all_students
    z["part_growth"] = (0.5 * (z.part_students_2 + z.part_students_3) - z.part_students) / z.all_students
    z["demand_growth"] = 0.5 * (np.log(z.ftemix_2 / z.ftemix) + np.log(z.ftemix_3 / z.ftemix))
    z["pre_demand"] = np.log(z.ftemix / z["ftemix_-1"])
    z["on_target"] = d.S_2.mul(100).le(d.S * 105) & d.S_3.mul(100).le(d.S * 105) & d.R
    write(z, "mix.parquet", DATA)
    print(
        z.loc[
            d.Y == 1, ["partshare", "ug_prop", "part_growth", "demand_growth", "pre_demand", "on_target"]
        ].count()
    )
    print("Full-time enrollment within -2% to +5%", z.loc[d.Y == 1, "on_target"].sum())


if __name__ == "__main__":
    main()
