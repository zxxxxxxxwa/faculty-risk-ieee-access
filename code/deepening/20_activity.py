"""Separate, independently reported annual student credit volume.
EFIA report year t+1 covers July t-June t+1. Never used in prediction.
"""

from support import *

m = importlib.import_module("03_sources")
shift = importlib.import_module("04_ledger").shift
fields = "CDACTUA CNACTUA CDACTGA EFTEUG EFTEGD FTEUG FTEGD FTEDPP".split()
status = "STAT_E12 IMP_E12 PRCH_E12 IDX_E12".split()
hd = ["STABBR", "SECTOR", "CYACTIVE", "NEWID"]
series = [
    "credit_per_staff",
    "credit_all",
    "credit_per_student",
    "credit_half",
    "annual_fte",
    "vol",
    "students",
    "staff",
    "fte_total",
]


def extract(y, base):
    k = y - 1
    v = m.source(y, "EFIA{}", fields + ["X" + g for g in fields] + ["ACTTYPE"])
    m.metadata(y, "EFIA{}", ["UNITID", "ACTTYPE"] + fields, "ACTTYPE", [1, 2, 3])
    fl = m.source(y, "FLAGS{}", status) if y == 2025 else m.source(y, "FLAGS", status, new=False)
    if y == 2025:
        dr = m.source(y, "HD{}", hd, strings=["STABBR"])
        m.metadata(y, "FLAGS{}", status)
        m.metadata(y, "HD{}", hd)
        dr["id_clear"] = (
            dr.CYACTIVE.eq(1) & dr.NEWID.eq(-2) & ~dr.UNITID.isin(dr.loc[dr.NEWID.gt(0), "NEWID"])
        )
    else:
        dr = base.loc[base.year.eq(y), ["UNITID", *hd, "id_clear"]]
    a = base[base.year.eq(k)].merge(v, on="UNITID", how="left", validate="1:1")
    a = a.merge(fl, on="UNITID", how="left", validate="1:1").merge(
        dr[["UNITID", "STABBR", "SECTOR", "id_clear"]],
        on="UNITID",
        how="left",
        validate="1:1",
        suffixes=("", "_next"),
    )
    a["report"] = y
    a["link_ok"] = (
        a.id_clear & a.id_clear_next.eq(True) & a.STABBR.eq(a.STABBR_next) & a.SECTOR.eq(a.SECTOR_next)
    )
    a["reported"] = a.STAT_E12.eq(1) & a[status[1:]].eq(-2).all(axis=1)
    a["survey_ok"] = a.reported & a.link_ok & a.follow_continuous
    for name in fields:
        a[name] = m.build.reliable(a, name)
    # All three graduate indicators must agree on non-applicability of regular graduate credit.
    # The professional-practice field is separate.
    a["grad_absent"] = (
        a.XCDACTGA.isin(["A", "Z"]) & a.XEFTEGD.eq("A") & a.XFTEGD.eq("A") & a.CDACTGA.fillna(0).eq(0)
    )
    a["ug"] = a.CDACTUA
    a["grad"] = a.CDACTGA.mask(a.grad_absent, 0)
    a["dpp"] = a.FTEDPP.mask(a.XFTEDPP.eq("A"), 0)
    a["grad_est"] = a.EFTEGD.mask(a.grad_absent, 0)
    a["grad_rep"] = a.FTEGD.mask(a.grad_absent, 0)
    a["standard"] = a.CALSYS.isin([1, 2, 3, 4])
    a["credit_only"] = a.ACTTYPE.eq(2) & (a.CNACTUA.eq(0) | a.XCNACTUA.eq("A"))
    a["scale"] = np.where(a.CALSYS == 2, 2.0 / 3.0, 1.0)
    a["ug_diff"] = a.scale * a.ug / 30 - a.EFTEUG
    a["gd_diff"] = a.scale * a.grad / 24 - a.grad_est
    a["components_ok"] = a.ug.ge(0) & a.grad.ge(0) & (a.ug + a.grad).gt(0)
    a["round_ok"] = a.ug_diff.abs().le(0.500001) & a.gd_diff.abs().le(0.500001)
    a["domain"] = a.survey_ok & a.standard & a.credit_only & a.dpp.eq(0) & a.components_ok
    a["complete"] = a.domain & a["round_ok"]
    a["vol"] = ((a.ug + a.grad) * a.scale).where(a.complete)
    a["fte_total"] = (a.FTEUG + a.grad_rep + a.dpp).where(a.survey_ok)
    a["staff"] = (a.all_FT + a.PT / 3).where(a.survey_ok)
    a["students"] = (a.full_students + a.part_students / 3).where(a.survey_ok)
    a["staff_half"] = (a.all_FT + a.PT / 2).where(a.survey_ok)
    for name, val in [
        ("credit_per_staff", a.vol / a.staff),
        ("credit_all", a.vol),
        ("credit_per_student", a.vol / a.students),
        ("credit_half", a.vol / a.staff_half),
        ("annual_fte", a.fte_total / a.staff),
    ]:
        a[name] = 100 * np.log(val.where(val.gt(0) & np.isfinite(val)))
    note = dict(
        year=k,
        report=y,
        raw=len(v),
        directory=len(a),
        matched=a.ACTTYPE.notna().sum(),
        valid_link=a.link_ok.sum(),
        responses=a.reported.sum(),
        survey=a.survey_ok.sum(),
        domain=a.domain.sum(),
        complete=a.complete.sum(),
        no_graduate=(a.domain & a.grad_absent).sum(),
        failed_round=(a.domain & ~a["round_ok"]).sum(),
        ug_mismatch=(a.domain & ~a.ug_diff.abs().le(0.500001)).sum(),
        gd_mismatch=(a.domain & ~a.gd_diff.abs().le(0.500001)).sum(),
    )
    return a, note


def main():
    a = read("annual.parquet")[KEY + hd + ["CALSYS", "id_clear", "follow_continuous", "all_FT", "PT"]]
    a = a.merge(
        read("student_mix.parquet")[KEY + ["full_students", "part_students"]],
        how="left",
        on=KEY,
        validate="1:1",
    )
    panels = []
    notes = []
    for y in range(2013, 2026):
        t, note = extract(y, a)
        panels.append(t)
        notes.append(note)
        print(y, note["domain"], note["complete"], note["failed_round"], flush=True)
    panel = order(pd.concat(panels, ignore_index=True))
    assert panel.year.eq(panel.report - 1).all()
    write(panel, "activity_annual.parquet", DATA)
    write(notes, "activity_link.csv", DATA)
    for label, rows in [("tables", m.audit), ("flags", m.flags), ("labels", m.dictionaries)]:
        write(rows, "activity_" + label + ".csv", DATA)
    d = order(read("study.parquet"))
    z = d[KEY].merge(panel[KEY + series], on=KEY, how="left", validate="1:1")
    for h in [-3, -2, -1, 1, 2, 3]:
        z = z.merge(shift(panel, h, series), on=KEY, how="left", validate="1:1")
    assert d[KEY].equals(z[KEY])
    # Restrict to the same calendar at the pre-period and all three follow-up observations.
    cal = d[["CALSYS_" + str(h) for h in [-1, 1, 2, 3]]]
    z["same_calendar"] = cal.eq(d.CALSYS, axis=0).all(axis=1)
    z["semester"] = z.same_calendar & d.CALSYS.eq(1)
    write(z, "activity.parquet", DATA)
    for var in series[:5]:
        rows = z[[var, var + "_-1", var + "_2", var + "_3"]].notna().all(axis=1)
        if var != "annual_fte":
            rows &= z.same_calendar
        print(var, int(rows.sum()), int((rows & d.Y.eq(1)).sum()), int((rows & d.steady).sum()))


if __name__ == "__main__":
    main()
