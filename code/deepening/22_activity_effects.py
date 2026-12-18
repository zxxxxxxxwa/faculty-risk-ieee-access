"""Matched changes in annual student credit activity. All log differences multiplied by 100."""

from matching import *

m = importlib.import_module("21_activity_match")
e = importlib.import_module("11_events")


def delta(a, g):
    return 0.5 * (a[g + "_2"] + a[g + "_3"]) - a[g]


def contributions(b):
    vol = delta(b, "credit_all")
    per = delta(b, "credit_per_staff")
    person = delta(b, "credit_per_student")
    staff = 50 * (np.log(b.staff_2 / b.staff) + np.log(b.staff_3 / b.staff))
    stud = 50 * (np.log(b.students_2 / b.students) + np.log(b.students_3 / b.students))
    assert np.allclose(vol - staff, per) and np.allclose(vol - stud, person)
    return dict(
        credit_per_staff=per, credit_all=vol, credit_per_student=person, staff=staff, student_fte=stud
    )


def main():
    d = m.panel()
    w = read("IIIc_weights.parquet", OUT)
    supp = read("IIIc_support.csv", OUT)
    assert supp.loc[supp.spec.ne("semester"), "max_final"].le(0.10).all()
    rows = []
    changes = []
    paths = []
    pieces = []
    other = []
    for row in supp.itertuples():
        g, s = row.outcome, row.spec
        b = e.matched(d, w, g, s)
        if g != "annual_fte":
            assert b.same_calendar.all()
        v = delta(b, g)
        assert v.notna().all()
        if g in m.tests:
            role = "main" if s == "main" else "check" if s in CHECKS else "diagnostic"
        else:
            role = "diagnostic"
        tag = dict(family="IIIc", test=g, spec=s, role=role, balanced=row.max_final <= 0.1)
        fit = e.contrast(b, v)
        rows.append(
            dict(
                **tag,
                **fit,
                pct=100 * np.expm1(fit["estimate"] / 100),
                lo_pct=100 * np.expm1(fit["lo"] / 100),
                hi_pct=100 * np.expm1(fit["hi"] / 100),
            )
        )
        changes.append(
            b[KEY + ["w", "block", "Y", "SECTOR", "STABBR"]].assign(
                test=g, spec=s, delta=v, base=b[g], post=b[g] + v
            )
        )
        if s in ["main", "extra_leads"]:
            for h in [-3, -2, -1, 1, 2, 3]:
                z = b[g + "_" + str(h)] - b[g]
                paths.append(dict(**tag, h=h, **e.contrast(b, z)))
        if s == "main":
            for name, res in [
                ("state", e.contrast(b, v, "STABBR")),
                ("prior", e.contrast(b, v, weight="prior")),
            ]:
                other.append(dict(**tag, check=name, **res))
        if g in m.tests:
            for name, z in contributions(b).items():
                pieces.append(dict(**tag, quantity=name, **e.contrast(b, z)))
    out = adjust(pd.DataFrame(rows), {"IIIc": 3})
    write(out, "IIIc_estimates.csv")
    write(pd.concat(changes, ignore_index=True), "IIIc_changes.parquet")
    write(paths, "IIIc_paths.csv")
    write(pieces, "IIIc_components.csv")
    write(other, "IIIc_diagnostics.csv")
    print(
        out.loc[
            (out.role != "diagnostic") | out.spec.eq("main"),
            [
                "test",
                "spec",
                "n_T",
                "n_C",
                "T_estimate",
                "C_estimate",
                "estimate",
                "lo",
                "hi",
                "p",
                "holm",
            ],
        ]
        .round(8)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
