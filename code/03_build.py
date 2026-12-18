"""Construct linked school-year files and the at-risk cohort before any forecast scoring.
The horizon join is separate and never changes baseline eligibility.
"""

import argparse
from ipeds import *

FT = {10: "F", 20: "T", 30: "K", 40: "N", 41: "other", 42: "annual", 43: "short"}
M = ["tuition", "state", "instruction"]
PARTS = ["T", "K", "N"]
CONTRACT = ["other", "annual", "short"]


def reliable(frame, field, nonnegative=True):
    x = frame[field]
    flag = frame[{"EAPFTTYP": "XEAPFTTY", "EAPFTMED": "XEAPFTMD"}.get(field, "X" + field)]
    mask = flag.isin(QUAL) & x.notna() & ((flag != "Z") | (x == 0))
    if nonnegative:
        mask &= x.ge(0)
    return x.where(mask)


def resolve(d, total, parts, flagprefix):
    """Never use an imputed value. Omitted structural rows only, unique nonnegative solution."""
    cnt = d[parts].isna().sum(axis=1)
    rem = d[total] - d[parts].sum(axis=1)
    structural = pd.concat([d[p].notna() | d["x_" + p].isna() for p in parts], axis=1).all(axis=1)
    solve = structural & (cnt > 0) & ((rem == 0) | ((cnt == 1) & (rem > 0)))
    d[flagprefix + "_recover0"] = np.where(solve & (rem == 0), cnt, 0)
    d[flagprefix + "_recoverpos"] = np.where(solve & (rem > 0), cnt, 0)
    for p in parts:
        d.loc[solve & d[p].isna(), p] = rem.loc[solve & d[p].isna()]
    d[flagprefix + "_ok"] = d[parts].sum(axis=1, min_count=len(parts)).eq(d[total]) & d[total].notna()


def staff(d, sec):
    """EAP and rank-based SIS independently tabulated from the same HR component."""
    field = "EAPFT" if sec == "EAP" else "SISTOTL"
    d = d.copy()
    if sec == "EAP":
        d["FACSTAT"] = d.EAPCAT - 21000
    d = d[d.FACSTAT.isin([0, *FT])].copy()
    d["v"] = reliable(d, field)
    a = (
        d.pivot(index="UNITID", columns="FACSTAT", values="v")
        .reindex(columns=FT.keys())
        .rename(columns=FT)
    )
    x = (
        d.pivot(index="UNITID", columns="FACSTAT", values="X" + field)
        .reindex(columns=FT.keys())
        .rename(columns=FT)
        .add_prefix("x_")
    )
    data = pd.concat([a, x], axis=1)
    resolve(data, "F", PARTS, "structure")
    resolve(data, "N", CONTRACT, "contract")
    if sec == "EAP":
        grand = d[d.FACSTAT == 0].set_index("UNITID")
        pt = reliable(grand, "EAPPT")
        # If not applicable and total instruction exactly equals all FT, PT is known to be zero.
        solved = (grand.XEAPPT == "A") & reliable(grand, "EAPTOT").eq(reliable(grand, "EAPFT"))
        data["all_FT"] = reliable(grand, "EAPFT")
        detail = d[d.FACSTAT == 10].set_index("UNITID")
        data["nonmed_F"] = reliable(detail, "EAPFTTYP")
        # Known absence only when the headcount identity holds.
        med = reliable(detail, "EAPFTMED")
        data["med_F"] = med.mask(
            (detail.XEAPFTMD == "A") & reliable(detail, "EAPFTTYP").eq(reliable(detail, "EAPFT")), 0
        )
        data["nonmed_F"] = data.nonmed_F.mask(
            data.med_F.eq(data.F) & data.nonmed_F.isna() & detail.XEAPFTTY.eq("A"), 0
        )
        data["x_med_F"] = detail.XEAPFTMD
        data["x_nonmed_F"] = detail.XEAPFTTY
        data["x_PT"] = grand.XEAPPT
        data["PT0"] = solved
        data["PT"] = pt.mask(solved, 0)
    return data.rename_axis(columns=None)


def fy_date(x):
    month = x // 10000
    year = x % 10000
    return (year * 12 + month).where(month.between(1, 12) & year.between(2000, 2030))


def finance(y, audit):
    tables = []
    for k, fs in MONEY.items():
        df = read_table(y, k, audit).set_index("UNITID")
        g = pd.DataFrame(index=df.index)
        for field, target in zip(fs, M):
            # Monetary amounts are signed if the institution records a refund.
            g[target] = reliable(df, field, nonnegative=False)
            g["x_" + target] = df["X" + field]
        g["actual_form"] = 4 if k == "F1A" else 2
        tables.append(g)
    return pd.concat(tables, verify_integrity=True)


def annual(y, audit, quality, joined):
    hd = read_table(y, "HD", audit).set_index("UNITID")
    flags = read_table(y, "FLAGS", audit).set_index("UNITID")
    ic = read_table(y, "IC", audit).set_index("UNITID")
    e = read_table(y, "EAP", audit)
    s = read_table(y, "SIS", audit)
    ef = read_table(y, "EF", audit)
    for table, field, k, index in [
        (e, "EAPFT", "EAP", "EAPCAT"),
        (e, "EAPPT", "EAP", "EAPCAT"),
        (s, "SISTOTL", "SIS", "FACSTAT"),
        (ef, "EFTOTLT", "EF", "EFALEVEL"),
    ]:
        m = table[index].isin({"EF": [21], "SIS": [0, *FT], "EAP": [21000] + [21000 + i for i in FT]}[k])
        for (cat, flag), count in table[m].groupby([index, "X" + field], dropna=False).size().items():
            quality.append(dict(year=y, section=k, field=field, code=cat, xflag=flag, n=count))
    f = staff(e, "EAP")
    check = staff(s, "SIS")
    stu = ef[ef.EFALEVEL == 21].set_index("UNITID")
    student = pd.DataFrame({"S": reliable(stu, "EFTOTLT"), "x_S": stu.XEFTOTLT})
    hd["merger_target"] = hd.index.isin(hd.loc[hd.NEWID > 0, "NEWID"])
    hd["in_directory"] = True
    flags["in_flags"] = True
    tables = {
        "FLAGS": flags,
        "IC": ic,
        "EAP": f,
        "EF": student,
        "SIS": check[list(FT.values()) + ["structure_ok", "contract_ok"]].add_prefix("sis_"),
    }
    if y <= 2021:
        tables["finance"] = finance(y, audit)
    d = hd
    for k, t in tables.items():
        joined.append(
            dict(
                year=y,
                section=k,
                hd_schools=len(hd),
                has_row=len(t),
                matched=len(hd.index.intersection(t.index)),
                no_hd=len(t.index.difference(hd.index)),
                hd_only=len(hd.index.difference(t.index)),
            )
        )
        d = d.join(t, how="left", validate="one_to_one")
    d["year"] = y
    d["target_pop"] = (
        d.STABBR.isin(STATES)
        & (d.CYACTIVE == 1)
        & d.SECTOR.isin([1, 2])
        & (d.DEGGRANT == 1)
        & (d.PSET4FLG == 1)
    )
    d["closed_reported"] = d.CLOSEDAT.notna() & ~d.CLOSEDAT.isin(["-2", "-1", "0"])
    # Use the directory's active indicator. Historical closure dates can be ambiguous
    # for a newly opened unit. Save both checks, never derive exposure from later status.
    d["id_clear"] = (d.CYACTIVE == 1) & (d.NEWID == -2) & (~d.merger_target)
    d["respond_hs"] = (
        (d.STAT_HR == 1) & (d.STAT_EAP == 1) & (d.STAT_EF == 1) & (d.IMP_HR == -2) & (d.IMP_EF == -2)
    )
    d["independent_hs"] = d[["PRCH_HR", "PRCH_EF", "IDX_HR", "IDX_EF"]].eq(-2).all(axis=1)
    d["follow_continuous"] = d["id_clear"] & d["respond_hs"] & d["independent_hs"]
    d["obs_hs"] = d.follow_continuous & d.F.notna() & d.S.notna()
    if y <= 2021:
        d["fy_beg"] = fy_date(d.FYBEG)
        d["fy_end"] = fy_date(d.FYEND)
        d["fy_duration"] = 1 + d.fy_end - d.fy_beg
        d["fy_ok"] = (d.fy_duration == 12) & d.fy_end.between(y * 12 - 2, y * 12 + 9)
        d["independent_fin"] = (d.PRCH_F == -2) & (d.IDX_F == -2)
        d["has_fin"] = (
            (d.STAT_F == 1) & (d.IMP_F == -2) & d.actual_form.eq(d.FORM_F) & d[M].notna().all(axis=1)
        )
    for k in ["structure_ok", "contract_ok", "sis_structure_ok", "sis_contract_ok", "PT0"]:
        d[k] = d[k].eq(True)
    return d.reset_index()


def align(panel, offset, fields, suffix):
    """Join only exact calendar matches, never previous/next available observation."""
    a = panel[KEY + fields].copy()
    a["year"] = a["year"] - offset
    return a.rename(columns={c: c + suffix for c in fields})


def baselines(panel, end):
    obs = panel[panel.year.between(2013, end)].copy()
    prior = [
        "F",
        "S",
        *PARTS,
        "PT",
        *M,
        "obs_hs",
        "structure_ok",
        "independent_fin",
        "has_fin",
        "fy_ok",
        "fy_end",
        "FORM_F",
        "SECTOR",
        "STABBR",
    ]
    obs = obs.merge(align(panel, -1, prior, "_lag"), on=KEY, how="left", validate="1:1")
    # All filters below can be applied at the baseline release without a future join.
    filters = [
        ("directory", pd.Series(True, index=obs.index)),
        ("scope", obs.target_pop),
        ("comparable_HR_EF", obs.obs_hs),
        ("size", obs.F.ge(50) & obs.S.gt(0)),
        ("track", obs.N.gt(0) & (obs.F - obs.N).gt(0) & obs.TENURSYS.eq(1)),
        ("accounting", obs.structure_ok & obs.contract_ok & obs.PT.notna()),
        ("independent_finance", obs.independent_fin.eq(True)),
        ("reliable_finance", obs.has_fin.eq(True) & obs.fy_ok.eq(True)),
        (
            "comparable_previous",
            obs.obs_hs_lag.eq(True)
            & obs.F_lag.gt(0)
            & obs.S_lag.gt(0)
            & obs.structure_ok_lag.eq(True)
            & obs.PT_lag.notna()
            & obs.SECTOR.eq(obs.SECTOR_lag)
            & obs.STABBR.eq(obs.STABBR_lag),
        ),
        (
            "eligible",
            obs.independent_fin_lag.eq(True)
            & obs.has_fin_lag.eq(True)
            & obs.fy_ok_lag.eq(True)
            & obs.FORM_F.eq(obs.FORM_F_lag)
            & (obs.fy_end - obs.fy_end_lag).eq(12),
        ),
    ]
    flow = []
    keep = filters[0][1].copy()
    obs["excluded_at"] = ""
    for step, (label, test) in enumerate(filters):
        exclude = keep & ~test
        obs.loc[exclude, "excluded_at"] = label
        keep = keep & test
        flow += [
            dict(
                year=y,
                step=step,
                stage=label,
                n=int(keep.loc[g.index].sum()),
                excluded=int(exclude.loc[g.index].sum()),
            )
            for y, g in obs.groupby("year")
        ]
    save_csv(obs[KEY + ["excluded_at"]], "eligibility_by_school.csv")
    save_csv(pd.DataFrame(flow), "sample_flow.csv")
    b = obs[keep].sort_values(KEY).reset_index(drop=True)
    assert (b["F"].eq(b[PARTS].sum(axis=1, min_count=3))).all()
    assert (b.N == b[CONTRACT].sum(axis=1, min_count=3)).all()
    for c in CONTRACT:
        b["share_" + c] = b[c] / b.N
    b["share_year_or_less"] = (b.annual + b.short) / b.N
    assert np.allclose(b[["share_" + c for c in CONTRACT]].sum(axis=1), 1)
    return b


def attach_outcomes(b, panel):
    """Outcomes use future quantities and assessment status only. No data from h=1 enter X."""
    long = b.copy()
    future = [
        "id_clear",
        "respond_hs",
        "independent_hs",
        "follow_continuous",
        "merger_target",
        "CYACTIVE",
        "in_directory",
        "closed_reported",
        "CALSYS",
    ]
    for h in [1, 2, 3]:
        fields = future + (
            ["F", "S", "x_F", "x_S", "obs_hs", "sis_F", "all_FT", "nonmed_F", "med_F"] if h > 1 else []
        )
        long = long.merge(align(panel, h, fields, "_h" + str(h)), on=KEY, how="left", validate="1:1")
    long["loss_reason"] = ""

    def missing(mask, reason):
        mask = mask & long.loss_reason.eq("")
        long.loc[mask, "loss_reason"] = reason

    for h in [1, 2, 3]:

        def get(k):
            return long[k + "_h" + str(h)]

        missing(~get("in_directory").eq(True) | ~get("CYACTIVE").eq(1), "inactive_or_absent")
        missing(~get("id_clear").eq(True), "merger")
        missing(~get("independent_hs").eq(True), "consolidated")
        missing(~get("respond_hs").eq(True), "interrupted_or_imputed")
        if h != 1:
            missing(~get("obs_hs").eq(True), "missing_count")
    long["scorable"] = long.loss_reason.eq("")
    # Integer comparisons are inclusive, also for exact 5% and 2% boundaries.
    long["Fmax"] = long[["F_h2", "F_h3"]].max(axis=1, skipna=False)
    long["Smin"] = long[["S_h2", "S_h3"]].min(axis=1, skipna=False)
    a = 100 * long.Fmax <= 95 * long.F
    q = 100 * long.Smin >= 98 * long.S
    strict = long.Smin >= long.S
    for field, z in [
        ("F_event", a),
        ("S_event", q),
        ("S_strict", strict),
        ("Y", a & q),
        ("Y_strict", a & strict),
    ]:
        long[field] = z.astype("Int8").where(long.scorable)
    for k, expr in [("F_margin", long.Fmax / long.F - 1), ("S_margin", long.Smin / long.S - 1)]:
        long[k] = expr.where(long.scorable)
    assert long.loc[~long.scorable, "Y"].isna().all() and long.loc[long.scorable, "Y"].notna().all()
    return long


def diagnostics(panel, base, allrows):
    # SIS is a separate table from the same collection. Never impute EAP values from SIS.
    cross = []
    discrepancies = []

    def check(d, source, keys, yearname="year", ending=""):
        for y, g in d.groupby(yearname):
            for c in keys:
                first = g[c + ending]
                second = g["sis_" + c + ending]
                both = first.notna() & second.notna()
                bad = both & first.ne(second)
                cross.append(
                    dict(
                        scope=source,
                        base_year=y,
                        measure=c,
                        n=len(g),
                        both=both.sum(),
                        equal=(both & first.eq(second)).sum(),
                        different=bad.sum(),
                        missing=(~both).sum(),
                    )
                )
                for i in g.index[bad]:
                    discrepancies.append(
                        dict(
                            scope=source,
                            base_year=y,
                            measure=c,
                            UNITID=g.loc[i, "UNITID"],
                            EAP=first.at[i],
                            SIS=second.at[i],
                        )
                    )

    check(base, "baseline", list(FT.values()))
    for h in [2, 3]:
        check(allrows[allrows.scorable], f"h{h}", ["F"], ending=f"_h{h}")
    save_csv(pd.DataFrame(cross), "sis_crosscheck.csv")
    save_csv(
        pd.DataFrame(discrepancies, columns=["scope", "base_year", "measure", "UNITID", "EAP", "SIS"]),
        "sis_discrepancies.csv",
    )
    qc = []
    for y, g in base.groupby("year"):
        qc.append(
            dict(
                year=y,
                n=len(g),
                schools=g.UNITID.nunique(),
                gasb=g.FORM_F.eq(4).sum(),
                public=g.SECTOR.eq(1).sum(),
                private=g.SECTOR.eq(2).sum(),
                PT_known_zero=g.PT0.sum(),
                structure_zero_cells=g.structure_recover0.sum(),
                structure_positive_cells=g.structure_recoverpos.sum(),
                contract_zero_cells=g.contract_recover0.sum(),
                contract_positive_cells=g.contract_recoverpos.sum(),
                contract_rows_recovered=(g.contract_recover0 + g.contract_recoverpos > 0).sum(),
                any_short=(g.short > 0).sum(),
                any_annual=(g.annual > 0).sum(),
                any_other=(g.other > 0).sum(),
                mean_annual_share=g.share_annual.mean(),
                mean_short_share=g.share_short.mean(),
                median_N=g.N.median(),
            )
        )
    save_csv(pd.DataFrame(qc), "measurement_audit.csv")
    for group, cols in [("all", ["year"]), ("sector", ["year", "SECTOR"])]:
        out = allrows.assign(disposition=allrows.loss_reason.replace({"": "scored"}))
        freq = out.groupby(cols + ["disposition"]).size().unstack(fill_value=0)
        freq["eligible"] = freq.sum(axis=1)
        freq["coverage"] = freq["scored"] / freq.eligible
        save_csv(freq.reset_index(), "followup_" + group + ".csv")


def main(last):
    rowaudit = []
    quality = []
    joins = []
    pieces = []
    for y in range(2012, last + 1):
        pieces.append(annual(y, rowaudit, quality, joins))
        print("panel year", y, len(pieces[-1]), flush=True)
    panel = pd.concat(pieces, ignore_index=True).sort_values(KEY)
    assert not panel.duplicated(KEY).any()
    save_csv(pd.DataFrame(rowaudit), "input_sizes.csv")
    save_csv(pd.DataFrame(quality), "input_flags.csv")
    save_csv(pd.DataFrame(joins), "join_audit.csv")
    panel.to_parquet(OUT / "panel.parquet", index=False)
    b = baselines(panel, last - 3)
    b.to_parquet(OUT / "baseline.parquet", index=False)
    d = attach_outcomes(b, panel)
    assert b[KEY].equals(d[KEY])
    d.to_parquet(OUT / "cohort.parquet", index=False)
    diagnostics(panel, b, d)
    visible = KEY + [
        "SECTOR",
        "STABBR",
        "F",
        "T",
        "K",
        "N",
        "PT",
        "annual",
        "short",
        "other",
        "share_annual",
        "share_short",
        "S",
        *M,
        "FORM_F",
        "FYBEG",
        "FYEND",
        "F_h2",
        "F_h3",
        "S_h2",
        "S_h3",
        "F_event",
        "S_event",
        "S_strict",
        "Y",
        "Y_strict",
        "scorable",
        "loss_reason",
    ]
    save_csv(d[visible], "cohort.csv")
    dev = d[(d.year <= 2015) & d.scorable].copy()
    dev.to_parquet(OUT / "development.parquet", index=False)
    print(
        "eligible",
        len(b),
        "scorable",
        int(d.scorable.sum()),
        "schools",
        d.loc[d.scorable, "UNITID"].nunique(),
    )
    print(
        "development outcomes ONLY",
        dev.groupby("year")[["Y", "F_event", "S_event"]].agg(["size", "sum", "mean"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", type=int, choices=range(2018, 2025), default=2024)
    main(parser.parse_args().end)
