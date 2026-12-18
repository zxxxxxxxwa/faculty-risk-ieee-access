"""Baseline school-year ledger. All prospective quantities for II-IV use exact year offsets.
Signs: D=loss of stock, P=growth in PT, H=reported hires, balance=hires plus stock loss.
"""

from support import *

YEARS = [1, 2, 3]
STOCK = [
    "F",
    "J",
    "T",
    "K",
    "N",
    "AL",
    "annual",
    "short",
    "other",
    "multi",
    "indef",
    "PT",
    "all_FT",
    "S",
]
FL = ["F", "J", "T", "K", "N", "AL", "annual", "short", "other", "multi", "indef"]
END = [
    "ratio",
    "retention",
    "grad",
    "pt_share",
    "ret_exact",
    "ratio_item",
    "pt_head",
    "pt_half",
    "pt_quarter",
    "grad_base",
    "RRFTCTA",
]
HC = ["H_" + k for k in FL]
QUAL = [
    "TENURSYS",
    "structure_ok",
    "contract_ok",
    "obs_hs",
    "hire_ok",
    "hire_detail_ok",
    "H_reported",
    "H_any",
    "sis_structure_ok",
    "sis_contract_ok",
    "med_F",
    "nonmed_F",
    "MEDICAL",
    "SECTOR",
    "STABBR",
    "H_F_gt_F",
    "id_clear",
    "follow_continuous",
    "STAT_S",
]


def shift(tab, k, fields):
    s = tab[KEY + fields].copy()
    s["year"] -= k
    return s.rename(columns={v: v + "_" + str(k) for v in fields})


def add(d, values):
    assert not set(d) & set(values)
    return pd.concat([d, pd.DataFrame(values, index=d.index)], axis=1)


def controls(d):
    def sym(q):
        a = d[q]
        b = d[q + "_lag"]
        return 2 * (a - b) / (a.abs() + b.abs()).replace(0, 1)

    cols = dict(
        logF=np.log(d.F),
        logS=np.log(d.S),
        fracN=d.N / d.F,
        fracK=d.K / d.F,
        fracPT=d.PT / (d.PT + d.F),
        gF=np.log(d.F / d.F_lag),
        gS=np.log(d.S / d.S_lag),
        gN=d.N / d.F - d.N_lag / d.F_lag,
        tuitionS=np.arcsinh(d.tuition / d.S / 1000),
        costF=np.arcsinh(d.instruction / d.F / 1000),
        stateS=np.arcsinh(d.state / d.S / 1000),
        gTuition=sym("tuition"),
        gCost=sym("instruction"),
        gState=sym("state"),
        medical=d.MEDICAL.eq(1).astype(int),
        private=d.SECTOR.eq(2).astype(int),
        gPT=sym("PT"),
        gK=d.K / d.F - d.K_lag / d.F_lag,
    )
    assert np.isfinite(pd.DataFrame(cols)).all(axis=None)
    return cols


def baseline(a, c):
    d = order(c[c.scorable].copy())
    assert len(d) == 10259
    bs = [
        "UNITID",
        "year",
        "F",
        "T",
        "K",
        "N",
        "annual",
        "short",
        "other",
        "S",
        "PT",
        "all_FT",
        "tuition",
        "instruction",
        "state",
        "SECTOR",
        "STABBR",
        "OBEREG",
        "MEDICAL",
        "FORM_F",
        "HDEGOFR1",
        "Y",
        "Y_strict",
        "S_event",
        "S_strict",
        "F_event",
        "share_annual",
        "share_short",
        "share_year_or_less",
        "F_lag",
        "S_lag",
        "PT_lag",
        "T_lag",
        "K_lag",
        "N_lag",
        "tuition_lag",
        "state_lag",
        "instruction_lag",
    ]
    base = d[bs].copy()
    for k in ["Y", "Y_strict", "S_event", "S_strict", "F_event"]:
        base[k] = base[k].astype("int64")
    extra = [
        "CC",
        "CC_source",
        "CCBASIC",
        "F2D01",
        "F2D10",
        "F2D16",
        "tuition_dependence",
        "RET_PCF",
        "STUFACR",
        "RET_NMF",
        "grad_num",
        "CALSYS",
        "PTD_EF",
        "SIS_exact",
        "H_total",
    ]
    fields = list(dict.fromkeys(STOCK + HC + END + QUAL + extra))
    cols = [k for k in fields if k not in base]
    out = base.merge(a[KEY + cols], on=KEY, how="left", validate="1:1")
    for h in [-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8]:
        if h > 3:
            need = ["id_clear", "grad", "grad_base", "grad_num", "CALSYS", "STABBR", "SECTOR"]
        elif h < 0:
            need = (
                STOCK + END + ["id_clear", "follow_continuous", "contract_ok", "structure_ok", "CALSYS"]
            )
        else:
            need = fields
        out = out.merge(shift(a, h, need), on=KEY, how="left", validate="1:1")
    for k in ["F", "S", "T", "K", "N", "PT"]:
        assert np.allclose(out[k + "_lag"], out[k + "_-1"])
    for h in [2, 3]:
        for k in ["F", "S", "all_FT", "nonmed_F", "med_F"]:
            assert np.allclose(out[k + "_" + str(h)], d[k + "_h" + str(h)], equal_nan=True)
    assert out[KEY].equals(d[KEY])
    return out.copy()


def ledger(d):
    def at(k, h):
        return d[k + "_" + str(h)] if h else d[k]

    def avg(k, hs):
        return sum(at(k, h) for h in hs) / len(hs)

    R = d.S_event.eq(1)
    cut = [100 * at("F", h) <= 95 * d.F for h in YEARS]
    assert (d.Y.eq(1) == (R & cut[1] & cut[2])).all()
    qprev = (d["annual_-1"] + d["short_-1"]) / d["N_-1"].where(d["N_-1"] > 0)
    qprev = qprev.where(d["contract_ok_-1"].eq(True))
    out = dict(
        R=R,
        steady=R & (~cut[1]) & (~cut[2]),
        strict=d.S_strict.eq(1),
        timing=np.where(cut[0], "h1", "h2"),
        early=100 * cut[0].astype(float).where(d.F_1.notna()),
        Q10=d.share_year_or_less * 10,
        Qprev10=qprev * 10,
        Qavg10=(qprev + d.share_year_or_less) * 5,
        A10=d.share_annual * 10,
        L10=d.share_short * 10,
        small_dep=(d.tuition_dependence.ge(0.50) & d.S.le(2000))
        .astype(float)
        .where(d.tuition_dependence.notna() & d.SECTOR.eq(2)),
        small_dep_alt=(d.tuition_dependence.ge(0.60) & d.S.le(2500))
        .astype(float)
        .where(d.tuition_dependence.notna() & d.SECTOR.eq(2)),
        phd=d.CC.between(15, 17).astype(float).where(d.CC > 0),
        phd_old=d.CCBASIC.between(15, 17).astype(float).where(d.CCBASIC > 0),
        grad_8ok=d[["id_clear_" + str(k) for k in range(1, 9)]].eq(True).all(axis=1),
        stable_tenure=d[["TENURSYS_" + str(k) for k in YEARS]].eq(1).all(axis=1),
        stable_sector=d[["SECTOR_" + str(k) for k in YEARS]].eq(d.SECTOR, axis=0).all(axis=1),
        stable_state=d[["STABBR_" + str(k) for k in YEARS]].eq(d.STABBR, axis=0).all(axis=1),
        structure3=d[["structure_ok_" + str(k) for k in YEARS]].eq(True).all(axis=1),
        contract3=d[["contract_ok_" + str(k) for k in YEARS]].eq(True).all(axis=1),
        cross3=d[["SIS_exact_" + str(k) for k in YEARS]].eq(True).all(axis=1),
        hire3=d[["hire_ok_" + str(k) for k in YEARS]].eq(True).all(axis=1) & d.year.ge(2017),
        hire_all_positive=d[["H_reported_" + str(k) for k in YEARS]].eq(True).all(axis=1),
        **controls(d),
    )
    out["timing"] = pd.Series(out["timing"], index=d.index).where(d.Y.eq(1) & d.F_1.notna())
    out["cc_group"] = pd.Series(
        np.select(
            [d.CC.between(15, 17), d.CC.between(18, 20), d.CC.between(21, 23), d.CC.gt(0)],
            ["doctorate", "masters", "bachelors", "other"],
            default="unknown",
        ),
        index=d.index,
    )
    for g in STOCK:
        for h in YEARS:
            v = at(g, h)
            if g in ("T", "K", "N", "J"):
                v = v.where(at("structure_ok", h).eq(True))
            if g in ("AL", "annual", "short", "other", "multi", "indef"):
                v = v.where(at("contract_ok", h).eq(True) & at("structure_ok", h).eq(True))
            delta = d[g] - v
            out["loss_" + g + "_" + str(h)] = delta
            out["D_" + g + "_" + str(h)] = 100 * delta / d.F
        out["loss_" + g] = (out["loss_" + g + "_2"] + out["loss_" + g + "_3"]) / 2
        out["D_" + g] = 100 * out["loss_" + g] / d.F
        out["chg_" + g] = -100 * out["loss_" + g] / d[g].where(d[g] > 0)
    for g in ["N", "J", "AL", "annual", "short", "other", "T", "K"]:
        for tag in ["", "_1", "_2", "_3"]:
            out["E_" + g + tag] = out["D_" + g + tag] - d[g] / d.F * out["D_F" + tag]
    out["front_NJ"] = (out["D_N_1"] - out["D_N_3"] / 3) - (out["D_J_1"] - out["D_J_3"] / 3)
    out["P"] = -out["D_PT"]
    out["P_raw"] = -out["loss_PT"]
    out["Sgrow"] = 0.5 * (np.log(d.S_2 / d.S) + np.log(d.S_3 / d.S))
    out["Fgrow"] = 0.5 * (np.log(d.F_2.where(d.F_2 > 0) / d.F) + np.log(d.F_3.where(d.F_3 > 0) / d.F))
    for g in FL:
        for tag, hs in [("", YEARS), ("_12", [1, 2]), ("_1", [1]), ("_2", [2]), ("_3", [3])]:
            H = avg("H_" + g, hs).where(d.year.ge(2017))
            out["hr_" + g + tag] = 100 * H / d.F
            if g in ("N", "J", "F", "AL", "other"):
                out["own_" + g + tag] = 100 * H / d[g].where(d[g] > 0)
        out["balance_" + g] = 3 * out["hr_" + g] + out["D_" + g + "_3"]
    for tag in ["", "_12", "_1", "_2", "_3"]:
        out["own_NJ" + tag] = out["own_N" + tag] - out["own_J" + tag]
    # Public-service / category switches and stock-flow residuals cannot identify separations.
    return add(d, out).copy()


def quality(a):
    a = a.copy()
    a["SIS_exact"] = a.structure_ok & a.contract_ok
    checks = []
    for k in ["F", "T", "K", "N", "annual", "short", "other"]:
        l = a[k]
        r = a["sis_" + k]
        ok = l.notna() & r.notna()
        a["SIS_exact"] &= ok & l.eq(r)
        for y, z in a.groupby("year"):
            sel = ok & a.year.eq(y)
            checks.append(
                dict(
                    year=y, field=k, comparable=int(sel.sum()), discrepancies=int((sel & l.ne(r)).sum())
                )
            )
    write(checks, "II_check_sis.csv")
    ef = a.id_clear & a.STAT_EF.eq(1) & a.IMP_EF.eq(-2) & a.PRCH_EF.eq(-2) & a.IDX_EF.eq(-2)
    a["ratio_item"] = a.STUFACR.where(ef & a.STUFACR.gt(0))
    a["ret_exact"] = a.ret_calc.where(ef & a.ret_ok.eq(True))
    for col, c in [("pt_head", 1), ("pt_half", 2), ("pt_quarter", 4)]:
        den = c * a.all_FT + a.PT
        a[col] = 100 * a.PT.where(a.follow_continuous) / den.where(den > 0)
    return a


def qc(a, d, c):
    target = a[a.UNITID.isin(c.UNITID)].copy()
    target["flag_limited"] = target.PTD_EF.eq(-2)
    detail = (
        target.groupby(["year", "flag_limited"])
        .agg(
            rows=("UNITID", "size"),
            efratio=("STUFACR", "count"),
            strict_ratio=("ratio", "count"),
            ret_rate=("RET_PCF", "count"),
            strict_ret=("retention", "count"),
            ret_num=("RET_NMF", "count"),
            ret_base=("RRFTCTA", "count"),
            grad=("grad", "count"),
            hire_any=("H_any", "sum"),
            hire_ok=("hire_ok", "sum"),
            gt_current=("H_F_gt_F", "sum"),
        )
        .reset_index()
    )
    write(detail, "II_status_audit.csv")
    # Full arithmetic checks over complete rows; this file also records incomplete margins.
    checks = []

    def equal(name, l, r):
        mask = l.notna() & r.notna()
        n = int(mask.sum())
        err = (l[mask] - r[mask]).abs().max()
        assert err < 1e-8 or n == 0, (name, err)
        checks.append(dict(name=name, comparable=n, not_comparable=len(l) - n, max_diff=err))

    for tag in ["", "_1", "_2", "_3"]:
        for mode in ["loss", "D"]:
            get = lambda g: d[mode + "_" + g + tag]
            equal(mode + "_F" + tag, get("F"), get("N") + get("J"))
            equal(mode + "_J" + tag, get("J"), get("T") + get("K"))
            equal(mode + "_N" + tag, get("N"), get("annual") + get("short") + get("other"))
            equal(mode + "_other" + tag, get("other"), get("multi") + get("indef"))
        equal("excess" + tag, d["E_N" + tag], -d["E_J" + tag])
        equal("excess_N" + tag, d["E_N" + tag], d["E_AL" + tag] + d["E_other" + tag])
        equal("hiring" + tag, d["hr_F" + tag], d["hr_N" + tag] + d["hr_J" + tag])
        equal("hn_contract" + tag, d["hr_N" + tag], d["hr_AL" + tag] + d["hr_other" + tag])
    equal("residual", d.balance_F, d.balance_N + d.balance_J)
    equal("residual_N", d.balance_N, d.balance_AL + d.balance_other)
    write(checks, "II_identities.csv")
    assert d.Y.sum() == 368 and d[d.Y == 1].UNITID.nunique() == 254
    assert (d.hr_F.notna() == d.hire3).all()
    coverage = []
    for k, v in [("scored", d), ("students", d[d.R]), ("control", d[d.steady]), ("event", d[d.Y == 1])]:
        for b, x in [("all", v), *list(v.groupby("year"))]:
            r = x[x.year >= 2017]
            coverage.append(
                dict(
                    group=k,
                    b=b,
                    n=len(x),
                    schools=x.UNITID.nunique(),
                    structure_three=x.structure3.sum(),
                    contract_three=x.contract3.sum(),
                    crosschecked=x.cross3.sum(),
                    early=x.early.count(),
                    EN=x.E_N.count(),
                    EAL=x.E_AL.count(),
                    front=x.front_NJ.count(),
                    PT=x.P.count(),
                    eligible_hire=len(r),
                    hire_three=r.hr_F.count(),
                    hire_detailed=r.hr_AL.count(),
                    h_zero=(r.hire3 & ~r.hire_all_positive).sum(),
                    stable_tenure=x.stable_tenure.sum(),
                    stable_sector=x.stable_sector.sum(),
                    stable_state=x.stable_state.sum(),
                    ratio=x[["ratio_-1", "ratio", "ratio_2", "ratio_3"]].notna().all(axis=1).sum(),
                    ret=x[["retention_-1", "retention", "retention_2", "retention_3"]]
                    .notna()
                    .all(axis=1)
                    .sum(),
                    grad=(
                        x[["grad_-1", "grad", "grad_7", "grad_8"]].notna().all(axis=1) & x.grad_8ok
                    ).sum(),
                )
            )
    z = write(coverage, "II_flow.csv")
    print(z[z.b == "all"].to_string(index=False))
    assert not np.isinf(d.select_dtypes(include=[np.number])).any(axis=None)


def main():
    a = quality(order(read("annual.parquet")))
    c = order(read("cohort.parquet", PRE))
    d = ledger(baseline(a, c))
    qc(a, d, c)
    write(d, "ledger.parquet", DATA)
    # Compact event-level accounts for direct review.
    fields = KEY + [
        "SECTOR",
        "STABBR",
        "Q10",
        "S",
        "S_1",
        "S_2",
        "S_3",
        "Y_strict",
        "timing",
        "hire3",
        "structure3",
        "contract3",
        "cross3",
        "stable_tenure",
        "E_N",
        "E_AL",
        "P",
        "front_NJ",
    ]
    for g in STOCK[:-1]:
        fields += [g] + [g + "_" + str(h) for h in YEARS] + ["loss_" + g, "D_" + g]
    for g in FL:
        fields += ["H_" + g + "_" + str(h) for h in YEARS] + ["hr_" + g, "balance_" + g]
    assert not pd.Index(fields).duplicated().any()
    out = d.loc[d.Y == 1, fields].copy()
    # Do not mix earlier schemes with checked contemporary cohorts in this convenience table.
    out.loc[out.year < 2017, [c for c in fields if c.startswith("H_")]] = np.nan
    write(out, "II_event_accounts.csv")


if __name__ == "__main__":
    main()
