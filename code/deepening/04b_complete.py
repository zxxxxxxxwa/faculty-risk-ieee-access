"""Extend the ledger where the row total, the PT cell, the FT hierarchy and SIS all agree.
The unamended panel and ledgers stay intact. Read OC to verify PT & FT totals.
"""

from support import *
import zipfile

m = importlib.import_module("03_sources")
l = importlib.import_module("04_ledger")
PTMAP = {21000: "all", **{k: m.NH[k] for k in range(21010, 21044) if k in m.NH}, 21050: "without"}
FTMAP = {k: v for k, v in PTMAP.items() if k not in (21000, 21050)}
codes = {1210: "total", 2210: "FT", 3210: "PT", 4400: "GA", 4410: "TA"}


def eap(y):
    # Efficient read: all kept fields are ASCII in every original member.
    f = src.source(y, "EAP")
    with zipfile.ZipFile(f) as z:
        key = src.original(z)
        fields = ["UNITID", "EAPCAT", "EAPFT", "EAPPT", "EAPTOT", "XEAPFT", "XEAPPT", "XEAPTOT"]
        v = pd.read_csv(
            z.open(key),
            encoding="latin1",
            usecols=lambda s: src.rename(s) in fields,
            na_values=[".", " ", ""],
            keep_default_na=False,
            skipinitialspace=True,
            low_memory=False,
        )
        v.columns = m.cols(v.columns)
    v = v[v.EAPCAT.isin(PTMAP)].copy()
    check_key(v, ["UNITID", "EAPCAT"])
    for name in ["EAPFT", "EAPPT", "EAPTOT"]:
        v[name] = pd.to_numeric(v[name], errors="raise")
        v["X" + name] = v["X" + name].str.strip()
    ft = m.build.reliable(v, "EAPFT")
    pt = m.build.reliable(v, "EAPPT")
    tot = m.build.reliable(v, "EAPTOT")
    prove = v.XEAPFT.eq("A") & tot.notna() & pt.eq(tot) & v.EAPCAT.isin(FTMAP)
    provePT = v.XEAPPT.eq("A") & tot.notna() & ft.eq(tot)
    rows = v[prove].copy()
    rows["field"] = rows.EAPCAT.map(FTMAP)
    rows["year"] = y
    rows["before"] = np.nan
    rows["structural"] = 0.0
    # Recode only the working copy, keeping a separate cell-level proof.
    v.loc[prove, ["EAPFT", "XEAPFT"]] = [0.0, "Z"]
    v.loc[provePT, ["EAPPT", "XEAPPT"]] = [0.0, "Z"]
    a = m.widen(v, "EAPCAT", "EAPFT", FTMAP)
    p = m.widen(v, "EAPCAT", "EAPPT", PTMAP)
    for sec, w in [("EAP_FT2", a), ("EAP_PT", p)]:
        if sec.endswith("PT"):
            m.exact(w, y, sec, "all", ["F", "without"])
        m.exact(w, y, sec, "F", ["T", "K", "N"])
        m.exact(w, y, sec, "N", ["annual", "short", "other"])
    return (a, p, rows)


def oc(y):
    tab = m.source(y, "S{}_OC", ["HRTOTLT", "XHRTOTLT"], "STAFFCAT")
    assert set(codes) <= set(tab.STAFFCAT)
    m.metadata(y, "S{}_OC", ["UNITID", "STAFFCAT", "HRTOTLT"], "STAFFCAT", codes)
    z = m.widen(tab, "STAFFCAT", "HRTOTLT", codes)
    m.exact(z, y, "S_OC", "total", ["FT", "PT"])
    return z.add_prefix("oc_")


def one(g, y):
    a, p, proof = eap(y)
    z = g.set_index("UNITID").copy()
    a = a.reindex(z.index)
    p = p.reindex(z.index)
    z["strict_structure"] = z.structure_ok
    z["strict_contract"] = z.contract_ok
    for k in FTMAP.values():
        assert (z[k].isna() | a[k].isna() | z[k].eq(a[k])).all()
    # Only fill if SIS reports the same partition (including provable structural 0s).
    eligible = a.ok_F.eq(True) & z.sis_structure_ok
    for k in ["F", "T", "K", "N"]:
        eligible &= a[k].eq(z["sis_" + k])
    detail = eligible & a.ok_N.eq(True) & z.sis_contract_ok
    for k in ["annual", "short", "other"]:
        detail &= a[k].eq(z["sis_" + k])
    z["add_str"] = eligible & ~z.structure_ok
    z["add_con"] = detail & ~z.contract_ok
    for k in ("T", "K", "N", "annual", "short", "other"):
        idx = z["add_str" if k in ("T", "K", "N") else "add_con"]
        z.loc[idx, k] = a.loc[idx, k]
    z.loc[z.add_str, "structure_ok"] = True
    z.loc[z.add_con, "contract_ok"] = True
    z["J"] = (z["T"] + z.K).where(z.structure_ok)
    z["AL"] = (z.annual + z.short).where(z.contract_ok)
    proof["used"] = False
    proof["sis_value"] = np.nan
    for k in FTMAP.values():
        take = proof.field.eq(k)
        ids = proof.loc[take, "UNITID"]
        proof.loc[take, "used"] = ids.isin(
            z.index[z["add_str" if k in ("F", "T", "K", "N") else "add_con"]]
        )
        proof.loc[take, "sis_value"] = ids.map(z["sis_" + k])
    assert proof.loc[proof.used, "sis_value"].eq(0).all()
    q = p.ok_all.eq(True) & p["all"].eq(z.PT) & z.follow_continuous
    z["pt_fac"] = p.F.where(q)
    z["pt_nonfac"] = p.without.where(q)
    z["pt_N"] = p.N.where(q & p.ok_F.eq(True))
    z["pt_J"] = (p["T"] + p.K).where(q & p.ok_F.eq(True))
    z["pt_AL"] = (p.annual + p.short).where(q & p.ok_F.eq(True) & p.ok_N.eq(True))
    z = z.join(oc(y), how="left", validate="1:1")
    z["oc_valid"] = z.follow_continuous & z.STAT_S.eq(1) & z.oc_ok_total.eq(True)
    z["TA"] = z.oc_TA.where(z.oc_valid)
    for k, c in [("PT", "PT"), ("FT", "all_FT")]:
        z["oc_test_" + k] = z.oc_valid & z[c].notna()
        z["oc_same_" + k] = z["oc_test_" + k] & z["oc_" + k].eq(z[c])
    return z.reset_index(), proof


def main():
    original = order(read("annual.parquet"))
    c = read("cohort.parquet", PRE)
    base = order(read("ledger.parquet"))
    frames = []
    proofs = []
    for y, g in original.groupby("year"):
        z, r = one(g, y)
        print(y, len(r), r.used.sum(), z.add_str.sum(), z.add_con.sum(), flush=True)
        frames.append(z)
        proofs.append(r)
    a = order(pd.concat(frames, ignore_index=True))
    a["SIS_exact"] = a.structure_ok & a.contract_ok
    for k in ["F", "T", "K", "N", "annual", "short", "other"]:
        a["SIS_exact"] &= a[k].eq(a["sis_" + k])
    from split_contract import extend

    a = extend(a)
    write(pd.concat(proofs, ignore_index=True), "eap_proof.csv", DATA)
    write(m.audit, "oc_tables.csv", DATA)
    write(m.flags, "oc_flags.csv", DATA)
    write(m.parts, "oc_identities.csv", DATA)
    write(m.dictionaries, "oc_dict.csv", DATA)
    add = [
        "strict_structure",
        "strict_contract",
        "add_str",
        "add_con",
        "pt_fac",
        "pt_nonfac",
        "pt_N",
        "pt_J",
        "pt_AL",
        "oc_TA",
        "oc_GA",
        "oc_PT",
        "oc_FT",
        "oc_valid",
        "TA",
        "oc_same_PT",
        "oc_test_PT",
        "oc_same_FT",
        "oc_test_FT",
        "SIS_exact",
    ]
    write(
        a[
            KEY
            + [
                "F",
                "T",
                "K",
                "N",
                "J",
                "annual",
                "short",
                "other",
                "AL",
                "multi",
                "indef",
                "structure_ok",
                "contract_ok",
                *add,
            ]
        ],
        "verified_partitions.parquet",
        DATA,
    )
    # Keep quality() output identical to initial except the separately recorded SIS flag.
    aux = read("annual.parquet")
    ef = aux.id_clear & aux.STAT_EF.eq(1) & aux.IMP_EF.eq(-2) & aux.PRCH_EF.eq(-2) & aux.IDX_EF.eq(-2)
    assert aux[KEY].equals(a[KEY])
    a["ratio_item"] = aux.STUFACR.where(ef & aux.STUFACR.gt(0))
    a["ret_exact"] = aux.ret_calc.where(ef & aux.ret_ok.eq(True))
    for col, r in [("pt_head", 1), ("pt_half", 2), ("pt_quarter", 4)]:
        den = r * a.all_FT + a.PT
        a[col] = 100 * a.PT.where(a.follow_continuous) / den.where(den > 0)
    d = l.ledger(l.baseline(a, c))
    assert d[KEY].equals(base[KEY])
    for col in ["F", "N", "S", "PT", "Q10", "Y", "D_F", "hr_N", "hr_F", "hr_J", "P"]:
        assert np.allclose(base[col], d[col], equal_nan=True), col
    hcols = [j for j in add if j != "SIS_exact"]
    d = d.merge(a[KEY + hcols], on=KEY, how="left", validate="1:1")
    for h in (1, 2, 3):
        d = d.merge(l.shift(a, h, hcols), on=KEY, how="left", validate="1:1")
    extra = {}
    for k in ["pt_fac", "pt_nonfac", "pt_N", "pt_J", "pt_AL", "TA"]:
        extra["P_" + k] = 100 * ((d[k + "_2"] + d[k + "_3"]) / 2 - d[k]) / d.F
    extra["oc_all_23"] = d[["oc_same_PT", "oc_same_PT_2", "oc_same_PT_3"]].eq(True).all(axis=1)
    extra["original_EN"] = base.E_N.notna()
    extra["original_EAL"] = base.E_AL.notna()
    d = l.add(d, extra)
    audit = []
    for name, x in [("scored", d), ("students", d[d.R]), ("event", d[d.Y == 1])]:
        for year, t in [("all", x), *list(x.groupby("year"))]:
            audit.append(
                dict(
                    group=name,
                    year=year,
                    n=len(t),
                    orig_EN=t.original_EN.sum(),
                    EN=t.E_N.count(),
                    orig_AL=t.original_EAL.sum(),
                    EAL=t.E_AL.count(),
                    contracts=t.contract3.sum(),
                    sis=t.cross3.sum(),
                    pt_breakdown=t.P_pt_fac.count(),
                    pt_tracks=t.P_pt_J.count(),
                    PT=t.P.count(),
                    TA=t.P_TA.count(),
                    oc_all=t.oc_all_23.sum(),
                )
            )
    q = write(audit, "II_coverage_extended.csv")
    print(q[q.year == "all"].to_string(index=False))
    for lhs, rhs in [
        (d.D_F, d.D_N + d.D_J),
        (d.D_J, d.D_T + d.D_K),
        (d.D_N, d.D_AL + d.D_other),
        (d.D_other, d.D_multi + d.D_indef),
        (d.E_N, d.E_AL + d.E_other),
        (d.P, d.P_pt_fac + d.P_pt_nonfac),
        (d.P_pt_fac, d.P_pt_N + d.P_pt_J),
        (d.balance_F, d.balance_N + d.balance_J),
    ]:
        assert (lhs - rhs).dropna().abs().max() < 1e-9
    tests = []
    for y, s in a[a.UNITID.isin(c.UNITID)].groupby("year"):
        for key in ["PT", "FT"]:
            t = s["oc_test_" + key]
            tests.append(
                dict(
                    year=y,
                    field=key,
                    n=len(s),
                    test=t.sum(),
                    equal=s["oc_same_" + key].sum(),
                    different=(t & ~s["oc_same_" + key]).sum(),
                )
            )
    write(tests, "II_check_oc.csv")
    write(d, "study.parquet", DATA)
    fields = read("II_event_accounts.csv", OUT).columns.tolist() + [
        "original_EN",
        "original_EAL",
        "pt_fac",
        "pt_nonfac",
        "P_pt_fac",
        "P_pt_nonfac",
        "P_pt_N",
        "P_pt_J",
        "P_pt_AL",
        "P_TA",
        "oc_all_23",
        "own_N",
        "own_J",
    ]
    out = d.loc[d.Y == 1, fields].copy()
    out.loc[out.year < 2017, [k for k in fields if k.startswith("H_")]] = np.nan
    write(out, "II_accounts_verified.csv")


if __name__ == "__main__":
    main()
