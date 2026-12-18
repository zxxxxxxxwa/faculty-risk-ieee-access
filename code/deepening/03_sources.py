"""Read original survey tables and validate their schema and sparse hierarchies.
National source panel for steps II-IV. No estimates or subgroup selection performed.
"""

from support import *
from io import BytesIO
import zipfile
from collections import Counter

audit = []
flags = []
dictionaries = []
parts = []
linked = []
build = importlib.import_module("03_build")
NH = {
    10000: "total",
    20000: "service",
    21000: "instruction",
    21010: "F",
    21020: "T",
    21030: "K",
    21040: "N",
    21041: "other",
    21042: "annual",
    21043: "short",
    21044: "multi",
    21045: "indef",
    21050: "nonfaculty",
    22000: "research",
    23000: "outreach",
    25000: "other_ed",
    **{k: "occ" + str(k) for k in range(30000, 40000, 1000)},
}
GL = {8: "grad_base", 12: "grad_num", 13: "grad4", 14: "grad5", 15: "grad6"}
DEN = ["STAT_S", "PTD_EF", "STAT_GR", "IMP_GR", "PRCH_GR", "IDX_GR"]
RD = ["RRFTCTA", "RET_NMF", "RET_PCF", "STUFACR"]


def newpath(y, code, dic=False):
    return F / str(y) / (code.format(y) + ("_Dict" if dic else "") + ".zip")


def cols(vol):
    return [src.rename(str(c)) for c in vol]


def source(y, code, select, sub=None, strings=(), new=True):
    file = newpath(y, code) if new else src.source(y, code)
    assert src.sha(file) == src.metadata(file)["sha256"]
    fields = ["UNITID"] + select
    if sub and sub not in fields:
        fields.append(sub)
    with zipfile.ZipFile(file) as z:
        k = src.original(z)
        with z.open(k) as stream:
            if stream.read(3) != b"\xef\xbb\xbf":
                stream.seek(0)
            v = pd.read_csv(
                stream,
                encoding="latin1",
                usecols=lambda s: src.rename(s) in fields,
                na_values=[".", " ", ""],
                keep_default_na=False,
                skipinitialspace=True,
                dtype=str,
                low_memory=False,
            )
            v.columns = cols(v.columns)
        assert set(v) == set(fields), (y, code, set(fields) - set(v))
    for c in v:
        series = v[c].str.strip().replace({"": None, ".": None})
        if c.startswith("X") or c in strings:
            v[c] = series
            if c.startswith("X"):
                for label, n in v[c].fillna("missing").value_counts().items():
                    flags.append(dict(year=y, source=code, field=c, flag=label, rows=n))
        else:
            v[c] = pd.to_numeric(series, errors="raise")
    key = ["UNITID"] + ([sub] if sub else [])
    check_key(v, key)
    v["UNITID"] = v["UNITID"].astype("int64")
    if sub:
        v[sub] = v[sub].astype("int64")
    audit.append(
        dict(
            year=y,
            source=code,
            archive=str(file.relative_to(RAW)),
            csv=k,
            rows=len(v),
            unique_schools=v.UNITID.nunique(),
            unique_key="+".join(key),
            dups=0,
            fields=" ".join(fields),
        )
    )
    return v


def metadata(y, code, fields, category=None, keep=()):
    file = newpath(y, code, True)
    assert src.sha(file) == src.metadata(file)["sha256"]
    with zipfile.ZipFile(file) as z:
        b = z.read(next(k for k in z.namelist() if k.lower().endswith((".xls", ".xlsx"))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        book = pd.ExcelFile(BytesIO(b))
        sheets = {s.strip().lower(): s for s in book.sheet_names}

        def sheet(n):
            a = book.parse(sheets[n], header=None, dtype=str).fillna("")
            a.columns = [str(c).strip().upper() for c in a.iloc[0]]
            return a.iloc[1:].reset_index(drop=True)

        var = sheet("varlist")
        assert set(fields) <= set(var.VARNAME), (code, y, list(var.columns))
        for _, v in var[var.VARNAME.isin(fields)].iterrows():
            dictionaries.append(
                dict(
                    year=y,
                    file=code.format(y),
                    var=v.VARNAME,
                    value="",
                    field="variable",
                    meaning=v.VARTITLE,
                    flag=v.IMPUTATIONVAR,
                )
            )
        desc = sheet("description")
        for _, v in desc[desc.VARNAME.isin(fields)].iterrows():
            dictionaries.append(
                dict(
                    year=y,
                    file=code.format(y),
                    var=v.VARNAME,
                    value="",
                    field="description",
                    meaning=" ".join(v.LONGDESCRIPTION.split()),
                    flag="",
                )
            )
        intro = book.parse(
            sheets.get("introduction", sheets.get("intro")), header=None, dtype=str
        ).fillna("")
        for row in intro.values:
            s = " ".join(" ".join(row).split())
            if "overview" in s.lower() or "new hire" in s.lower():
                dictionaries.append(
                    dict(
                        year=y,
                        file=code.format(y),
                        var="overview",
                        value="",
                        field="context",
                        meaning=s,
                        flag="",
                    )
                )
        if category:
            freq = sheet("frequencies")
            assert "VARNAME" in freq and "CODEVALUE" in freq and "VALUELABEL" in freq, (
                y,
                code,
                freq.columns,
            )
            v = freq[freq.VARNAME == category]
            vk = pd.to_numeric(v.CODEVALUE)
            assert set(keep) <= set(vk), (y, code, set(keep) - set(vk))
            for _, r in v[vk.isin(keep)].iterrows():
                dictionaries.append(
                    dict(
                        year=y,
                        file=code.format(y),
                        var=category,
                        value=r.CODEVALUE,
                        field="value",
                        meaning=r.VALUELABEL,
                        flag="",
                    )
                )
        book.close()


def widen(d, cat, field, mapping):
    d = d[d[cat].isin(mapping)].copy()
    d["trusted"] = build.reliable(d, field)
    val = (
        d.pivot(index="UNITID", columns=cat, values="trusted")
        .reindex(columns=list(mapping))
        .rename(columns=mapping)
    )
    xx = (
        d.pivot(index="UNITID", columns=cat, values="X" + field)
        .reindex(columns=list(mapping))
        .rename(columns=mapping)
    )
    return pd.concat([val, xx.add_prefix("x_")], axis=1).rename_axis(columns=None)


def exact(d, y, sec, parent, children):
    status = "ok_" + parent
    # A missing survey value WITH a flag, or with no parent total, is not recovered.
    # For a set of absent rows accept only a remainder of exactly zero.
    missing = d[children].isna()
    structural = (~missing | d[["x_" + c for c in children]].isna().set_axis(children, axis=1)).all(
        axis=1
    )
    remainder = d[parent] - d[children].sum(axis=1)
    solved = structural & remainder.eq(0)
    for c in children:
        d.loc[solved & missing[c], c] = 0
    d[status] = d[parent].notna() & d[children].sum(axis=1, min_count=len(children)).eq(d[parent])
    parts.append(
        dict(
            source=sec,
            year=y,
            parent=parent,
            children=" ".join(children),
            n=len(d),
            n_parent=int(d[parent].notna().sum()),
            solved0=int(missing[solved].to_numpy().sum()),
            remaining_null=int(d[children].isna().to_numpy().sum()),
            proved=int(d[status].sum()),
            parent_mismatch=int((d[parent].notna() & ~d[status]).sum()),
        )
    )
    return status


def hires(y):
    mapping = {k: v for k, v in NH.items() if y >= 2016 or k not in [21044, 21045]}
    z = source(y, "S{}_NH", ["HRTOTLT", "XHRTOTLT"], "SNHCAT")
    assert set(z.SNHCAT) == set(mapping), (y, set(z.SNHCAT) ^ set(mapping))
    metadata(y, "S{}_NH", ["UNITID", "SNHCAT", "HRTOTLT"], "SNHCAT", mapping)
    h = widen(z, "SNHCAT", "HRTOTLT", mapping)
    hier = [
        ("total", ["service"] + [mapping[k] for k in mapping if k >= 25000]),
        ("service", ["instruction", "research", "outreach"]),
        ("instruction", ["F", "nonfaculty"]),
        ("F", ["T", "K", "N"]),
        ("N", ["other", "annual", "short"]),
    ]
    if y >= 2016:
        hier.append(("other", ["multi", "indef"]))
    for t, c in hier:
        exact(h, y, "S_NH", t, c)
    h["reported"] = h.x_F.notna()
    h["tracks_ok"] = h[["ok_total", "ok_service", "ok_instruction", "ok_F"]].all(axis=1)
    h["contract_ok"] = h.tracks_ok & h.ok_N
    h["J"] = h["T"] + h.K
    keep = ["total", "F", "T", "K", "N", "J", "annual", "short", "other"] + (
        ["multi", "indef"] if y >= 2016 else []
    )
    fields = keep + ["x_" + k for k in keep if k != "J"] + ["reported", "tracks_ok", "contract_ok"]
    if y >= 2016:
        fields += ["ok_other"]
    return h[fields].add_prefix("H_")


def ef(y):
    z = source(y, "EF{}D", RD + ["X" + k for k in RD])
    metadata(y, "EF{}D", ["UNITID", *RD])
    for k in RD:
        z[k] = build.reliable(z, k)
    z = z.set_index("UNITID")
    z["ret_calc"] = 100 * z.RET_NMF / z.RRFTCTA.where(z.RRFTCTA > 0)
    ok = z.ret_calc.between(0, 100)
    z["ret_calc"] = z.ret_calc.where(ok)
    z["ret_ok"] = z.RET_PCF.between(0, 100) & ok & z.RET_PCF.sub(z.ret_calc).abs().le(0.500001)
    return z


def grad(y):
    z = source(
        y, "GR{}", ["SECTION", "COHORT", "LINE", "GRTOTLT", "XGRTOTLT"], "GRTYPE", strings=["LINE"]
    )
    metadata(y, "GR{}", ["UNITID", "GRTYPE", "SECTION", "COHORT", "LINE", "GRTOTLT"], "GRTYPE", GL)
    sub = z[z.GRTYPE.isin(GL)]
    assert sub.SECTION.eq(2).all() and sub.COHORT.eq(2).all()
    assert (
        sub.loc[sub.GRTYPE.eq(8), "LINE"].eq("50").all()
        and sub.loc[sub.GRTYPE.eq(12), "LINE"].eq("18A").all()
    )
    g = widen(z, "GRTYPE", "GRTOTLT", GL)
    exact(g, y, "GR", "grad_num", ["grad4", "grad5", "grad6"])
    g["grad_ok"] = g.grad_base.gt(0) & g.grad_num.between(0, g.grad_base) & g.ok_grad_num
    return g


def detail(y):
    cols = [21010, 21020, 21030, 21040, 21041, 21042, 21043] + ([21044, 21045] if y >= 2016 else [])
    mapping = {k: NH[k] for k in cols}
    eap = source(y, "EAP", ["EAPFT", "XEAPFT"], "EAPCAT", new=False)
    d = widen(eap, "EAPCAT", "EAPFT", mapping)
    exact(d, y, "EAP", "F", ["T", "K", "N"])
    exact(d, y, "EAP", "N", ["other", "annual", "short"])
    if y >= 2016:
        exact(d, y, "EAP", "other", ["multi", "indef"])
        d["multi"] = d.multi.where(d.ok_other)
        d["indef"] = d.indef.where(d.ok_other)
    return d.add_prefix("check_")


def school(y):
    if y < 2015:
        latest = "CCBASIC"
    elif y < 2018:
        latest = "C15BASIC"
    elif y < 2021:
        latest = "C18BASIC"
    else:
        latest = "C21BASIC"
    hd = source(y, "HD", list(dict.fromkeys(["CCBASIC", latest])), new=False).set_index("UNITID")
    hd["CC"] = hd[latest]
    hd["CC_source"] = latest
    return hd[["CC", "CC_source", "CCBASIC"]]


def fin(y):
    fields = ["F2D01", "F2D10", "F2D16"]
    z = source(y, "F2", fields + ["X" + k for k in fields], new=False).set_index("UNITID")
    for k in fields:
        z[k] = build.reliable(z, k, nonnegative=False)
    total = z.F2D16 - z.F2D10
    z["tuition_dependence"] = (z.F2D01 / total).where(total.gt(0) & z.F2D01.ge(0) & z.F2D01.le(total))
    return z


def one(y, raw):
    a = raw[raw.year == y].copy().set_index("UNITID")
    tables = {
        "FLAGS": source(y, "FLAGS", DEN, new=False).set_index("UNITID"),
        "S_NH": hires(y),
        "EAP": detail(y),
        "EFD": ef(y),
        "GR": grad(y),
    }
    if y <= 2021:
        tables.update(HD=school(y), F2=fin(y))
    for sec, t in tables.items():
        linked.append(
            dict(
                year=y,
                source=sec,
                hd=len(a),
                file_rows=len(t),
                hd_match=len(a.index.intersection(t.index)),
                no_hd=len(t.index.difference(a.index)),
                hd_only=len(a.index.difference(t.index)),
            )
        )
        a = a.join(t, how="left", validate="1:1")
    cols = ["F", "T", "K", "N", "annual", "short", "other"]
    for k in cols:
        x = a[k]
        z = a["check_" + k]
        has = x.notna() & z.notna()
        assert x[has].equals(z[has].astype(x.dtype)), (y, k)
    a = a.rename(
        columns={
            "check_multi": "multi",
            "check_indef": "indef",
            "check_x_multi": "x_multi",
            "check_x_indef": "x_indef",
        }
    )
    a = a.drop(columns=[k for k in a if k.startswith("check_")])
    a["nh_window"] = (
        "summer"
        if y <= 2015
        else ("disputed" if y <= 2017 else ("annual" if y <= 2021 else "annual_payroll"))
    )
    a["hire_ok"] = a.follow_continuous & a.STAT_S.eq(1) & a.H_tracks_ok.eq(True)
    a["hire_detail_ok"] = a.hire_ok & a.H_contract_ok.eq(True)
    a["H_F_gt_F"] = a.H_F.gt(a.F) & a.hire_ok
    for key in ["F", "N", "T", "K", "J"]:
        a["H_" + key] = a["H_" + key].where(a.hire_ok)
    for key in ["annual", "short", "other"]:
        a["H_" + key] = a["H_" + key].where(a.hire_detail_ok)
    if y >= 2016:
        for key in ["multi", "indef"]:
            a["H_" + key] = a["H_" + key].where(a.hire_detail_ok & a.H_ok_other.eq(True))
    # New hire stocks may be absent even if the underlying school responded.
    a["J"] = (a.K + a["T"]).where(a.structure_ok)
    a["AL"] = (a.annual + a.short).where(a.contract_ok)
    a["H_AL"] = a.H_annual + a.H_short
    a["H_any"] = a.H_total.notna()
    efok = (
        a.id_clear
        & a.STAT_EF.eq(1)
        & a.PTD_EF.eq(1)
        & a.IMP_EF.eq(-2)
        & a.PRCH_EF.eq(-2)
        & a.IDX_EF.eq(-2)
    )
    a["ratio"] = a.STUFACR.where(efok & a.STUFACR.gt(0))
    a["retention"] = a.RET_PCF.where(efok & a.ret_ok.eq(True))
    gradok = (
        a.id_clear
        & a.STAT_GR.eq(1)
        & a.IMP_GR.eq(-2)
        & a.PRCH_GR.eq(-2)
        & a.IDX_GR.eq(-2)
        & a.grad_ok.eq(True)
    )
    a["grad"] = 100 * a.grad_num.where(gradok) / a.grad_base.where(gradok)
    instr = a.PT + 3 * a.all_FT
    a["pt_share"] = 100 * a.PT.where(a.follow_continuous) / instr.where(instr > 0)
    return a.reset_index()


def main():
    raw = order(read("panel.parquet", PRE))
    frames = []
    for y in range(2012, 2025):
        g = one(y, raw)
        print(
            y, len(g), g.hire_ok.sum(), g.ratio.count(), g.retention.count(), g.grad.count(), flush=True
        )
        frames.append(g)
    a = order(pd.concat(frames, ignore_index=True))
    assert a[KEY].equals(raw[KEY])
    # Compare fiscal fields on the correct reporting form only.
    m = a.has_fin.eq(True) & a.FORM_F.eq(2) & a.year.le(2021)
    assert np.allclose(a.loc[m, "F2D01"], a.loc[m, "tuition"])
    assert a[["ratio", "retention", "grad", "pt_share"]].notna().sum().min() > 10000
    write(a, "annual.parquet", DATA)
    write(audit, "source_tables.csv", DATA)
    write(parts, "structural_audit.csv", DATA)
    write(flags, "source_flags.csv", DATA)
    write(dictionaries, "source_dict.csv", DATA)
    write(linked, "source_join.csv", DATA)
    print("annual and supporting files verified", len(a))


if __name__ == "__main__":
    main()
