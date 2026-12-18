"""Further split the verified 41 subtotal into 44 and 45. Neither is an input to Q.
Do not fill a positive value or an unknown parent. Demand agreement between both tables.
"""

from support import *
import zipfile
from io import BytesIO

m = importlib.import_module("03_sources")
cols = {44: "multi", 45: "indef"}


def verify(y, sec, field, offset):
    file = src.source(y, sec, True)
    assert src.sha(file) == src.metadata(file)["sha256"]
    with zipfile.ZipFile(file) as z:
        raw = z.read(next(k for k in z.namelist() if k.lower().endswith((".xls", ".xlsx"))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pd.ExcelFile(BytesIO(raw)) as f:
            df = f.parse(
                next(k for k in f.sheet_names if k.lower().strip() == "frequencies"), dtype=str
            ).fillna("")
    df.columns = m.cols(df.columns)
    df = df[df.VARNAME.str.strip() == field].copy()
    df["code"] = pd.to_numeric(df.CODEVALUE)
    df = df[df.code.isin([offset + i for i in [41, 44, 45]])]
    assert len(df) == df.code.nunique() == 3
    out = []
    for r in df.itertuples():
        k = int(r.code) - offset
        assert ("multi" in r.VALUELABEL.lower()) == (k in (41, 44)), (y, sec, k, r)
        assert ("indefin" in r.VALUELABEL.lower()) == (k in (41, 45)), (y, sec, k, r)
        out.append(dict(year=y, table=sec, key=field, value=int(r.code), label=r.VALUELABEL))
    return out


def derive(y, b, sec):
    is_ft = sec == "EAP"
    off, cat, field = (21000, "EAPCAT", "EAPFT") if is_ft else (0, "FACSTAT", "SISTOTL")
    fields = [field, "X" + field] + (["EAPTOT", "XEAPTOT", "EAPPT", "XEAPPT"] if is_ft else [])
    # Avoid changing the output of the other source audit by using independent frames.
    path = src.source(y, sec)
    assert src.sha(path) == src.metadata(path)["sha256"]
    with zipfile.ZipFile(path) as z:
        a = pd.read_csv(
            z.open(src.original(z)),
            encoding="latin1",
            usecols=lambda x: src.rename(x) in ["UNITID", cat, *fields],
            na_values=[".", " ", ""],
            keep_default_na=False,
            skipinitialspace=True,
            low_memory=False,
        )
        a.columns = m.cols(a.columns)
    a = a[a[cat].isin([off + 44, off + 45])].copy()
    check_key(a, ["UNITID", cat])
    for name in fields:
        if name.startswith("X"):
            a[name] = a[name].str.strip()
        else:
            a[name] = pd.to_numeric(a[name], errors="raise")
    # Start from the nonnegative aggregate already checked against the other table.
    out = pd.DataFrame(index=b.index)
    for k, col in cols.items():
        wr = a[a[cat] == off + k].set_index("UNITID").reindex(b.index)
        x = m.build.reliable(wr, field)
        flag = wr["X" + field]
        reason = pd.Series("unresolved", index=b.index)
        reason[x.notna()] = "observed"
        if is_ft:
            pt = m.build.reliable(wr, "EAPPT")
            grand = m.build.reliable(wr, "EAPTOT")
            eligible = flag.eq("A") & pt.notna() & grand.eq(pt)
            x = x.mask(eligible, 0.0)
            reason[eligible] = "total_equals_pt"
            for f in ("EAPTOT", "XEAPTOT", "EAPPT", "XEAPPT"):
                out[col + "_" + f] = wr[f]
        forced = (b.other == 0) & x.isna() & (flag.isna() | flag.eq("A"))
        reason[forced] = "zero_parent"
        x = x.mask(forced, 0.0)
        out["x_" + col] = flag
        out[col] = x
        out["why_" + col] = reason
    for col, other in [("multi", "indef"), ("indef", "multi")]:
        forced = out[col].isna() & out["x_" + col].isna() & b.other.notna() & b.other.eq(out[other])
        out.loc[forced, "why_" + col] = "zero_remainder"
        out.loc[forced, col] = 0.0
    out["complete"] = b.other.eq(out.multi + out.indef)
    return out.add_prefix(sec + "_"), verify(y, sec, cat, off)


def extend(a):
    extras = []
    dictionary = []
    coverage = []
    for y, g in a[a.year >= 2016].groupby("year"):
        b = g.set_index("UNITID")
        v = b[
            ["year", "multi", "indef", "other", "sis_other", "contract_ok", "structure_ok", "SIS_exact"]
        ].copy()
        for source in ("EAP", "SIS"):
            z, labels = derive(y, b, source)
            v = v.join(z, validate="1:1")
            dictionary += labels
        use = v.contract_ok & v.structure_ok & v.SIS_exact & v.other.eq(v.sis_other)
        agree = (
            v.EAP_complete & v.SIS_complete & v.EAP_multi.eq(v.SIS_multi) & v.EAP_indef.eq(v.SIS_indef)
        )
        assert v.multi.isna().equals(v.indef.isna())
        has = use & v.multi.notna()
        assert (v.loc[has, "multi"] == v.loc[has, "EAP_multi"]).all()
        assert (v.loc[has, "indef"] == v.loc[has, "EAP_indef"]).all()
        recover = use & agree & v.multi.isna()
        v["recover"] = recover
        v["existing"] = has
        v["agree"] = agree
        extras.append(v[use].reset_index())
        coverage.append(
            dict(
                year=y,
                eligible=int(use.sum()),
                reported=int(has.sum()),
                addition=int(recover.sum()),
                unresolved=int((use & ~(recover | has)).sum()),
                matches=int((has & agree).sum()),
                contradiction=int((use & v.EAP_complete & v.SIS_complete & ~agree).sum()),
            )
        )
    write(dictionary, "contract_split_labels.csv", DATA)
    t = write(pd.concat(extras, ignore_index=True), "contract_split_evidence.parquet", DATA)
    q = write(coverage, "II_split_coverage.csv")
    print(q.to_string(index=False))
    assert q.contradiction.sum() == 0
    pairs = t[t.recover][KEY + ["EAP_multi", "EAP_indef"]]
    out = a.merge(pairs, on=KEY, how="left", validate="1:1")
    assert out[KEY].equals(a[KEY])
    for col in cols.values():
        assert not (out[col].notna() & out["EAP_" + col].notna()).any()
        out[col] = out[col].fillna(out["EAP_" + col])
    return out.drop(columns=["EAP_multi", "EAP_indef"])
