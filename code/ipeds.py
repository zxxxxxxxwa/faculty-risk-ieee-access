"""Common IPEDS I/O, field definitions and release-specific checks. No _rv substitution."""

from pathlib import Path
from io import BytesIO
import hashlib, re, warnings, zipfile
import numpy as np
import pandas as pd

from paths import ROOT, RAW, OUT, RES, PRED, metadata

STATES = set(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)
assert len(STATES) == 51
# No retrospective REV_... flags or derived classifications.
QUAL = ["R", "C", "G", "Z"]
HD = "STABBR SECTOR DEGGRANT PSET4FLG CYACTIVE NEWID CLOSEDAT MEDICAL HDEGOFR1 LOCALE OBEREG".split()
FLAGS = "STAT_HR STAT_EAP STAT_EF STAT_F IMP_HR IMP_EF IMP_F PRCH_HR PRCH_EF PRCH_F IDX_HR IDX_EF IDX_F FORM_F FYBEG FYEND TENURSYS".split()
MONEY = {"F1A": ("F1B01", "F1B11", "F1C011"), "F2": ("F2D01", "F2D03", "F2E011")}
FIELDS = dict(
    HD=HD,
    IC=["CALSYS"],
    FLAGS=FLAGS,
    EAP="EAPCAT EAPTOT EAPFT EAPPT EAPFTMED EAPFTTYP XEAPFTMD XEAPFTTY XEAPTOT XEAPFT XEAPPT".split(),
    SIS="FACSTAT SISTOTL XSISTOTL".split(),
    EF="EFALEVEL EFTOTLT XEFTOTLT".split(),
)
for k, fs in MONEY.items():
    FIELDS[k] = list(fs) + ["X" + f for f in fs]
KEY = ["UNITID", "year"]


def name(y, sec):
    if sec in MONEY:
        return f"F{str(y - 1)[-2:]}{str(y)[-2:]}_{sec}"
    if sec == "SIS":
        return f"S{y}_SIS"
    if sec == "EF":
        return f"EF{y}A"
    return f"{sec}{y}"


def source(y, sec, dic=False):
    return RAW / str(y) / (name(y, sec) + ("_Dict" if dic else "") + ".zip")


def original(z):
    # Accept only explicitly unrevisioned CSV. Do not rely on ZIP ordering.
    kk = [
        k
        for k in z.namelist()
        if k.lower().endswith(".csv") and not re.search(r"(_rv|_rev|revised)", k, re.I)
    ]
    if len(kk) != 1:
        raise ValueError(f"Expected one original: {z.namelist()}")
    return kk[0]


def dictionary(y, sec):
    with zipfile.ZipFile(source(y, sec, True)) as z:
        members = [k for k in z.namelist() if k.lower().endswith((".xls", ".xlsx"))]
        assert len(members) == 1, members
        raw = z.read(members[0])
    if raw.startswith(b"PK"):
        import openpyxl

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            book = openpyxl.load_workbook(BytesIO(raw), read_only=True, data_only=True)
        sheets = {
            k.strip().lower(): list(book[k].values)
            for k in book.sheetnames
            if k.strip().lower()
            in ["introduction", "intro", "varlist", "description", "frequencies", "imputation values"]
        }
    else:
        import xlrd

        book = xlrd.open_workbook(file_contents=raw)
        sheets = {
            k.name.strip().lower(): [k.row_values(i) for i in range(k.nrows)] for k in book.sheets()
        }
    if "intro" in sheets:
        sheets["introduction"] = sheets["intro"]
    return sheets


def rename(c):
    return c.lstrip("ï»¿\ufeff").strip().upper()


def read_table(y, sec, audit):
    fields = ["UNITID"] + FIELDS[sec]
    with zipfile.ZipFile(source(y, sec)) as z:
        k = original(z)
        with z.open(k) as file:
            # All identifiers and analytic fields have ASCII values. Older files
            # mix single-byte encodings in unused fields such as institution names.
            head = file.read(3)
            if head != b"\xef\xbb\xbf":
                file.seek(0)
            df = pd.read_csv(
                file,
                encoding="latin1",
                usecols=lambda c: rename(c) in fields,
                na_values=[".", " ", ""],
                keep_default_na=False,
                skipinitialspace=True,
                dtype=str,
                low_memory=False,
            )
        df = df.rename(columns=rename)
    assert set(df) == set(fields), (y, sec, set(fields) - set(df))
    for c in df:
        if c.startswith("X") or c in ["STABBR", "CLOSEDAT"]:
            df[c] = df[c].str.strip().replace({"": np.nan})
        else:
            df[c] = pd.to_numeric(df[c].str.strip().replace({"": None, ".": None}), errors="raise")
    assert df.UNITID.notna().all()
    df["UNITID"] = df.UNITID.astype("int64")
    by = ["UNITID"] + ({"EAP": ["EAPCAT"], "SIS": ["FACSTAT"], "EF": ["EFALEVEL"]}.get(sec, []))
    assert not df.duplicated(by).any(), (y, sec, df.loc[df.duplicated(by), by].head())
    audit.append(
        dict(
            year=y,
            section=sec,
            filename=k,
            rows=len(df),
            schools=df.UNITID.nunique(),
            unique_key="+".join(by),
            duplicates=0,
            fields=" ".join(fields),
        )
    )
    return df


def save_csv(df, filename, folder=OUT):
    df.to_csv(
        folder / filename, index=False, encoding="utf-8", lineterminator="\n", float_format="%.16g"
    )


def clean(s):
    return " ".join(str(s).split()) if s is not None else ""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
