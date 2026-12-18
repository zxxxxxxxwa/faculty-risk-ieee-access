"""Check that the counts and dollar amounts actually correspond to provisional sheet statistics.
No revised value enters a row of the linked panel. Read three revised aggregates separately for audit.
"""

from ipeds import *
import openpyxl


def stats(y, section, revised=False):
    with zipfile.ZipFile(source(y, section, True)) as z:
        wrk = openpyxl.load_workbook(BytesIO(z.read(z.namelist()[0])), read_only=True, data_only=True)
        sheet = next(
            sh
            for sh in wrk.sheetnames
            if sh.strip().lower() == ("statisticsrv" if revised else "statistics")
        )
        return {clean(r[1]).upper(): r for r in wrk[sheet].values if len(r) > 6}


def check(y, section, fields, revised=False):
    sheet = stats(y, section, revised)
    with zipfile.ZipFile(source(y, section)) as z:
        member = (
            next(k for k in z.namelist() if "_rv" in k.lower() and k.lower().endswith(".csv"))
            if revised
            else original(z)
        )
        with z.open(member) as file:
            tab = pd.read_csv(
                file,
                usecols=lambda c: rename(c) in fields,
                encoding="latin1",
                skipinitialspace=True,
                na_values=[".", " ", ""],
                low_memory=False,
            ).rename(columns=rename)
    for k in fields:
        observed = pd.to_numeric(tab[k], errors="raise")
        expect = sheet[k]
        n, total, lo, hi = [float(expect[i]) for i in [2, 3, 5, 6]]
        yield dict(
            year=y,
            section=section,
            variable=k,
            member=member,
            role="audit_rv" if revised else "used",
            n=observed.count(),
            N_dictionary=n,
            total=observed.sum(),
            total_dictionary=total,
            low=observed.min(),
            min_dictionary=lo,
            high=observed.max(),
            max_dictionary=hi,
            matches=bool(
                n == observed.count()
                and total == observed.sum()
                and lo == observed.min()
                and hi == observed.max()
            ),
        )


def main():
    checks = []
    for y in range(2012, 2025):
        fields = {
            "EAP": ["EAPFT", "EAPPT", "EAPFTMED", "EAPFTTYP", "EAPTOT"],
            "EF": ["EFTOTLT"],
            "SIS": ["SISTOTL"],
        }
        if y <= 2021:
            fields.update(MONEY)
        for sec, cols in fields.items():
            checks.extend(check(y, sec, cols))
        print("source statistics", y, flush=True)
    checks.extend(check(2020, "F2", MONEY["F2"], True))
    tab = pd.DataFrame(checks)
    save_csv(tab, "source_totals.csv")
    print("aggregate checks:", tab.groupby(["role", "matches"]).size().to_dict())
    print(
        tab.loc[
            ~tab.matches, ["member", "variable", "n", "N_dictionary", "total", "total_dictionary"]
        ].head(15)
    )
    compare = tab[tab.year.eq(2020) & tab.section.eq("F2")].pivot(
        index="variable", columns="role", values="total"
    )
    assert compare["used"].ne(compare.audit_rv).all()
    assert tab[tab.year.eq(2020) & tab.section.eq("F2")].matches.all()


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
        main()
