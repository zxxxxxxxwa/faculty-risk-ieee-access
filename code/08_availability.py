"""As-of schedule. Dictionary months are not exact days. TWII dates are announcement dates."""

from bs4 import BeautifulSoup
from ipeds import *
import datetime, json

# EAP, EF and where applicable both accounting tables, latest original release month.
# 2018 GASB provisional file #2 was published in December 2019. Never use its subsequent _rv file.
CORE = {
    2012: "2013-12",
    2013: "2014-11",
    2014: "2015-12",
    2015: "2017-02",
    2016: "2017-12",
    2017: "2019-01",
    2018: "2019-12",
    2019: "2021-02",
    2020: "2021-12",
    2021: "2022-12",
    2022: "2024-01",
    2023: "2025-01",
    2024: "2026-01",
}
NOTICES = {
    2018: "2019-12-05",
    2019: "2021-03-04",
    2020: "2021-12-14",
    2021: "2022-12-20",
    2022: "2024-01-18",
    2023: "2025-01-08",
    2024: "2026-01-06",
}


def main():
    vintage = pd.read_csv(OUT / "vintages.csv", keep_default_na=False)
    assert not vintage.used.str.lower().str.contains("_rv").any()
    rows = []
    roll = []
    for y, month in CORE.items():
        observed = []
        for section in ["EAP", "EF", "F1A", "F2"] if y <= 2021 else ["EAP", "EF"]:
            v = vintage[(vintage.year == y) & (vintage.section == section)].iloc[0]
            if y == 2024:
                continue
            dates = re.findall(r"([A-Za-z]+ 20[12]\d)", v.release_text)
            t = dates[1] if y == 2018 and section == "F1A" else dates[0]
            observed.append(datetime.datetime.strptime(t, "%B %Y").strftime("%Y-%m"))
        if observed:
            assert max(observed) == month, (y, month, observed)
        link = ""
        notice = NOTICES.get(y, "")
        if notice:
            src = RAW / "metadata" / f"announce{y}.html"
            link = metadata(src)["url"]
            main_text = clean(
                BeautifulSoup(src.read_bytes(), "html.parser").select_one("main").get_text(" ")
            )
            pattern = pd.Timestamp(notice).strftime("%B %-d,%Y")
            assert (
                pattern in main_text.replace(", ", ",")
                and "provisional" in main_text.lower()
                and f"Spring {y + 1}" in main_text
            )
        latest = max([month, notice[:7]])
        rows.append(
            dict(
                year=y,
                core_release_month=month,
                TWII_announcement=notice,
                TWII_url=link,
                month_for_asof=latest,
                notes={
                    2018: "GASB provisional 2 in December; November only for provisional 1",
                    2019: "February dictionary, March bulletin",
                    2020: "F1920_F2 non-rv member re-dated: audited against original Statistics and StatisticsRV",
                    2022: "Use core release; FLAGS release 3 has an inconsistent year",
                    2023: "ZIP re-packed at final release; results only",
                    2024: "Schedule and announcement; results only",
                }.get(y, ""),
            )
        )
    for b in range(2018, 2022):
        when = f"{b + 2}-06-30"
        known = max(row["month_for_asof"] for row in rows if row["year"] <= b)
        later = next(row["month_for_asof"] for row in rows if row["year"] == b + 1)
        assert known < when[:7] and later > when[:7], (b, known, later, when)
        # A later timestamp in the one-file FLAGS archive can describe added revision flags.
        # We do NOT claim a byte-perfect FLAGS snapshot. This is an explicit limitation.
        potential = vintage[(vintage.year <= b) & (vintage.file_time_not_release > when)]
        outside = potential.loc[potential.section.ne("FLAGS"), "code"].tolist()
        assert outside == (["F1920_F2"] if b == 2020 else []), potential
        if outside:
            audit = pd.read_csv(OUT / "source_totals.csv")
            rows_checked = audit[(audit.year == 2020) & (audit.section == "F2")]
            assert len(rows_checked) == 6 and rows_checked.matches.all()
            assert rows_checked.groupby("variable").total.nunique().eq(2).all()
        roll.append(
            dict(
                b=b,
                forecast=when,
                last_input=b,
                train_first=2013,
                train_last=b - 3,
                last_training_outcome=b,
                latest_core_month=known,
                next_core_month=later,
                first_target=b + 2,
                second_target=b + 3,
                last_target_notice=NOTICES[b + 3],
                newer_single_flags="|".join(potential[potential.section == "FLAGS"].code),
                redated_non_rv="|".join(outside),
            )
        )
    save_csv(pd.DataFrame(rows), "release_evidence.csv")
    save_csv(pd.DataFrame(roll), "rolling_dates.csv")
    print(pd.DataFrame(roll).to_string(index=False))


if __name__ == "__main__":
    main()
