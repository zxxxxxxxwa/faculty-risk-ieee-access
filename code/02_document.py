"""Audit dictionary definitions, ZIP content and availability independently of fitted models."""

import argparse, json
from ipeds import *


def release_lines(intro):
    candidates = []
    for x in intro[:24]:
        row = clean(" ".join(map(clean, x)))
        if any(a in row.lower() for a in ["overview", "contents of spreadsheet", "note:"]):
            break
        if re.search(
            r"(releas|provis|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 20\d\d)",
            row,
            re.I,
        ):
            candidates.append(row)
    return " | ".join(candidates)


def main(end):
    releases = []
    fields = []
    categories = []
    source_notes = []
    audits = []
    for y in range(2012, end + 1):
        for sec in FIELDS:
            if sec in MONEY and y >= 2022:
                continue
            code = name(y, sec)
            for d in [False, True]:
                path = source(y, sec, d)
                manifest = metadata(path)
                assert sha(path) == manifest["sha256"] and path.stat().st_size == int(
                    manifest["size"]
                ), (y, sec)
                with zipfile.ZipFile(path) as z:
                    assert z.testzip() is None
            with zipfile.ZipFile(source(y, sec)) as z:
                member = original(z)
                md = z.getinfo(member)
                updated = "%04d-%02d-%02d" % md.date_time[:3]
                revisions = [m for m in z.namelist() if m.lower().endswith(".csv") and m != member]
                checksum = hashlib.sha256(z.read(member)).hexdigest()
                header = {
                    rename(c.strip('"'))
                    for c in z.open(member).readline().decode("utf-8-sig").strip().split(",")
                }
                assert set(FIELDS[sec]) <= header, (code, set(FIELDS[sec]) - header)
            book = dictionary(y, sec)
            intro = book["introduction"]
            text = release_lines(intro)
            releases.append(
                dict(
                    year=y,
                    section=sec,
                    code=code,
                    used=member,
                    not_used="|".join(revisions),
                    file_time_not_release=updated,
                    release_text=text,
                    member_sha256=checksum,
                )
            )
            for row in intro:
                value = clean(" ".join(map(clean, row)))
                if value.lower().startswith("overview"):
                    source_notes.append(dict(year=y, section=sec, code=code, original_overview=value))
            varlist = {clean(r[1]).upper(): r for r in book["varlist"] if len(r) > 2}
            for field in ["UNITID"] + FIELDS[sec]:
                if field.startswith("X"):
                    continue
                r = varlist[field]
                fields.append(
                    dict(
                        year=y,
                        section=sec,
                        code=code,
                        field=field,
                        flag=clean(r[5]) if len(r) > 6 else "",
                        title=clean(r[min(len(r), 7) - 1]),
                    )
                )
            for r in book.get("frequencies", []):
                if len(r) < 4:
                    continue
                field = clean(r[1]).upper()
                if field not in FIELDS[sec]:
                    continue
                c = clean(r[2]).removesuffix(".0")
                if field == "EAPCAT" and not c.startswith("210"):
                    continue
                if field == "EFALEVEL" and c not in ["1", "21"]:
                    continue
                if field in ["FYBEG", "FYEND", "NEWID"] or field.startswith("IDX_"):
                    continue
                categories.append(dict(year=y, section=sec, field=field, value=c, meaning=clean(r[3])))
            for r in book.get("imputation values", []):
                if len(r) > 1 and len(clean(r[0])) == 1:
                    categories.append(
                        dict(year=y, section=sec, field="X...", value=clean(r[0]), meaning=clean(r[1]))
                    )
        print("dictionaries", y, flush=True)
    for rows, f in [
        (releases, "vintages"),
        (fields, "field_dictionary"),
        (categories, "category_dictionary"),
        (source_notes, "dictionary_notes"),
    ]:
        save_csv(pd.DataFrame(rows), f + ".csv")
    if end == 2024:
        assert len(releases) == 98


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", type=int, default=2024)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
        main(parser.parse_args().end)
