"""Original interaction and level families. No inference by comparing two p-values."""

from groups import *


def main():
    d = load()
    out = []
    keys = []
    for fam in ["IVa", "IVb"]:
        for g in GROUPS:
            for y in ["prob", "E_N", "hr_N"] if fam == "IVa" else ["E_N", "hr_N"]:
                specs = ["main"]
                for s in specs:
                    try:
                        r, b = one(d, fam, g, y, s)
                    except Exception:
                        print("Not estimated yet:", fam, g, y, s, flush=True)
                        raise
                    out.append(r)
                    keys.append(b)
    tab = adjust(pd.DataFrame(out), {"IVa": 12, "IVb": 8})
    write(tab, "IV_estimates.csv")
    write(pd.concat(keys, ignore_index=True), "IV_keys.parquet")
    print(
        tab.loc[
            tab.role == "main",
            [
                "family",
                "test",
                "n0",
                "n1",
                "g0_estimate",
                "g1_estimate",
                "estimate",
                "lo",
                "hi",
                "p",
                "holm",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
