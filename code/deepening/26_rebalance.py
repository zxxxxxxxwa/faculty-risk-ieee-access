"""Fieller intervals for the full-time component share."""

from matching import *
from time import monotonic

m = importlib.import_module("21_activity_match")
e = importlib.import_module("11_events")
parts = importlib.import_module("12_mechanisms")
f = importlib.import_module("23_flow_audit")


def share_ratio(d):
    w = read("III_weights.parquet", OUT)
    rows = []
    for spec in ["main", *CHECKS]:
        b = e.matched(d, w, "pt_share", spec)
        parts_y = parts.decompose(b, {"alternative": 2, "quarter": 4}.get(spec, 3))
        a, b0, c = [e.contrast(b, parts_y[k]) for k in ["FT_component", "sum", "PT_component"]]
        cov = (a["se"] ** 2 + b0["se"] ** 2 - c["se"] ** 2) / 2
        V = np.array([[a["se"] ** 2, cov], [cov, b0["se"] ** 2]])
        lo, hi = f.fieller(a["estimate"], b0["estimate"], V, a["schools"])
        rows.append(
            dict(
                spec=spec,
                **nobs(b),
                FT=a["estimate"],
                PT=c["estimate"],
                total=b0["estimate"],
                var_FT=V[0, 0],
                var_total=V[1, 1],
                cov=cov,
                ratio=100 * a["estimate"] / b0["estimate"],
                lo=100 * lo,
                hi=100 * hi,
            )
        )
    write(rows, "III_FT_ratio.csv")


if __name__ == "__main__":
    share_ratio(data())
