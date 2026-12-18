"""Exploratory matched staffing contrasts and an exact two-factor decomposition.
All weights are fixed at their design-stage values. The decomposition is arithmetic.
"""

from matching import *

est = importlib.import_module("11_events")


def decompose(b, k=3):
    def f(x, z):
        return 100 * z / (k * x + z)

    x = b.all_FT
    z = b.PT
    out = {}
    for h in [1, 2, 3]:
        x1 = b["all_FT_" + str(h)]
        z1 = b["PT_" + str(h)]
        tt = f(x1, z1) - f(x, z)
        first = f(x1, z) - f(x, z)
        second = f(x1, z1) - f(x, z1)
        pt = (f(x, z1) - f(x, z) + f(x1, z1) - f(x1, z)) / 2
        ft = (first + second) / 2
        assert np.allclose(ft + pt, tt, atol=1e-11)
        tag = "_" + str(h)
        out["FT_component" + tag] = ft
        out["PT_component" + tag] = pt
        out["sum" + tag] = tt
        out["FT_first" + tag] = first
        out["FT_last" + tag] = second
        for g in ["N", "J", "AL", "annual", "other", "K", "T"]:
            out["share_" + g + tag] = 100 * (b[g] / b.F - b[g + tag] / b["F" + tag])
    for j in [
        "FT_component",
        "PT_component",
        "sum",
        "FT_first",
        "FT_last",
        "share_N",
        "share_J",
        "share_AL",
        "share_annual",
        "share_other",
        "share_K",
        "share_T",
    ]:
        out[j] = 0.5 * (out[j + "_2"] + out[j + "_3"])
    for j in ["E_N", "E_AL", "D_N", "D_J", "D_F", "P", "P_pt_fac", "P_pt_nonfac"]:
        out[j] = b[j]
    assert np.allclose(out["share_N"], -out["share_J"])
    assert np.allclose(out["E_N"], 0.5 * (out["share_N_2"] * b.F_2 + out["share_N_3"] * b.F_3) / b.F)
    return pd.DataFrame(out, index=b.index)


def main():
    d = data()
    weights = read("III_weights.parquet", OUT)
    all_rows = []
    samples = []
    for s in ["main", *CHECKS]:
        b = est.matched(d, weights, "pt_share", s)
        k = {"alternative": 2, "quarter": 4}.get(s, 3)
        a = decompose(b, k)
        assert np.allclose(a["sum"], est.values(b, "pt_share", s)[2])
        rows = []
        for item in ["FT_component", "PT_component", "sum", "FT_first", "FT_last", "share_N", "E_N"]:
            role = "main" if s == "main" else ("check" if s in CHECKS else "diagnostic")
            if item not in ["FT_component", "PT_component", "E_N", "share_N"]:
                role = "account"
            rec = est.contrast(b, a[item])
            rows.append(dict(family="IIIb", test=item, spec=s, role=role, k=k, **rec))
        tab = pd.DataFrame(rows).set_index("test")
        for field in ["estimate", "C_estimate", "T_estimate"]:
            assert np.isclose(
                tab.loc["sum", field], tab.loc["FT_component", field] + tab.loc["PT_component", field]
            )
        all_rows.extend(rows)
        samples.append(pd.concat([b[KEY + ["Y", "w"]].assign(spec=s, k=k), a], axis=1))
    out = adjust(pd.DataFrame(all_rows), {"IIIb": 4})
    write(out, "III_parts.csv")
    write(pd.concat(samples, ignore_index=True), "III_parts.parquet")
    print(
        out.loc[
            out.role.isin(["main", "check"]),
            [
                "test",
                "spec",
                "n_T",
                "n_C",
                "T_estimate",
                "C_estimate",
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
