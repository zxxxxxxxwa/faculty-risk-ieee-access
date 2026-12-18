"""Convert replicate forecasts into keyed output tables. No estimator state is needed."""

from paths import PRED
import numpy as np
import pandas as pd


def export(folder, destination):
    keys = pd.read_parquet(destination / "issued_main.parquet", columns=["UNITID", "year"])
    forecasts, samples = [], []
    for r in range(1, 210):
        with np.load(folder / f"{r:03}.npz", allow_pickle=False) as raw:
            forecasts.append(keys.assign(replicate=r, p0=raw["none"], p1=raw["split"]))
            if r > 10:
                samples.append(
                    pd.DataFrame(dict(replicate=r, UNITID=raw["ids"], multiplicity=raw["weights"]))
                )
    for name, frames in [("refit_predictions", forecasts), ("refit_samples", samples)]:
        pd.concat(frames, ignore_index=True).to_parquet(
            destination / f"{name}.parquet", index=False, compression="zstd"
        )


if __name__ == "__main__":
    from paths import WORK

    export(WORK / "training/refit", WORK / "training")
