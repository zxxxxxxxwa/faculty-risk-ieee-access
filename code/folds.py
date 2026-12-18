"""Recover the group allocation without fitting an estimator."""

from design import dev_keys, load_dev, save_csv

save_csv(dev_keys(load_dev()), "development_folds.csv")
