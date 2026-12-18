"""Shared settings for the DTRF forest branch."""


def forest_parameters(leaf=30):
    return dict(n_estimators=500, max_features="sqrt", min_samples_leaf=leaf)
