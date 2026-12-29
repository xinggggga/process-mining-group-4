import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split


def split(frame, strategy, seed=42, n_splits=5, test_size=0.2, holdout="helpdesk"):
    if strategy == "within_domain":
        train, test = train_test_split(np.arange(len(frame)), test_size=test_size, random_state=seed)
    elif strategy == "out_of_domain":
        mask = frame.dataset.eq(holdout).to_numpy()
        if not mask.any() or mask.all():
            raise ValueError("Holdout must select a nonempty proper subset")
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    else:
        raise ValueError(strategy)

    folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(train))
    manifest = frame[["model_id", "dataset", "origin"]].copy()
    manifest["role"] = "test"
    manifest.loc[train, "role"] = "train"
    manifest["dev_fold"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    for number, (_, dev) in enumerate(folds, 1):
        manifest.loc[train[dev], "dev_fold"] = number
    return train, test, folds, manifest
