import numpy as np
import pytest

from machine_learning.src.data import load_data
from machine_learning.src.splitting import split


@pytest.mark.parametrize("strategy,size", [("within_domain", 1242), ("out_of_domain", 1159)])
def test_partitions(strategy, size):
    frame, groups = load_data()
    train, test, folds, manifest = split(frame, strategy)
    assert len(frame) == 6209 and len(test) == size
    assert len(np.unique(np.r_[train, test])) == len(frame) == len(train) + len(test)
    assert sorted(np.concatenate([dev for _, dev in folds])) == list(range(len(train)))
    assert manifest.loc[test, "dev_fold"].isna().all()
    for i, (fit, dev) in enumerate(folds, 1):
        assert not np.intersect1d(fit, dev).size
        assert manifest.loc[train[dev], "dev_fold"].eq(i).all()
    if strategy == "out_of_domain":
        assert set(test) == set(frame.index[frame.dataset.eq("helpdesk")])
    else:
        assert np.array_equal(test, np.random.RandomState(42).permutation(len(frame))[:size])
