import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y, pred):
    return dict(n_test=len(y), mae=mean_absolute_error(y, pred),
                rmse=np.sqrt(mean_squared_error(y, pred)), r2=r2_score(y, pred),
                spearman=spearmanr(y, pred).statistic if np.ptp(pred) and np.ptp(y) else np.nan)
