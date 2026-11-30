# feature importance for the best model

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from config import RANDOM_STATE
from eda import save


def run_permutation_importance(model, name, X_test, y_test, n_sample=5000):
    # permutation importance on original columns (not one-hot pieces)
    # so "track_genre" shows up as one feature instead of 114
    # uses a sample of the test set to keep it fast
    sample = X_test.sample(n=min(n_sample, len(X_test)), random_state=RANDOM_STATE)
    perm = permutation_importance(model, sample, y_test.loc[sample.index],
                                  n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1,
                                  scoring="neg_root_mean_squared_error")

    imp = pd.Series(perm.importances_mean, index=sample.columns).sort_values()
    plt.figure(figsize=(8, 6))
    imp.plot.barh(color="tab:purple")
    plt.title(f"Permutation importance ({name})\nincrease in RMSE when feature is shuffled")
    save("10_feature_importance.png")

    imp = imp.sort_values(ascending=False).round(3)
    print("feature importance:\n", imp)
    return imp
