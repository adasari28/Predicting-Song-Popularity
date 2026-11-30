# FDS Group 10 - What makes a song popular on Spotify?
# Anuraag Dasari, Priyansh Ratnala, Marc Chishibanji
# runs the whole project: cleaning -> EDA -> models -> feature importance
# usage: python main.py            (full run)
#        python main.py --skip-cv  (skips cross validation, much faster)

import sys
import pandas as pd

from config import RESULTS_DIR
from data_prep import load_data, clean_data
from eda import run_eda
from models import (split_data, run_cross_validation, run_test_evaluation,
                    plot_model_comparison, plot_pred_vs_actual, run_without_genre)
from importance import run_permutation_importance


def main():
    skip_cv = "--skip-cv" in sys.argv
    RESULTS_DIR.mkdir(exist_ok=True)

    print("\n=== 1. load + clean ===")
    df = clean_data(load_data())

    print("\n=== 2. EDA ===")
    run_eda(df)

    print("\n=== 3. models ===")
    X_train, X_test, y_train, y_test = split_data(df)

    if not skip_cv:
        cv_results = run_cross_validation(X_train, y_train)
        print(cv_results)
        cv_results.to_csv(RESULTS_DIR / "cv_results.csv")

    test_results, fitted = run_test_evaluation(X_train, X_test, y_train, y_test)
    no_genre = run_without_genre(X_train, X_test, y_train, y_test)
    all_test = pd.concat([test_results, no_genre])
    print(all_test)
    all_test.to_csv(RESULTS_DIR / "test_results.csv")
    plot_model_comparison(test_results)

    best_name = test_results["test_RMSE"].idxmin()
    print("best model:", best_name)
    plot_pred_vs_actual(fitted[best_name], best_name, X_test, y_test)

    print("\n=== 4. feature importance ===")
    imp = run_permutation_importance(fitted[best_name], best_name, X_test, y_test)
    imp.to_csv(RESULTS_DIR / "feature_importance.csv", header=["importance"])

    print("\ndone - plots in figures/, tables in results/")


if __name__ == "__main__":
    main()

# limitations (for the report):
# - popularity depends on things not in the data: marketing, artist fame, playlist placement, release date
# - popularity is a snapshot at scrape time, so older songs and brand new songs are both skewed
# - many tracks have popularity 0, which pulls the models toward predicting low values
# - dropping duplicate track_ids kept only the first genre, so multi-genre songs lose some info
# - genres were sampled ~1000 tracks each, so genre balance is not how Spotify actually looks
# - feature importance shows association with popularity, not that a feature causes it
