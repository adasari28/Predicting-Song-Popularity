# model training, cross validation, and test set evaluation

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config import NUM_FEATURES, CAT_FEATURES, TARGET, RANDOM_STATE, TEST_SIZE, CV_FOLDS
from eda import save


def split_data(df):
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print("train:", X_train.shape, " test:", X_test.shape)
    return X_train, X_test, y_train, y_test


def build_preprocessor(num_features=NUM_FEATURES, cat_features=CAT_FEATURES):
    # scale numeric columns, one-hot the categorical ones
    return ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])


def get_models():
    # baseline always predicts the training mean
    # random forest is capped a bit so it runs in reasonable time on a laptop
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=20, min_samples_leaf=5,
                                               n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                                           random_state=RANDOM_STATE),
    }


def make_pipeline(model, preprocess=None):
    return Pipeline([("prep", preprocess or build_preprocessor()), ("model", model)])


def run_cross_validation(X_train, y_train):
    # k-fold cross validation on the training set only
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in get_models().items():
        scores = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, n_jobs=1,
                                scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
        rows.append({
            "model": name,
            "cv_RMSE": -scores["test_neg_root_mean_squared_error"].mean(),
            "cv_RMSE_std": scores["test_neg_root_mean_squared_error"].std(),
            "cv_MAE": -scores["test_neg_mean_absolute_error"].mean(),
            "cv_R2": scores["test_r2"].mean(),
        })
        print(name, "cv done")
    return pd.DataFrame(rows).set_index("model").round(3)


def evaluate(y_true, pred):
    return {
        "test_RMSE": np.sqrt(mean_squared_error(y_true, pred)),
        "test_MAE": mean_absolute_error(y_true, pred),
        "test_R2": r2_score(y_true, pred),
    }


def run_test_evaluation(X_train, X_test, y_train, y_test):
    # refit each model on the full training set and score on the held-out test set
    rows, fitted = [], {}
    for name, model in get_models().items():
        pipe = make_pipeline(model)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        rows.append({"model": name, **evaluate(y_test, pipe.predict(X_test))})
        print(name, "test done")
    return pd.DataFrame(rows).set_index("model").round(3), fitted


def plot_model_comparison(test_results):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    test_results["test_RMSE"].plot.bar(ax=ax[0], color="tab:blue")
    ax[0].set_title("Test RMSE (lower is better)")
    test_results["test_MAE"].plot.bar(ax=ax[1], color="tab:orange")
    ax[1].set_title("Test MAE (lower is better)")
    for a in ax:
        a.tick_params(axis="x", rotation=30)
    save("08_model_comparison.png")


def plot_pred_vs_actual(model, name, X_test, y_test):
    pred = model.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.15, s=8)
    plt.plot([0, 100], [0, 100], "r--")
    plt.xlabel("Actual popularity")
    plt.ylabel("Predicted popularity")
    plt.title(f"Predicted vs actual - {name}")
    save("09_pred_vs_actual.png")


def run_without_genre(X_train, X_test, y_train, y_test):
    # same gradient boosting model without genre, to see what audio features alone can do
    cats = [c for c in CAT_FEATURES if c != "track_genre"]
    pipe = make_pipeline(HistGradientBoostingRegressor(max_iter=300, random_state=RANDOM_STATE),
                         build_preprocessor(NUM_FEATURES, cats))
    pipe.fit(X_train.drop(columns=["track_genre"]), y_train)
    result = evaluate(y_test, pipe.predict(X_test.drop(columns=["track_genre"])))
    print("Gradient Boosting WITHOUT genre:", {k: round(v, 3) for k, v in result.items()})
    return pd.DataFrame([{"model": "Gradient Boosting (no genre)", **result}]).set_index("model").round(3)
