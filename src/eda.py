# exploratory data analysis - every plot is saved to figures/

import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns

from config import AUDIO_FEATS, FIG_DIR

sns.set_theme(style="whitegrid")


def save(name):
    FIG_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=120)
    plt.close()


def popularity_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["popularity"], bins=50, ax=ax[0])
    ax[0].set_title("Popularity distribution")
    sns.boxplot(x=df["popularity"], ax=ax[1])
    ax[1].set_title("Popularity boxplot")
    save("01_popularity_distribution.png")

    # lots of tracks sit at exactly 0, worth calling out
    print("share of tracks with popularity 0:", round((df["popularity"] == 0).mean(), 3))
    print(df["popularity"].describe())


def feature_distributions(df):
    df[AUDIO_FEATS].hist(bins=40, figsize=(14, 9), layout=(3, 4))
    plt.suptitle("Audio feature distributions")
    save("02_feature_distributions.png")


def popularity_by_genre(df):
    genre_pop = df.groupby("track_genre")["popularity"].agg(["mean", "median", "count"]).sort_values("mean")

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    genre_pop["mean"].tail(15).plot.barh(ax=ax[0], color="tab:green")
    ax[0].set_title("15 most popular genres (mean popularity)")
    genre_pop["mean"].head(15).plot.barh(ax=ax[1], color="tab:red")
    ax[1].set_title("15 least popular genres (mean popularity)")
    save("03_popularity_by_genre.png")
    return genre_pop


def genre_feature_profile(df, genre_pop):
    # average audio profile for the 10 most popular genres
    top_genres = genre_pop["mean"].tail(10).index
    profile = df[df["track_genre"].isin(top_genres)].groupby("track_genre")[
        ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "valence"]
    ].mean()

    plt.figure(figsize=(9, 6))
    sns.heatmap(profile, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Average audio features, top 10 genres by popularity")
    save("04_genre_feature_profile.png")


def high_vs_low(df):
    # high = top 25% of popularity, low = bottom 25%
    q1, q3 = df["popularity"].quantile([0.25, 0.75])
    group = np.where(df["popularity"] >= q3, "high",
            np.where(df["popularity"] <= q1, "low", "mid"))
    hl = df.assign(pop_group=group)
    hl = hl[hl["pop_group"] != "mid"]
    print("cutoffs -> low <=", q1, ", high >=", q3)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.flat, ["danceability", "energy", "loudness", "speechiness",
                                   "acousticness", "instrumentalness", "valence", "duration_min"]):
        sns.boxplot(data=hl, x="pop_group", y=col, order=["low", "high"], ax=ax, showfliers=False)
        ax.set_title(col)
        ax.set_xlabel("")
    save("05_high_vs_low_popularity.png")

    means = hl.groupby("pop_group")[AUDIO_FEATS].mean().T
    print(means)
    return means


def explicit_comparison(df):
    print(df["explicit"].value_counts(normalize=True).round(3))
    print(df.groupby("explicit")["popularity"].agg(["mean", "median", "count"]))

    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="explicit", y="popularity")
    plt.xticks([0, 1], ["Not explicit", "Explicit"])
    plt.title("Popularity: explicit vs non-explicit")
    save("06_explicit_vs_nonexplicit.png")


def correlations(df):
    num_cols = ["popularity"] + AUDIO_FEATS + ["explicit", "mode", "key", "time_signature"]
    corr = df[num_cols].corr()

    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    save("07_correlation_matrix.png")

    pop_corr = corr["popularity"].drop("popularity").sort_values()
    print("correlation with popularity:\n", pop_corr)
    return pop_corr


def run_eda(df):
    popularity_distribution(df)
    feature_distributions(df)
    genre_pop = popularity_by_genre(df)
    genre_feature_profile(df, genre_pop)
    high_vs_low(df)
    explicit_comparison(df)
    correlations(df)
