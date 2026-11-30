# loading and cleaning the dataset

import pandas as pd
from config import DATA_PATH


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # first column is just an old index from the csv export
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    print("raw shape:", df.shape)
    return df


def clean_data(df):
    # missing values per column
    missing = df.isna().sum()
    print("missing values:\n", missing[missing > 0])

    # drop rows missing artist/album/track name (only a handful)
    df = df.dropna(subset=["artists", "album_name", "track_name"])
    print("after dropping missing:", df.shape)

    # duplicates: the same track_id can show up under more than one genre
    print("exact duplicate rows:", df.duplicated().sum())
    print("duplicate track_ids:", df["track_id"].duplicated().sum())
    print("unique tracks:", df["track_id"].nunique())
    genres_per_track = df.groupby("track_id")["track_genre"].nunique()
    print("genres per track:\n", genres_per_track.value_counts().head())

    # keep one row per track so a song in 3 genres doesn't count 3 times
    # note: this keeps the first genre listed, so genre for those tracks is somewhat arbitrary
    df = df.drop_duplicates(subset="track_id", keep="first").reset_index(drop=True)

    # duration in minutes is easier to read than ms
    df["duration_min"] = df["duration_ms"] / 60000
    df = df.drop(columns=["duration_ms"])

    # explicit is True/False, make it 0/1
    df["explicit"] = df["explicit"].astype(int)

    print("clean shape:", df.shape)
    return df
