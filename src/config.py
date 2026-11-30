# shared settings used by every other file

from pathlib import Path

# paths are relative to the repo root, so scripts work from any folder
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "dataset.csv"
FIG_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# audio features used in EDA plots
AUDIO_FEATS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
               "instrumentalness", "liveness", "valence", "tempo", "duration_min"]

# model features
# key, mode, time_signature are categories since the numbers are just labels
NUM_FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                "instrumentalness", "liveness", "valence", "tempo", "duration_min", "explicit"]
CAT_FEATURES = ["track_genre", "key", "mode", "time_signature"]
TARGET = "popularity"
