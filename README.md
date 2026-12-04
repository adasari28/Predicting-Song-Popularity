# What Makes a Song Popular on Spotify?

FDS Group 10 (Brainers) : Anuraag Dasari, Priyansh Ratnala, Marc Chishibanji

We look at whether a track's audio features and genre can predict its Spotify popularity score (0 to 100), and which features matter most. We compare a mean baseline, linear regression, random forest and gradient boosting using RMSE and MAE.

## Dataset

[Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset). It has about 114,000 tracks across 114 genres, and about 89,700 unique tracks after cleaning.

- `data/dataset.csv`: the raw dataset from Kaggle (114,000 rows)
- `data/spotify_clean.csv`: the processed dataset after cleaning (89,740 unique tracks). The notebook creates this file.

## Project structure

```
├── data/              raw dataset.csv and processed spotify_clean.csv
├── src/
│   ├── config.py      paths, feature lists, settings
│   ├── data_prep.py   loading and cleaning
│   ├── eda.py         exploratory plots
│   ├── models.py      model training, cross validation, test evaluation
│   ├── importance.py  permutation feature importance
│   └── main.py        runs everything in order
├── notebooks/
│   └── FDS_Spotify_Popularity.ipynb   same analysis as one notebook
├── figures/           saved plots
├── results/           saved result tables (csv)
├── docs/              project proposal
└── requirements.txt
```

## How to run

1. Clone the repo and go into it:
   ```
   git clone <repo-url>
   cd <repo-name>
   ```

2. Install the packages (use a conda or venv environment if you want):
   ```
   pip install -r requirements.txt
   ```

3. The raw data is already in `data/dataset.csv`.

4. Run the whole project:
   ```
   python src/main.py
   ```
   This cleans the data, makes all the plots, trains the 4 models with 5-fold cross validation, and computes feature importance. It takes around 5 to 10 minutes.

   For a faster run that skips cross validation (about 2 minutes):
   ```
   python src/main.py --skip-cv
   ```

5. Plots are saved to `figures/` and tables to `results/`.

To use the notebook instead, run `jupyter notebook` and open `notebooks/FDS_Spotify_Popularity.ipynb`, then run all cells.

## Results

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Baseline (mean) | 20.45 | 17.12 | 0.00 |
| Linear Regression | 16.85 | 12.01 | 0.32 |
| Random Forest | 17.98 | 13.92 | 0.23 |
| Gradient Boosting | 15.67 | 11.08 | 0.41 |
| Gradient Boosting (no genre) | 18.61 | 14.82 | 0.17 |

- Gradient boosting is the best model.
- Genre is by far the most important feature. Without it, R² drops from 0.41 to 0.17.
- Among the audio features, danceability, duration, instrumentalness, loudness and acousticness matter most, but each one only has a weak relationship with popularity on its own.

## Limitations

- Popularity depends on things that aren't in the data, like marketing, artist fame, playlist placement and release date.
- About 10% of tracks have popularity 0, which pulls predictions down.
- Songs listed under more than one genre were kept once, under their first genre.
- Feature importance shows association, not causation.
