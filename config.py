"""Static configuration: arenas, fantasy scoring presets, model settings."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("NBA_HOME", Path(__file__).parent))
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "output"

# Arena location data: (lat, lon, altitude_ft, utc_offset_standard)
ARENAS = {
    "ATL": (33.757, -84.396, 1050, -5), "BOS": (42.366, -71.062, 20, -5),
    "BKN": (40.683, -73.975, 30, -5),   "CHA": (35.225, -80.839, 750, -5),
    "CHI": (41.881, -87.674, 600, -6),  "CLE": (41.496, -81.688, 650, -5),
    "DAL": (32.790, -96.810, 430, -6),  "DEN": (39.749, -105.008, 5280, -7),
    "DET": (42.341, -83.055, 600, -5),  "GSW": (37.768, -122.388, 10, -8),
    "HOU": (29.751, -95.362, 50, -6),   "IND": (39.764, -86.155, 715, -5),
    "LAC": (33.945, -118.343, 100, -8), "LAL": (34.043, -118.267, 300, -8),
    "MEM": (35.138, -90.051, 250, -6),  "MIA": (25.781, -80.188, 10, -5),
    "MIL": (43.045, -87.917, 600, -6),  "MIN": (44.979, -93.276, 830, -6),
    "NOP": (29.949, -90.082, 10, -6),   "NYK": (40.751, -73.993, 30, -5),
    "OKC": (35.463, -97.515, 1200, -6), "ORL": (28.539, -81.384, 100, -5),
    "PHI": (39.901, -75.172, 40, -5),   "PHX": (33.446, -112.071, 1100, -7),
    "POR": (45.532, -122.667, 50, -8),  "SAC": (38.580, -121.500, 30, -8),
    "SAS": (29.427, -98.438, 650, -6),  "TOR": (43.643, -79.379, 250, -5),
    "UTA": (40.768, -111.901, 4300, -7), "WAS": (38.898, -77.021, 50, -5),
}

# Fantasy scoring presets. Keys are box-score columns.
SCORING = {
    "espn": {"PTS": 1, "FG3M": 1, "FGA": -1, "FGM": 2, "FTA": -1, "FTM": 1,
             "REB": 1, "AST": 2, "STL": 4, "BLK": 4, "TOV": -2},
    "yahoo": {"PTS": 1, "REB": 1.2, "AST": 1.5, "STL": 3, "BLK": 3, "TOV": -1},
    "sleeper": {"PTS": 1, "REB": 1.2, "AST": 1.5, "STL": 3, "BLK": 3, "TOV": -1, "FG3M": 0.5},
    "draftkings": {"PTS": 1, "FG3M": 0.5, "REB": 1.25, "AST": 1.5, "STL": 2, "BLK": 2, "TOV": -0.5},
}
DEFAULT_SCORING = "espn"

# Box-score stats tracked for every player.
BOX = ["MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV",
       "FGM", "FGA", "FG3A", "FTM", "FTA", "OREB", "DREB"]

# Stats we model directly (props + fantasy).
TARGETS = ["MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV",
           "PRA", "PR", "PA", "RA", "STOCKS", "FPTS"]
COUNT_TARGETS = {"PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "PRA", "PR", "PA", "RA", "STOCKS"}

# A player is a "core" rotation piece (whose absence matters) above this many minutes.
CORE_MIN = 20.0
ABSENCE_WINDOW_DAYS = 21
FRESH_GAMES = 2  # a teammate out <= this many games in a row (tonight included) is a 'fresh' absence
HOME_COURT_PTS = 1.4  # per team, applied +/- when estimating team totals

MODEL_PARAMS = dict(learning_rate=0.04, max_iter=600, max_leaf_nodes=31,
                    min_samples_leaf=50, l2_regularization=1.0,
                    early_stopping=True, validation_fraction=0.12,
                    n_iter_no_change=40, random_state=7)
