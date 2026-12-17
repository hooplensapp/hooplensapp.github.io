#!/bin/bash
# Hoop Lens: one command for everything.
#   bash ~/nba_predictor/hooplens.sh          -> nightly run
#   bash ~/nba_predictor/hooplens.sh train    -> weekly retrain
#   bash ~/nba_predictor/hooplens.sh prizepicks -> nightly run with PrizePicks lines
cd "$(dirname "$0")" || exit 1
if [ ! -d env ]; then
  echo "First-time setup (one time only) ..."
  python3 -m venv env || { echo "Run: sudo apt install -y python3.11-venv   then try again."; exit 1; }
  source env/bin/activate && pip install -q -r requirements.txt
fi
source env/bin/activate

if [ "$1" == "train" ]; then
  echo ">>> Getting the newest games ..."; python main.py update
  echo ">>> Training the model (10-25 minutes, keep the laptop open) ..."; python main.py train
  echo; echo "DONE. Model retrained."; exit 0
fi

if [ ! -d models ]; then
  echo "No trained model yet - training first (10-25 minutes) ..."
  python main.py update && python main.py train || exit 1
fi

echo ">>> Step 1 of 3: getting last night's games ..."
python main.py update
echo ">>> Step 2 of 3: grading yesterday's picks ..."
python main.py grade
echo ">>> Step 3 of 3: tonight's props and projections ..."
if [ -f odds_key.txt ]; then
  BOOKS=""; [ "$1" == "prizepicks" ] && BOOKS="--books prizepicks"
  python main.py fetchprops $BOOKS || { echo "(No book lines yet - showing projections only. Try again later in the day.)"; python main.py project; }
else
  python main.py project
fi
echo
echo "=============================================="
echo " DONE! Open the Files app, then:"
echo " Linux files > nba_predictor > output > dashboard.html"
echo " (Your record is in tracker.html in the same folder.)"
echo "=============================================="
