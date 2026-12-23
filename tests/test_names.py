"""Offline tests for matching the books' player names to tonight's players: a line must never land on someone else.

    python3 tests/test_names.py
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ["NBA_HOME"] = tempfile.mkdtemp()  # tracker/main write here, never into the real output/
sys.path.insert(0, str(HERE.parent))

import main  # noqa: E402
import tracker  # noqa: E402

KNOWN = [(1, "Jalen Williams"), (2, "Jaylin Williams"), (3, "Herbert Jones"), (4, "Ronald Holland II"), (5, "Moritz Wagner"),
         (6, "Franz Wagner"), (7, "Nikola Jokić"), (7, "Nikola Jokic"), (8, "Robert Williams III"), (9, "Paul Reed"),
         (10, "Dorian Finney-Smith"), (11, "Jabari Smith Jr."), (12, "Jalen Smith"), (13, "Giannis Antetokounmpo"),
         (14, "Cameron Boozer"), (15, "Cayden Boozer"), (16, "Tre Jones"), (17, "Tyus Jones")]


def match(names, out=()):
    tonight = {pid: n for pid, n in KNOWN if pid not in out}
    return [main.match_players([n], KNOWN, tonight.items())[n] for n in names]


def test_spellings_of_the_same_player():
    assert match(["Nikola Jokic", "Nikola Jokić", "Robert Williams", "Paul Reed Jr", "Dorian Finney Smith", "Herb Jones", "Ron Holland",
                  "Cam Boozer", "Moe Wagner", "Giannis Antetokoumpo"]) == [
        "Nikola Jokic", "Nikola Jokic", "Robert Williams III", "Paul Reed", "Dorian Finney-Smith", "Herbert Jones", "Ronald Holland II",
        "Cameron Boozer", "Moritz Wagner", "Giannis Antetokounmpo"]


def test_a_player_who_is_out_never_becomes_his_namesake():
    # Jalen Williams is ruled out after the pull; his lines are still in the saved file
    assert match(["Jalen Williams"], out=[1]) == [None]
    assert match(["Jalen Williams", "Jaylin Williams"]) == ["Jalen Williams", "Jaylin Williams"]


def test_an_unknown_name_is_not_guessed():
    assert match(["Jaylin Smith", "Tyrese Jones", "Somebody New", "C Boozer", ""]) == [None] * 5


def test_same_player_is_strict_about_last_names():
    s = tracker.same_player
    assert s("Herb Jones", "Herbert Jones") and s("P.J. Washington Jr.", "PJ Washington") and s("Karl-Anthony Towns", "Karl Anthony Towns")
    assert not s("Jalen Williams", "Jaylin Williams") and not s("Tre Jones", "Tre Johnson") and not s("Seth Curry", "Stephen Curry")
    assert not s("", "") and not s("Nene", "Nene Hilario")


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")
