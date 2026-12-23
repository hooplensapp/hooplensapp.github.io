"""The workflow files: valid, no values pasted into scripts, an even trigger grid, supported action versions."""
import re
import subprocess
from pathlib import Path

import pytest
import yaml

DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"
FILES = ["nightly.yml", "tests.yml"]
MAJOR = {"checkout": 7, "setup-python": 7, "cache": 6, "configure-pages": 6, "upload-pages-artifact": 5, "deploy-pages": 5, "upload-artifact": 7}


def steps(name):
    y = yaml.safe_load((DIR / name).read_text())
    return [(j, s) for j, job in y["jobs"].items() for s in job["steps"]]


@pytest.mark.parametrize("name", FILES)
def test_scripts_are_valid_and_take_values_only_from_env(name):
    for _, s in steps(name):
        if "run" in s:
            assert "${{" not in s["run"], s.get("name")
            assert subprocess.run(["bash", "-n"], input=s["run"], text=True, capture_output=True).returncode == 0, s.get("name")


@pytest.mark.parametrize("name", FILES)
def test_actions_are_current(name):
    for _, s in steps(name):
        if "uses" in s:
            a, v = re.fullmatch(r"actions/([a-z-]+)(?:/[a-z]+)?@v(\d+)", s["uses"]).groups()
            assert int(v) >= MAJOR[a], s["uses"]


def test_triggers_are_an_even_grid_of_once_a_day_entries():
    crons = [c["cron"] for c in yaml.safe_load((DIR / "nightly.yml").read_text())[True]["schedule"]]
    m = sorted(int(h) * 60 + int(mi) for mi, h, *rest in map(str.split, crons) if rest == ["*"] * 3)
    assert len(m) == len(crons) == len(set(crons)) and {(b - a) % 1440 for a, b in zip(m, m[1:] + m[:1])} == {20} and all(x % 5 for x in m)


def test_the_odds_key_only_reaches_the_steps_that_need_it():
    assert [s["name"] for _, s in steps("nightly.yml") if "ODDS_API_KEY" in str(s)] == ["Extra markets past the budget (by hand only)", "Lines and board"]


def test_the_history_is_saved_before_the_site_and_marks_come_after_it():
    n = [s.get("name") or s.get("uses", "") for _, s in steps("nightly.yml")]
    order = ["Load the game data and the pick history", "Lines and board", "Save the pick history", "Upload", "Publish", "Mark what is done", "Save what is done", "Health check"]
    assert [x for x in n if x in order] == order
