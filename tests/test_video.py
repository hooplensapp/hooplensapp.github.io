"""When is today's video made, kept or skipped (make_video.py)? No browser needed.

    python3 tests/test_video.py
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import make_video as mv  # noqa: E402

at = lambda h, m=0, d=22: datetime(2026, 12, d, h, m, tzinfo=mv.ET)  # noqa: E731
NOON, NIGHT = "2026-12-22T17:00:00Z", "2026-12-23T00:30:00Z"    # noon and 7:30 pm ET


def top(mode="picks", tips=(NIGHT,), last=NIGHT, date="2026-12-22"):
    return dict(date=date, mode=mode, last_tip=last, plays=[dict(player=str(i), tip=t) for i, t in enumerate(tips)] if mode == "picks" else [])


def test_one_or_two_picks_and_none_all_get_a_video():
    assert mv.daily_window(at(15), top()) == "make"
    assert mv.daily_window(at(15), top(tips=(NIGHT, NIGHT))) == "make"
    assert mv.daily_window(at(15), top("none")) == "make"


def test_tip_off_decides_not_a_fixed_time():
    assert mv.daily_window(at(19, 10), top()) == "make"                     # after 6:50, but the game is at 7:30
    assert mv.daily_window(at(19, 25), top()) == "locked"
    assert mv.daily_window(at(13), top(tips=(NOON,))) == "locked"           # a noon game on Christmas
    assert mv.daily_window(at(13), top(tips=(NOON, NIGHT))) == "make"
    assert mv.upcoming(at(13), NIGHT) and not mv.upcoming(at(13), NOON)
    assert mv.daily_window(at(19, 25), top("none")) == "locked"


def test_without_tip_times_the_old_lock_holds():
    assert mv.daily_window(at(18, 40), top(tips=(None,))) == "make"
    assert mv.daily_window(at(18, 50), top(tips=(None,))) == "locked"


def test_wrong_day_or_no_lines():
    assert mv.daily_window(at(15, d=21), top()) == "not-tonight"
    assert mv.daily_window(at(9), top("waiting")) == "early"
    assert mv.daily_window(at(15), {}) == "not-tonight"


def test_yesterdays_video_is_dropped_and_todays_is_not_filmed_twice():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        def put(date, sig=""):
            for f in ("daily.mp4", "daily.jpg"):
                (t / f).write_bytes(b"x")
            (t / "daily.json").write_text(json.dumps(dict(date=date, sig=sig)))
        put("2026-12-21")
        mv.drop_old(t, "2026-12-22")
        assert not (t / "daily.mp4").exists() and not (t / "daily.json").exists()
        put("2026-12-22", mv.same_film(t / "daily.json", t / "daily.mp4", "daily", top())[0])
        mv.drop_old(t, "2026-12-22")
        assert (t / "daily.mp4").exists()
        assert mv.same_film(t / "daily.json", t / "daily.mp4", "daily", top())[1]
        assert not mv.same_film(t / "daily.json", t / "daily.mp4", "daily", top(tips=(NIGHT, NIGHT)))[1]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok ", k)
