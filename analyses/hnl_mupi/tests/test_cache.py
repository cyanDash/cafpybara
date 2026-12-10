"""The cosmic-rejected slice cache refuses a changed ``meta`` or input file; the timing boundaries do not depend on the machine."""
from datetime import datetime, timezone

import pytest

from cafpybara.analyses.hnl_mupi import load_cache, save_cache
from cafpybara.core import timing_calibration as tc


def test_cache_checks(tmp_path):
    frame, cache = tmp_path / "in.df", tmp_path / "c" / "x.pkl"
    frame.write_bytes(b"abc")
    inputs, meta = {"bnb": str(frame)}, {"version": 1, "cuts": (0.05, -50.0)}
    save_cache(cache, meta, {"n": 3}, inputs=inputs)
    assert load_cache(cache, meta, inputs=inputs) == {"n": 3}
    with pytest.raises(ValueError, match="cuts"):
        load_cache(cache, {**meta, "cuts": (0.1, -50.0)}, inputs=inputs)
    frame.write_bytes(b"abcd")
    with pytest.raises(ValueError, match="changed size"):
        load_cache(cache, meta, inputs=inputs)


def test_period_boundaries_are_chicago_time():
    # 16 Feb 2025 09:43 in Chicago (CST) is 15:43 UTC
    assert tc.tmax_period1a == datetime(2025, 2, 16, 15, 43, tzinfo=timezone.utc).timestamp() * 1e9
