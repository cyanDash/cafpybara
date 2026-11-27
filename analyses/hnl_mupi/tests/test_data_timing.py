"""On-beam data flash-time calibration: a production that already applied ``frameApplyAtCaf`` must not get it added a second time.

Measured 27 Nov 2026 on matching triggers of the old and the v10_14_02_10 Run 1 frames: raw ``flashTime`` (new) = raw ``flashTime`` (old) + ``frameApplyAtCaf`` / 1e3 [us]."""
import numpy as np
import pandas as pd

from frames import col
import cafpybara.core.timing_calibration as tc
import cafpybara.analyses.hnl_mupi.selection.preprocess as pp
from cafpybara.analyses.hnl_mupi import config

FT, VZ, FAC, TDC = col("slc.barycenterFM.flashTime"), col("slc.vertex.z"), col("frameApplyAtCaf"), col("tdcRwm")
GOOD = int(tc.tmin_period1d + 3600e9)             # inside the good period "1d" (ns since epoch)


def frame(ft, fac, z=100.0):
    n = len(ft)
    df = pd.DataFrame({FT: np.asarray(ft, float), VZ: np.full(n, z), FAC: np.asarray(fac, float), TDC: np.full(n, GOOD, dtype=np.int64)})
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_timing_correction_adds_the_frame_offset_unless_already_applied():
    fac = np.array([265.0, 1932.0, 2720.0])
    old = frame([-0.74, -0.74, -0.74], fac)
    new = frame(np.array([-0.74] * 3) + fac / 1e3, fac)            # the new production: the offset is inside flashTime
    a = tc.timing_correction(old.copy(), period=18.931, t0_offset=-525.165, prefix="calib", ifData=True)
    b = tc.timing_correction(new.copy(), period=18.931, t0_offset=-525.165, prefix="calib", ifData=True, frame_applied=True)
    c = tc.timing_correction(new.copy(), period=18.931, t0_offset=-525.165, prefix="calib", ifData=True)           # default: the old behaviour
    key = col("slc.barycenterFM.flashTime_calib")
    np.testing.assert_allclose(b[key].to_numpy(), a[key].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(c[key].to_numpy() - a[key].to_numpy(), fac, atol=1e-6)      # the double count is exactly frameApplyAtCaf [ns]


def test_databnb_calibration_default_behaviour_is_unchanged():
    old = frame([-0.74, -0.73], [1000.0, 2000.0])
    out = tc.data_correct_good(old, {"1d": [tc.tmin_period1d, tc.tmax_period1d]}, tc.odict, tc.pdict)
    expect = (np.array([-0.74, -0.73]) + np.array([1000.0, 2000.0]) / 1e3) * 1000 - 100.0 / 29.97 + tc.odict["1d"] + tc.pdict["1d"] / 2
    np.testing.assert_allclose(out[col("slc.barycenterFM.flashTime_calib")].to_numpy(), expect)


def test_hnl_mupi_data_preprocess_follows_the_config_flag():
    assert config.DATA_FRAME_APPLIED_AT_CAF is True        # the on-beam frame in the config is the v10_14_02_10 one
    fac = np.array([1000.0, 2000.0])
    new = frame(np.array([-0.74, -0.73]) + fac / 1e3, fac)
    key = col("slc.barycenterFM.flashTime_calib")
    got_cfg = tc.data_correct_good(new.copy(), {"1d": [tc.tmin_period1d, tc.tmax_period1d]}, tc.odict, tc.pdict, frame_applied=config.DATA_FRAME_APPLIED_AT_CAF)
    expect = (np.array([-0.74, -0.73]) + fac / 1e3) * 1000 - 100.0 / 29.97 + tc.odict["1d"] + tc.pdict["1d"] / 2
    np.testing.assert_allclose(got_cfg[key].to_numpy(), expect)
    assert "frame_applied" in pp.preprocess_databnb.__code__.co_varnames and "frame_applied" in pp.preprocess_databnb_pfp.__code__.co_varnames
