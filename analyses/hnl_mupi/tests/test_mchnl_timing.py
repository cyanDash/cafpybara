"""The HNL timing items ported from core.timing_calibration give the same numbers as core."""
import numpy as np
import pandas as pd

from frames import col
import cafpybara.core.timing_calibration as tc
import cafpybara.analyses.hnl_mupi.selection.preprocess as pp

FT = col("slc.barycenterFM.flashTime")


def flash_frame(times):
    df = pd.DataFrame({FT: np.asarray(times, float)})
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_calibration_constants_match_core():
    assert pp.MCHNL_PERIOD_CALIB == tc.mchnl_period_calib
    assert pp.MCHNL_OFFSET_CALIB == tc.mchnl_offset_calib


def test_flashtime_fix_matches_core():
    times = [-1.2, 0.0, 0.37, 1.6, 3.4]
    ours = pp.fix_bfm_flashtime_mchnl(flash_frame(times))[FT].to_numpy()
    core = tc.bugfix_mchnl_bfm_flashtime(flash_frame(times))[FT].to_numpy()
    np.testing.assert_array_equal(ours, core)


def test_flashtime_fix_keeps_sentinel_as_nan_and_applies_once():
    df = pp.fix_bfm_flashtime_mchnl(flash_frame([-999.0, 1.0]))
    assert np.isnan(df[FT].iloc[0])
    again = pp.fix_bfm_flashtime_mchnl(df)
    assert again[FT].iloc[1] == 1.0 - pp.MCHNL_PDS_CABLE_LENGTH_US
