from datetime import datetime
from functools import partial
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Generic timing-calibration engines
# ---------------------------------------------------------------------------

def timing_correction(indf, period=18.936, t0_offset=0, prefix='', ifData=False, frame_applied=False):
    """Add ``slc.barycenterFM.flashTime_<prefix>`` and its ``_mod`` (bunch phase) [ns].

    ``ifData``: add the DAQ frame offset ``frameApplyAtCaf`` [ns] to the flash time (it is not part of ``flashTime`` in the
    older productions). ``frame_applied=True``: the production already added it at CAF level (checked on v10_14_02_10, 27 Nov 2026:
    ``flashTime`` = old ``flashTime`` + ``frameApplyAtCaf``/1e3 [us]), so it is not added a second time.
    """

    var_name = 'flashTime_'+prefix
    var_col = ('slc', 'barycenterFM', var_name, '', '', '')
    mod_col = ('slc', 'barycenterFM', var_name+'_mod', '', '', '')

    if ifData and not frame_applied:
        base = indf.slc.barycenterFM.flashTime + indf.frameApplyAtCaf/1e3
    else:
        base = indf.slc.barycenterFM.flashTime

    corrected = base*1000 - indf.slc.vertex.z/29.97 + t0_offset + period/2
    indf[var_col] = corrected

    indf[mod_col] = corrected % period
    return indf

def data_filter_bad(indf, bad_dict):

    nfilter = 0

    for k,v in bad_dict.items():
        tmin = v[0]
        tmax = v[1]

        tdc = indf['tdcRwm'].astype(np.int64)
        mask = (tdc >= tmin) & (tdc <= tmax)
        nfilter += (len(indf[mask]))
        indf = indf[~mask]

    print(' Remove {:.0f} slices'.format(nfilter))

    return indf

def data_correct_good(indf, good_dict, odict, pdict, frame_applied=False):

    ncorrect = 0
    df_list = []

    tdc = indf['tdcRwm'].astype(np.int64)

    for k,v in good_dict.items():
        tmin = v[0]
        tmax = v[1]

        mask = (tdc >= tmin) & (tdc <= tmax)

        df_chunk = indf[mask]
        ncorrect += (len(df_chunk))

        data_first_peak = odict[k]
        data_period = pdict[k]

        df_chunk = timing_correction(df_chunk, period=data_period, t0_offset=data_first_peak, prefix='calib', ifData=True, frame_applied=frame_applied)

        df_list.append(df_chunk)

    print(' Correct {:.0f} slices'.format(ncorrect))

    return pd.concat(df_list)


# ---------------------------------------------------------------------------
# Run/period boundaries
# ---------------------------------------------------------------------------

# The boundaries are Fermilab wall-clock times; ``tdcRwm`` is a Unix time. Without the zone, ``.timestamp()`` used the machine's own
# (UTC on JupyterHub/EAF, Chicago on the GPVMs), shifting every boundary by 5-6 h.
_chicago = partial(datetime, tzinfo=ZoneInfo("America/Chicago"))

tmin_run1 = _chicago(2025, 2, 10, 0, 0, 0)
tmax_run1 = _chicago(2025, 7, 8, 23, 59, 59)

tmin_period1a = tmin_run1.timestamp() * 1e9
tmax_period1a = _chicago(2025,2,16, 9,43,00).timestamp()*1e9

tmin_period1b = tmax_period1a
tmax_period1b = _chicago(2025,2,16, 19,00,00).timestamp()*1e9

tmin_period1c = tmax_period1b
tmax_period1c = _chicago(2025,2,20, 2,47,00).timestamp()*1e9

tmin_period1d = tmax_period1c 
tmax_period1d = _chicago(2025, 4, 2, 16, 57, 0).timestamp() * 1e9
tmin_rotation = tmax_period1d
tmax_rotation = _chicago(2025, 4, 7, 16, 1, 00).timestamp() * 1e9

tmin_period3a = tmax_rotation
tmax_period3a = _chicago(2025, 4,23, 17,50,0).timestamp() *1e9

tmin_period3b = tmax_period3a
tmax_period3b = _chicago(2025,4,28,20,49,19).timestamp()*1e9

tmin_period3c = tmax_period3b
tmax_period3c = _chicago(2025, 4, 29, 17, 00, 00).timestamp() *1e9

tmin_period3d = tmax_period3c
tmax_period3d = _chicago(2025, 5, 6, 9, 30,0).timestamp() *1e9

tmin_period3e = tmax_period3d
tmax_period3e = _chicago(2025, 5, 6, 15, 20,0).timestamp() *1e9 

tmin_period3f = tmax_period3e
tmax_period3f = _chicago(2025, 6, 2, 15, 0,0).timestamp() *1e9
tmin_period4 = tmax_period3f
tmax_period4 = _chicago(2025, 6, 23, 18, 53, 0).timestamp() * 1e9

tmin_period5a = tmax_period4
tmax_period5a = _chicago(2025,6,26,13,00,00).timestamp() *1e9

tmin_period5b = tmax_period5a
tmax_period5b = _chicago(2025,6,26,21,40,00).timestamp() *1e9

tmin_period5c = tmax_period5b
tmax_period5c = tmax_run1.timestamp() * 1e9


# ---------------------------------------------------------------------------
# Per-sample calibration constants
# ---------------------------------------------------------------------------

mcbnb_offset_calib = -368.945
mcbnb_period_calib = 18.936

mchnl_offset_calib =  mcbnb_offset_calib
mchnl_period_calib = mcbnb_period_calib

offbeam_offset_calib = -525
offbeam_period_calib = 18.936


# ---------------------------------------------------------------------------
# Per-period calibration dicts
# ---------------------------------------------------------------------------

bad_period_dict = {
        "1b": [tmin_period1b, tmax_period1b]
        , "3c": [tmin_period3c, tmax_period3c]
        , "3e": [tmin_period3e, tmax_period3e]
        , "5b": [tmin_period5b, tmax_period5b]
     }

good_period_dict = { 
        "1ac": [tmin_period1a, tmax_period1c]
         ,  "1d": [tmin_period1d, tmax_period1d]
         , "rotation": [tmin_rotation, tmax_rotation]
         , "3a": [tmin_period3a, tmax_period3a]
         , "3b": [tmin_period3b, tmax_period3b] 
         , "3d": [tmin_period3d, tmax_period3d]
         , "3f": [tmin_period3f, tmax_period3f]
         , "4": [tmin_period4, tmax_period4]
         , "5ac": [tmin_period5a, tmax_period5c]
        }

pdict = {
        "1ac": np.float64(18.931)
         , "1d": np.float64(18.933)
         , "rotation": np.float64(18.938)
         , "3a": np.float64(18.936)
         , "3b": np.float64(18.937)
         , "3d": np.float64(18.936)
         , "3f": np.float64(18.936)
         , "4": np.float64(18.935)
         , "5ac": np.float64(18.937)
}

odict = { 
        "1ac": -525.165
         , "1d": -524.987
         , "rotation": -524.700
         , "3a": -524.858
         , "3b": -516.380
         , "3d": -524.780
         , "3f": -513.820
         , "4": -524.365
         , "5ac": -522.738
         }

# Offsets for the corrected opflash time (slc.correctedOpFlash.OpFlashT0Corrected) used in place of barycenterFM.flashTime: odict was fit on flashTime.
# In the v10_14_02_10 data OpFlashT0Corrected is ~2.3 ns earlier than flashTime (light-propagation correction), which BNB MC v10_14_02_03 does not have.
# Run 1 is entirely period '1ac'. First estimate +3.1 ns (folded-phase peak 6.4 ns vs 9.5 ns for BNB MC, 0.5 ns bins). Remeasured on 28 Nov 2026 with
# examples/timing_calibration/phase_stats.py (full Run 1 data, 13,452 slices; BNB MC 112,106 slices; cosmic cuts, spill window 0-1550 ns): the circular mean of
# the folded phase was +0.44 ns (fold 18.936) / +0.64 ns (data at its pdict period 18.931) after the 3.1 ns, so '1ac' gets +2.6 ns. Other periods are NOT refit
# (no data used): same as odict. Refit both data and MC on the corrected time once the v10_14_02_10 BNB MC exists.
CORROPFLASH_SHIFT_1AC = 2.6
odict_corropflash = {**odict, '1ac': odict['1ac'] + CORROPFLASH_SHIFT_1AC}


# ---------------------------------------------------------------------------
# Bugfixes
# ---------------------------------------------------------------------------

def bugfix_mcbnb_bfm_flashtime(indf):

    mc_pds_cable_length = 0.135
    period = 18.936/1000
    indf[('slc', 'barycenterFM', 'flashTime', '', '', '')] = indf[('slc', 'barycenterFM', 'flashTime', '', '', '')] + mc_pds_cable_length + period*2
    return indf

def bugfix_mchnl_bfm_flashtime(indf):

    mc_pds_cable_length = 0.135
    indf[('slc', 'barycenterFM', 'flashTime', '', '', '')] = indf[('slc', 'barycenterFM', 'flashTime', '', '', '')] - mc_pds_cable_length
    return indf