"""HNL mu-pi sample paths.

The frames are cafpyana ``*_savepfp`` outputs (``hnl_mcmevprtl_savepfp`` for
the HNL masses, ``hnl_mcnu_savepfp`` for BNB nu + CORSIKA cosmics), already
cut by the cafpyana preselection (not a clear cosmic, nu_score > 0.5, vertex
in the FV box).

The HNL samples carry the CORSIKA cosmic overlay (sbndcode v10_14_02_03 Gen2, same release as the BNB
MC; prodoverlay_corsika_MeVPrtl_hnl_mupi, ~5000 files x 10 events per mass, three grid batches merged);
hdr.subrun is unique per input file (merge_dfs.py --fix-subrun), the real art subrun is hdr.subrun_orig.
The earlier v10_22_00 overlay frames are kept under ``HNL_FILES_V10_22_00``.
"""

DF_DIR = "/nashome/s/sdas1/persistent/hnl_mupi/dataframes"
# HNL overlay on stock sbndcode v10_14_02_10 (respin, merged with --fix-subrun 26 Nov 2026): frames carry their own pidfeat and tlehit tables.
HNL_FILES = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_10/hnl_mupi_m{m}_overlay_v10_14_02_10_savepfp.df" for m in (300, 365)}
# input flatcaf URLs behind HNL_FILES, in merge order (global __ntuple ~ line index; check with survivors.py): the persistent copies
HNL_URL_LISTS = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_10/hnl_m{m}_urls_persistent.txt" for m in (300, 365)}
# The previous v10_14_02_03 overlay frames (no hit tables; PIDFEAT_FILES below belong to them).
HNL_FILES_V10_14_02_03 = {
    300: DF_DIR + "/hnl_m300_overlay_v10_14_02_03_all/hnl_mupi_m300_overlay_v10_14_02_03_all_savepfp.df",
    365: DF_DIR + "/hnl_m365_overlay_v10_14_02_03_all/hnl_mupi_m365_overlay_v10_14_02_03_all_savepfp.df",
}
HNL_URL_LISTS_V10_14_02_03 = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_03_all/m{m}_urls_all.txt" for m in (300, 365)}
HNL_FILES_V10_22_00 = {
    300: DF_DIR + "/hnl_m300_overlay_full/hnl_mupi_m300_overlay_savepfp.df",
    365: DF_DIR + "/hnl_m365_overlay_full/hnl_mupi_m365_overlay_savepfp.df",
}
# TLE momenta of the scored mu/pi pairs (pid/run_tle_samples.py, 26 Nov 2026): one {id: P} pickle per frame, keyed to THAT frame's index.
# On the data area, not persistent (write-once). Read with pid.tle_attach.run_tle(df, hits, build_dir, cache=...).
TLE_CACHE_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/tle_cache_20261126"
TLE_CACHES = {"bnb": TLE_CACHE_DIR + "/tle_cache_bnb.pkl", "data": TLE_CACHE_DIR + "/tle_cache_data.pkl", **{f"hnl{m}": f"{TLE_CACHE_DIR}/tle_cache_hnl{m}.pkl" for m in (300, 365)}}
# (cluster, proc) -> flatcaf url, built right after each merge with ``hnl/helper_functions/build_hnl_file_table.py <urls> <csv> --frame <df>``.
# On the data area: JupyterHub has no /pnfs.
FILE_TABLE_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/file_tables"
HNL_FILE_TABLES = {m: f"{FILE_TABLE_DIR}/hnl_m{m}_overlay_v10_14_02_10_file_table.csv" for m in (300, 365)}
# BNB v10_14_02_03, first 50k files, 3.608e19 POT, with the tlehit and pidfeat tables (merged 26 Nov 2026, no --fix-subrun).
BNB_FILE = DF_DIR + "/bnb/hnl_mupi_bnb_03_50k_savepfp.df"
BNB_URL_LIST = DF_DIR + "/bnb/bnb_50k_urls.txt"
# BNB v10_14_02_03: 100k files, 7.21e19 POT (60k part 4.33e19 + 40k grid jobs), merged with merge_dfs.py; no hit tables.
BNB_FILE_100K = DF_DIR + "/bnb/hnl_mupi_bnb100k_savepfp.df"
BNB_URL_LIST_100K = DF_DIR + "/bnb/bnb_100k_urls.txt"
BNB_FILE_60K = DF_DIR + "/bnb/hnl_mupi_bnb60k_savepfp.df"

# Data, hnl_data_savepfp, plain merge (no --fix-subrun). Run 1 (Feb-Jul 2025, SBND2026A gen2 respin BNB+light and
# the MCP2025C Fall25 in-time off-beam+light) is the default: the per-period timing constants in
# core/timing_calibration.py cover Run 1 only. Run 3 (fixed-dev, ~5e18 POT, Oct 2026) has no calibration yet:
# preprocess_databnb drops every slice.
# On-beam Run 1 now v10_14_02_10 (SBND2026A Gen2_Run1_BNBLight_Data_Respin_FixedDev, 1819 files, merged 26 Nov 2026, no --fix-subrun):
# 90,046 events, hdr POT 4.603e18, with the pidfeat and tlehit tables inside. Two input files carried the same 50 events (two raw
# event-builder files overlap); the copy from file 98314f77 was dropped with helper_functions/drop_ntuples.py (its 2.86e15 POT is gone from hdr).
# The old frame was /data_run1_spill/hnl_mupi_run1_beam_spill_savepfp.df. Off-beam is still the old frame; PIDFEAT_FILES["data"] still points at its old tables.
DATA_BNB_FILE = DF_DIR + "/data_run1_v10_14_02_10/run1_beam_v10_14_02_10.df"
# The v10_14_02_10 production already adds frameApplyAtCaf to barycenterFM.flashTime; the earlier frames (data_run1_spill) do not. True here because
# DATA_BNB_FILE is v10_14_02_10; set False when loading an older on-beam frame (otherwise the calibrated flash time is shifted by frameApplyAtCaf, 0.3-2.7 us).
# Off-beam (DATA_OFFBEAM_FILE) is still the old production and uses the old behaviour.
DATA_FRAME_APPLIED_AT_CAF = True
DATA_OFFBEAM_FILE = DF_DIR + "/data_run1_spill/hnl_mupi_run1_offbeam_spill_savepfp.df"
DATA_RUN3_BNB_FILE = DF_DIR + "/data_run3/hnl_mupi_data_bnb_savepfp.df"
DATA_RUN3_OFFBEAM_FILE = DF_DIR + "/data_run3/hnl_mupi_data_offbeam_savepfp.df"
# Fraction of off-beam gates that are not cosmic-only (beam-on cosmic fraction correction), as in hnlpi0/nuecc.
OFFBEAM_F = 0.0725

# Small frames for quick layout checks (TEST_MODE in the notebooks): one grid output per sample, copied to the data area
# (see README.txt there). Each is a different small piece of its sample, so yields and weights are NOT physical.
# They sit on /exp (readable locally and on the hub), not on /pnfs: load them with STREAM = False.
TEST_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/test_frames"
TEST_FILES = {"bnb": TEST_DIR + "/bnb.df", "off": TEST_DIR + "/off.df", "data": TEST_DIR + "/data.df",
              300: TEST_DIR + "_hnl_v10_14_02_10/hnl300.df", 365: TEST_DIR + "_hnl_v10_14_02_10/hnl365.df"}   # HNL: _10 frames (correctedOpFlash filled), see README there


def sample_paths(masses=(300, 365), test: bool = False) -> dict:
    """``{'bnb', 'off', 'data', 'hnl<m>'}`` -> frame path: the full Run 1 / MC frames, or with ``test=True`` the small test frames."""
    if test:
        return {"bnb": TEST_FILES["bnb"], "off": TEST_FILES["off"], "data": TEST_FILES["data"],
                **{f"hnl{m}": TEST_FILES[m] for m in masses}}
    return {"bnb": BNB_FILE, "off": DATA_OFFBEAM_FILE, "data": DATA_BNB_FILE, **{f"hnl{m}": HNL_FILES[m] for m in masses}}


# Hit-level PID features (``hnl_pidfeat``, make_pidfeatdf): separate tables, joined to the slice frames by ``pid_bdt.attach_pidfeat_tables``.
# Full coverage: data = the full Run 1 beam / off-beam (keys run, subrun, evt); BNB = all 100k files (100 grid outputs, keys run, subrun, evt);
# HNL = the first 500 files + the rest (keys cluster, proc, evt). MC tables are on persistent next to the frames
# (DF_DIR/pidfeat, copied 2026-11-24 from the data area, cmp-identical; same STREAM rule as the frames); see pidfeat/pidfeat_20261123/README.txt.
_PF = DF_DIR + "/pidfeat"
_PF_FULL = _PF + "/pidfeat_20261123"
PIDFEAT_FILES = {
    "data": [DF_DIR + "/data_run1_spill/hnl_mupi_run1_beam_spill_pidfeat.df"],
    "off": [DF_DIR + "/data_run1_spill/hnl_mupi_run1_offbeam_spill_pidfeat.df"],
    "bnb": [f"{_PF_FULL}/bnb/hnl_bnb_pidfeat_part{p}_{j}.df" for p in range(1, 11) for j in range(10)],
    **{f"hnl{m}": [_PF + f"/pidfeat_20261119/pidfeat_m{m}.df"] + [f"{_PF_FULL}/m{m}/hnl_m{m}_pidfeat_rest_{j}.df" for j in range(5)]
       for m in (300, 365)},
}
# The earlier PARTIAL MC tables (BNB first 30k events, HNL first 500 files): results made before 2026-11-24 used these.
PIDFEAT_FILES_PARTIAL = {
    "bnb": [_PF + "/pidfeat_20261119/pidfeat_bnb.df", _PF + "/pidfeat_20261119_30k/pidfeat_bnb_extra.df"],
    **{f"hnl{m}": [_PF + f"/pidfeat_20261119/pidfeat_m{m}.df"] for m in (300, 365)},
}

# BNB plots are scaled to this POT.
TARGET_POT = 1.0e20

# PDS light-yield detvars (CV, 0.94xLY, 1.19xLY, PMTSPEDecrease), run_number
# 400-500 and 501-600 subsets (~10k files each per sample, ~1.45e19 POT per
# group), from cafpyana hnl_mcnu_detvar. Each subset is built by
# process_detvars --analysis hnl_mupi -s preprocess, then the two stores are
# combined by merge_detvar_stores.py (file_idx 0 = run 400-500, 1 = 501-600).
DETVAR_DIR = DF_DIR + "/detvar"
DETVAR_DICT_FILES = [DETVAR_DIR + "/detvars.h5"]

# No in-time-cosmic sample for this topology yet.
INTIME_FILE = None
