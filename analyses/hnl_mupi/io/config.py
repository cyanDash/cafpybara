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
# m300 / m365: ~5000 files each. The others (9 Dec 2026): ~1000 files each, same release, config and merge.
HNL_NEW_MASSES = (260, 280, 320, 340, 375, 385)
HNL_MASSES = tuple(sorted((300, 365) + HNL_NEW_MASSES))
HNL_FILES = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_10/hnl_mupi_m{m}_overlay_v10_14_02_10_savepfp.df" for m in HNL_MASSES}
# input flatcaf URLs behind HNL_FILES, in merge order (global __ntuple ~ line index; check with survivors.py): the persistent copies
# New masses: the list line is not __ntuple (round-robin grid jobs, see PROVENANCE.txt there); find files through HNL_FILE_TABLES.
HNL_URL_LISTS = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_10/hnl_m{m}_urls{'' if m in HNL_NEW_MASSES else '_persistent'}.txt" for m in HNL_MASSES}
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
# 7 Dec 2026: hnl300 extended with the truth-assigned mu/pi tracks of examples/cccoh_pion (7084 -> 14025 entries, the 7084 unchanged;
# the previous file is tle_cache_hnl300_before_cccoh_pion_merge.pkl); "cccoh" = CCCOH_ENRICHED_FILE, made by the same notebook.
TLE_CACHES = {"bnb": TLE_CACHE_DIR + "/tle_cache_bnb.pkl", "data": TLE_CACHE_DIR + "/tle_cache_data.pkl", "cccoh": TLE_CACHE_DIR + "/tle_cache_cccoh.pkl",
              **{f"hnl{m}": f"{TLE_CACHE_DIR}/tle_cache_hnl{m}.pkl" for m in HNL_MASSES}}   # new masses: made on first run
# (cluster, proc) -> flatcaf url, built right after each merge with ``hnl/helper_functions/build_hnl_file_table.py <urls> <csv> --frame <df>``.
# On the data area: JupyterHub has no /pnfs.
FILE_TABLE_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/file_tables"
HNL_FILE_TABLES = {m: f"{FILE_TABLE_DIR}/hnl_m{m}_overlay_v10_14_02_10_file_table.csv" for m in HNL_MASSES}
# CCCOH-enriched BNB sample (GENIE CC coherent only, v10_14_02_10, 500 files x 20 events, hnl_mcnu_savepfp): background, normalised to
# the BNB MC by generated CCCOH counts (loaders.count_gen_cccoh), not by POT (the POT of this sample is not trusted).
# 2026-12-05: ntuple 299 (grid cluster 31089258, subrun 359) removed with drop_ntuples.py: cluster 30862576 had already produced subrun 359 together
# with subrun 72, so those 20 events were in the frame twice. Original: ..._savepfp_with_duplicates.df next to it. The 500-file URL list is unique (subruns 1-500).
CCCOH_ENRICHED_FILE = DF_DIR + "/cccohpion_v10_14_02_10/hnl_mupi_cccohpion_v10_14_02_10_savepfp.df"
# BNB v10_14_02_03: all 100k files, 7.21e19 POT = BNB_FILE (split 0) + the later 50k (split 1), with the tlehit and pidfeat tables
# (merge_dfs.py --keep-splits, 9 Dec 2026). Never load it together with either half.
BNB_FILE_100K = DF_DIR + "/bnb/hnl_mupi_bnb_03_100k_savepfp.df"
BNB_URL_LIST_100K = DF_DIR + "/bnb/bnb_100k_urls.txt"
# The default BNB MC (since 9 Dec 2026: the 100k frame; before, its first half).
BNB_FILE, BNB_URL_LIST = BNB_FILE_100K, BNB_URL_LIST_100K

# Data, hnl_data_savepfp, plain merge (no --fix-subrun). Run 1 (Feb-Jul 2025, SBND2026A gen2 respin BNB+light and
# off-beam+light, both v10_14_02_10) is the default: the per-period timing constants in
# core/timing_calibration.py cover Run 1 only. Run 3 (fixed-dev, ~5e18 POT, Oct 2026) has no calibration yet:
# preprocess_databnb drops every slice.
# On-beam Run 1 now v10_14_02_10 (SBND2026A Gen2_Run1_BNBLight_Data_Respin_FixedDev, 1819 files, merged 26 Nov 2026, no --fix-subrun):
# 90,046 events, hdr POT 4.603e18, with the pidfeat and tlehit tables inside. Two input files carried the same 50 events (two raw
# event-builder files overlap); the copy from file 98314f77 was dropped with helper_functions/drop_ntuples.py (its 2.86e15 POT is gone from hdr).
# The old frame was /data_run1_spill/hnl_mupi_run1_beam_spill_savepfp.df.
DATA_BNB_FILE = DF_DIR + "/data_run1_v10_14_02_10/run1_beam_v10_14_02_10.df"
# The v10_14_02_10 production already adds frameApplyAtCaf to barycenterFM.flashTime; the earlier frames (data_run1_spill) do not. True here because
# DATA_BNB_FILE is v10_14_02_10; set False when loading an older on-beam frame (otherwise the calibrated flash time is shifted by frameApplyAtCaf, 0.3-2.7 us).
# This flag is on-beam only. The v10_14_02_10 off-beam production does NOT add frameApplyAtCaf to flashTime (checked 5 Dec 2026 on 6822 slices matched
# to the old off-beam frame: raw flashTime new - old = 0), so preprocess_dataoff keeps adding it.
DATA_FRAME_APPLIED_AT_CAF = True
# Off-beam Run 1 v10_14_02_10 (SBND2026A Gen2_Run1_OffBeamLight_Data_Respin_Dev, 1524 files, merged 5 Dec 2026, no --fix-subrun): 71,531 events,
# 3,593,622 off-beam gates, with the pidfeat and tlehit tables inside (one input flatcaf, 7c6da367, is empty: 18 events in SAM metadata).
# The old frame was /data_run1_spill/hnl_mupi_run1_offbeam_spill_savepfp.df.
DATA_OFFBEAM_FILE = DF_DIR + "/data_run1_v10_14_02_10/run1_offbeam_v10_14_02_10.df"
DATA_RUN3_BNB_FILE = DF_DIR + "/data_run3/hnl_mupi_data_bnb_savepfp.df"
DATA_RUN3_OFFBEAM_FILE = DF_DIR + "/data_run3/hnl_mupi_data_offbeam_savepfp.df"
# Fraction of off-beam gates that are not cosmic-only (beam-on cosmic fraction correction), as in hnlpi0/nuecc.
OFFBEAM_F = 0.0725

# Small frames for quick layout checks (TEST_MODE in the notebooks): one grid output per sample, copied to the data area
# (see README.txt there). Each is a different small piece of its sample, so yields and weights are NOT physical.
# They sit on /exp (readable locally and on the hub), not on /pnfs: load them with STREAM = False.
# bnb (_03), data and off (v10_14_02_10): grid outputs with the pidfeat and tlehit tables, 5 Dec 2026. The older pre-_10 frames remain in TEST_DIR_OLD.
TEST_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/test_frames_20261205"
TEST_DIR_OLD = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/test_frames"
_TEST_HNL = TEST_DIR_OLD + "_hnl_v10_14_02_10"   # HNL: _10 frames (correctedOpFlash filled, no pidfeat/tlehit), see README there
TEST_FILES = {"bnb": TEST_DIR + "/bnb.df", "off": TEST_DIR + "/off.df", "data": TEST_DIR + "/data.df",
              **{m: f"{_TEST_HNL}/hnl{m}.df" for m in HNL_MASSES},   # the new masses carry pidfeat/tlehit
              "coh": TEST_DIR + "/cccoh.df"}   # the whole CCCOH-enriched frame (small), copied to the data area


def sample_paths(masses=(300, 365), test: bool = False) -> dict:
    """``{'bnb', 'coh', 'off', 'data', 'hnl<m>'}`` -> frame path: the full Run 1 / MC frames, or with ``test=True`` the small test frames."""
    if test:
        return {"bnb": TEST_FILES["bnb"], "coh": TEST_FILES["coh"], "off": TEST_FILES["off"], "data": TEST_FILES["data"],
                **{f"hnl{m}": TEST_FILES[m] for m in masses}}
    return {"bnb": BNB_FILE, "coh": CCCOH_ENRICHED_FILE, "off": DATA_OFFBEAM_FILE, "data": DATA_BNB_FILE, **{f"hnl{m}": HNL_FILES[m] for m in masses}}


# Hit-level PID features (``hnl_pidfeat``, make_pidfeatdf): separate tables, joined to the slice frames by ``pid_bdt.attach_pidfeat_tables``.
# Full coverage: data = the full Run 1 beam / off-beam (keys run, subrun, evt); BNB = all 100k files (100 grid outputs, keys run, subrun, evt);
# HNL = the first 500 files + the rest (keys cluster, proc, evt). MC tables are on persistent next to the frames
# (DF_DIR/pidfeat, copied 2026-11-24 from the data area, cmp-identical; same STREAM rule as the frames); see pidfeat/pidfeat_20261123/README.txt.
_PF = DF_DIR + "/pidfeat"
_PF_FULL = _PF + "/pidfeat_20261123"
PIDFEAT_FILES = {
    "data": [DATA_BNB_FILE],      # the pidfeat table inside the frame
    "off": [DATA_OFFBEAM_FILE],   # the pidfeat table inside the frame
    "bnb": [f"{_PF_FULL}/bnb/hnl_bnb_pidfeat_part{p}_{j}.df" for p in range(1, 11) for j in range(10)],
    **{f"hnl{m}": [_PF + f"/pidfeat_20261119/pidfeat_m{m}.df"] + [f"{_PF_FULL}/m{m}/hnl_m{m}_pidfeat_rest_{j}.df" for j in range(5)]
       for m in (300, 365)},
}
# The earlier PARTIAL MC tables (BNB first 30k events, HNL first 500 files): results made before 2026-11-24 used these.
PIDFEAT_FILES_PARTIAL = {
    "bnb": [_PF + "/pidfeat_20261119/pidfeat_bnb.df", _PF + "/pidfeat_20261119_30k/pidfeat_bnb_extra.df"],
    **{f"hnl{m}": [_PF + f"/pidfeat_20261119/pidfeat_m{m}.df"] for m in (300, 365)},
}

# Slices left after the cosmic-rejection cuts, cached by examples/cut_inspection (io.cache); on the data area so the hub can read it.
CUT_CACHE_DIR = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/cut_inspection_cache"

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
