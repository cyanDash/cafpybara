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
HNL_FILES = {
    300: DF_DIR + "/hnl_m300_overlay_v10_14_02_03_all/hnl_mupi_m300_overlay_v10_14_02_03_all_savepfp.df",
    365: DF_DIR + "/hnl_m365_overlay_v10_14_02_03_all/hnl_mupi_m365_overlay_v10_14_02_03_all_savepfp.df",
}
# input flatcaf URLs behind HNL_FILES, in merge order (global __ntuple ~ line index; check with survivors.py)
HNL_URL_LISTS = {m: f"{DF_DIR}/hnl_m{m}_overlay_v10_14_02_03_all/m{m}_urls_all.txt" for m in (300, 365)}
HNL_FILES_V10_22_00 = {
    300: DF_DIR + "/hnl_m300_overlay_full/hnl_mupi_m300_overlay_savepfp.df",
    365: DF_DIR + "/hnl_m365_overlay_full/hnl_mupi_m365_overlay_savepfp.df",
}
# BNB v10_14_02_03: 100k files, 7.21e19 POT (60k part 4.33e19 + 40k grid jobs), merged with merge_dfs.py.
HNL_FILE_TABLES = {m: f"/exp/sbnd/data/users/sdas1/hnl/mu_pi/merge_all_20261118/m{m}_file_table.csv" for m in (300, 365)}   # (cluster, proc) -> flatcaf url
BNB_FILE = DF_DIR + "/bnb/hnl_mupi_bnb100k_savepfp.df"
BNB_URL_LIST = DF_DIR + "/bnb/bnb_100k_urls.txt"
BNB_FILE_60K = DF_DIR + "/bnb/hnl_mupi_bnb60k_savepfp.df"

# Data, hnl_data_savepfp, plain merge (no --fix-subrun). Run 1 (Feb-Jul 2025, SBND2026A gen2 respin BNB+light and
# the MCP2025C Fall25 in-time off-beam+light) is the default: the per-period timing constants in
# core/timing_calibration.py cover Run 1 only. Run 3 (fixed-dev, ~5e18 POT, Oct 2026) has no calibration yet:
# preprocess_databnb drops every slice.
DATA_BNB_FILE = DF_DIR + "/data_run1_spill/hnl_mupi_run1_beam_spill_savepfp.df"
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
              300: TEST_DIR + "/hnl300.df", 365: TEST_DIR + "/hnl365.df"}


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
