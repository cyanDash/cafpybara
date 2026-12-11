"""attach_pidfeat_file / has_pidfeat: the ``pidfeat`` table of a frame joins to the track groups and feeds the BDTs."""
import numpy as np
import pandas as pd
import pytest

from cafpybara.analyses.hnl_mupi.pid import pid_bdt
from cafpybara.analyses.hnl_mupi.selection import preprocess as pp
from frames import frame, neutrino_pfp


def _frame(path, with_pidfeat=True):
    """Minimal split .df: hdr (run, subrun, evt) and, optionally, a pidfeat table with all 7 feature columns."""
    hdr = pd.DataFrame({"run": [1, 1], "subrun": [1, 1], "evt": [10, 11]},
                       index=pd.MultiIndex.from_product([[0], [0, 1]], names=["__ntuple", "entry"]))
    with pd.HDFStore(path, "w") as s:
        s["hdr_0"] = hdr
        s["split"] = pd.DataFrame({"n_split": [1]})
        if with_pidfeat:
            ix = pd.MultiIndex.from_tuples([(0, 0, 0, 3), (0, 1, 0, 5)], names=["__ntuple", "entry", "slc", "pfp"])
            cols = [pid_bdt._FEAT_COLS[n] for n in pid_bdt._FEATURES]
            s["pidfeat_0"] = pd.DataFrame(1.0, index=ix, columns=pd.MultiIndex.from_tuples(cols))


def test_has_pidfeat(tmp_path):
    a, b = str(tmp_path / "with.df"), str(tmp_path / "without.df")
    _frame(a), _frame(b, with_pidfeat=False)
    assert pid_bdt.has_pidfeat(a) and not pid_bdt.has_pidfeat(b)


def test_attach_joins_on_event_slice_pfp(tmp_path):
    f = str(tmp_path / "x.df")
    _frame(f)
    ix = pd.MultiIndex.from_tuples([(0, 0, 0), (0, 1, 0), (0, 1, 1)], names=["__ntuple", "entry", "rec.slc.self"])
    df = pd.DataFrame(index=ix)
    df[("run", "", "", "", "", "")] = 1
    df[("subrun", "", "", "", "", "")] = 1
    df[("evt", "", "", "", "", "")] = [10, 11, 11]
    df[("long1", "tindex", "", "", "", "")] = [3.0, 5.0, 9.0]    # the third track has no feature row
    df[("long2", "tindex", "", "", "", "")] = np.nan
    out = pid_bdt.attach_pidfeat(df, pid_bdt.load_pidfeat(f), groups=("long1", "long2"))
    got = out[("long1", "pidfeat", "nhit", "", "", "")].to_numpy()
    assert got[0] == 1.0 and got[1] == 1.0 and np.isnan(got[2])
    assert np.isnan(out[("long2", "pidfeat", "nhit", "", "", "")]).all()


def test_pfp_scores_follow_every_track_group(tmp_path):
    """Scores attached to the PFP rows reach long1/long2 and the MIP pair; a missing track reads as "no score"."""
    # slice 0: the longest track fails the MIP chi2, so the MIP pair is not long1/long2. slice 1: one track only.
    pfps = frame({0: [{"pfp.trk.len": 90.0, "pfp.trk.chi2pid.I2.chi2_muon": 50.0}, {"pfp.trk.len": 60.0},
                      {"pfp.trk.len": 40.0}, neutrino_pfp(9)],
                  1: [{"pfp.trk.len": 50.0}, neutrino_pfp(9)]})
    ix = pfps.index[pfps[("pfp", "trackScore", "", "", "", "")] > 0.5]
    cols = pd.MultiIndex.from_tuples([pid_bdt._FEAT_COLS[n] for n in pid_bdt._FEATURES])
    values = np.repeat(1.0 + np.arange(len(ix))[:, None], len(cols), axis=1)          # row i holds i + 1
    f = str(tmp_path / "x.df")
    with pd.HDFStore(f, "w") as s:
        s["split"] = pd.DataFrame({"n_split": [1]})
        s["pidfeat_0"] = pd.DataFrame(values, index=ix, columns=cols)
    table = pid_bdt.pfp_pid_table(f, workers=1)
    pd.testing.assert_frame_equal(pid_bdt.pfp_pid_table(f, workers=3), table)

    df = pid_bdt.attach_pfp_pid(pfps, table)
    feat = pp.pfp_features(df)
    base = pp.collapse_pfp(df.copy(), workers=1)
    base = pp.add_mip_pair(base, pp.candidate_tracks(df, feat), feat)
    nhit = lambda g: base[(g, "pidfeat", "nhit", "", "", "")].to_numpy()
    np.testing.assert_array_equal(nhit("long1"), [1, 4])
    np.testing.assert_array_equal(nhit("long2"), [2, np.nan])
    np.testing.assert_array_equal(nhit("long1_mip"), [2, 4])
    np.testing.assert_array_equal(nhit("long2_mip"), [3, np.nan])
    for g in ("long1", "long2", "long1_mip", "long2_mip"):
        score = base[(g, "bdt", "mupi", "", "", "")].to_numpy()
        assert np.isfinite(score).all()
        assert (score[np.isnan(nhit(g))] == -999.0).all()


def test_proton_scores_are_cached_and_the_frame_read_only_for_new_rows(tmp_path, monkeypatch):
    import contextlib
    from cafpybara.analyses.hnl_mupi.pid import pid_bdt

    ix = pd.MultiIndex.from_tuples([(0, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0)])
    reads = []

    def table(file, models):
        reads.append(file)
        return pd.DataFrame({("pfp", "bdt", "proton", "", "", ""): [2.0, -3.0]}, index=ix[:2])
    monkeypatch.setattr(pid_bdt, "pfp_pid_table", table)
    monkeypatch.setattr(pid_bdt, "open_store", lambda f: contextlib.nullcontext())
    args = ("/some/frame.df", lambda: "url", tmp_path / "p.pkl")
    assert pid_bdt.update_proton_scores(ix, *args).tolist() == [2.0, -3.0, -999.0]
    assert pid_bdt.update_proton_scores(ix[1:], *args).tolist() == [-3.0, -999.0] and reads == ["url"]
    pid_bdt.update_proton_scores(ix, "/other/frame.df", *args[1:])
    assert len(reads) == 2
