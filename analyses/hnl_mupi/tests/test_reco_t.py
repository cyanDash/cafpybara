"""Reco |t| of the two longest tracks (preprocess.add_reco_t via collapse_pfp) and the CCCOH category."""
import numpy as np
import pandas as pd
import pytest

from frames import frame, col
import cafpybara.analyses.hnl_mupi.selection.preprocess as pp
from cafpybara.analyses.hnl_mupi.selection.analysis import define_signal, signal_dict

M_MU, M_PI = 0.105658, 0.13957


def slice_row(*tracks, **thr):
    """Collapse one slice made of ``tracks`` (PFP dicts) and return its row."""
    return pp.collapse_pfp(frame({0: list(tracks)}), thresholds=thr or None).iloc[0]


def abs_t(p1, d1, m1, p2, d2, m2):
    """Independent |t|: four-vector algebra with the neutrino along z and E_nu = E1 + E2."""
    P = np.array([0.0, 0.0, 0.0, 0.0])
    for p, d, m in ((p1, d1, m1), (p2, d2, m2)):
        d = np.asarray(d, float) / np.linalg.norm(d)
        P += np.r_[np.sqrt(m ** 2 + p ** 2), p * d]
    q = np.array([P[0], 0.0, 0.0, P[0]])
    dq = q - P
    return abs(dq[0] ** 2 - dq[1:] @ dq[1:])


def test_longest_track_gets_muon_hypothesis_no_swap():
    # Each track's "other" hypothesis momentum is a decoy: a swap would pick it up.
    long_ = {"pfp.trk.len": 80.0, "pfp.trk.end.z": 180.0,
             "pfp.trk.rangeP.p_muon": 0.30, "pfp.trk.rangeP.p_pion": 0.90}
    short = {"pfp.trk.len": 30.0, "pfp.trk.end.z": 130.0,
             "pfp.trk.rangeP.p_muon": 0.90, "pfp.trk.rangeP.p_pion": 0.20}
    r = slice_row(short, long_)                      # PFP order must not matter
    assert r[col("long1.p_reco")] == pytest.approx(0.30)
    assert r[col("long2.p_reco")] == pytest.approx(0.20)
    want = abs_t(0.30, (0, 0, 1), M_MU, 0.20, (0, 0, 1), M_PI)
    assert r[col("reco_t")] == pytest.approx(want)


def test_transverse_momentum_enters_t():
    d1, d2 = (0.6, 0.0, 0.8), (0.0, -0.28, 0.96)
    t1 = {"pfp.trk.len": 80.0, "pfp.trk.dir.x": d1[0], "pfp.trk.dir.y": d1[1], "pfp.trk.dir.z": d1[2],
          "pfp.trk.rangeP.p_muon": 0.40}
    t2 = {"pfp.trk.len": 30.0, "pfp.trk.dir.x": d2[0], "pfp.trk.dir.y": d2[1], "pfp.trk.dir.z": d2[2],
          "pfp.trk.rangeP.p_pion": 0.25}
    r = slice_row(t1, t2)
    assert r[col("reco_t")] == pytest.approx(abs_t(0.40, d1, M_MU, 0.25, d2, M_PI))


def test_uncontained_track_uses_mcs_contained_uses_range():
    exits = {"pfp.trk.len": 80.0, "pfp.trk.end.x": 199.0,          # 1 cm from the x face: < 2 cm margin
             "pfp.trk.rangeP.p_muon": 0.30, "pfp.trk.mcsP.fwdP_muon": 0.70}
    stops = {"pfp.trk.len": 30.0, "pfp.trk.rangeP.p_pion": 0.20, "pfp.trk.mcsP.fwdP_pion": 0.60}
    r = slice_row(exits, stops)
    assert (r[col("long1.trk_contained")], r[col("long2.trk_contained")]) == (0.0, 1.0)
    assert (r[col("long1.p_reco")], r[col("long2.p_reco")]) == (pytest.approx(0.70), pytest.approx(0.20))
    # the margin follows the thresholds: with a 0.5 cm margin the same track counts as contained
    r2 = slice_row(exits, stops, contain_margin=0.5)
    assert r2[col("long1.p_reco")] == pytest.approx(0.30)


def test_high_yz_end_is_uncontained():
    t = {"pfp.trk.len": 80.0, "pfp.trk.end.x": -50.0, "pfp.trk.end.y": 120.0, "pfp.trk.end.z": 300.0, "pfp.trk.mcsP.fwdP_muon": 0.70}
    r = slice_row(t, {"pfp.trk.len": 30.0})
    assert r[col("long1.trk_contained")] == 0.0
    assert r[col("long1.p_reco")] == pytest.approx(0.70)


def test_failed_mcs_fit_or_single_track_gives_nan():
    bad = {"pfp.trk.len": 80.0, "pfp.trk.end.x": 199.0, "pfp.trk.mcsP.fwdP_muon": -1.0}
    assert np.isnan(slice_row(bad, {"pfp.trk.len": 30.0})[col("reco_t")])
    r = slice_row({"pfp.trk.len": 80.0})
    assert np.isnan(r[col("reco_t")]) and np.isnan(r[col("long2.trk_contained")])


def test_cc_coherent_gets_its_own_category():
    cols = ["slc.tmatch.idx", "slc.truth.position.x", "slc.truth.position.y", "slc.truth.position.z",
            "slc.truth.iscc", "slc.truth.genie_mode"]
    rows = [[0, 50.0, 0.0, 100.0, 1, 3],   # CC COH in FV
            [0, 50.0, 0.0, 100.0, 1, 5],   # CC, other mode
            [0, 50.0, 0.0, 100.0, 0, 3],   # NC COH stays NC
            [0, 50.0, 0.0, 470.0, 1, 3],   # CC COH outside FV stays nonFV
            [0, 2.0, 0.0, 100.0, 1, 3]]    # within 5 cm of the cathode: outside the FV
    df = pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples([col(c) for c in cols]))
    got = define_signal(df).signal.tolist()
    assert got == [signal_dict[k] for k in ("CCCOH", "CCother", "NC", "nonFV", "nonFV")]
    assert len(set(signal_dict.values())) == len(signal_dict)
