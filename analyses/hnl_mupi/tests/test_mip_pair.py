"""``add_mip_pair``: long1_mip / long2_mip are the two longest MIP tracks, long1 / long2 stay the two longest track-like PFPs."""
import numpy as np
import pandas as pd
import pytest

from cafpybara.analyses.hnl_mupi.selection.preprocess import add_mip_pair, candidate_tracks

IX = ["__ntuple", "entry", "rec.slc..index", "rec.slc.reco.pfp..index"]
col = lambda *p: tuple(list(p) + [""] * (6 - len(p)))


def frames():
    # slice 0: a long proton-like track (not a MIP) + two MIPs (40, 80 cm); slice 1: one MIP only
    rows = [(0, 0, 0, 0, 200.0, False), (0, 0, 0, 1, 40.0, True), (0, 0, 0, 2, 80.0, True), (0, 1, 0, 0, 30.0, True)]
    idx = pd.MultiIndex.from_tuples([r[:4] for r in rows], names=IX)
    data = {col("pfp", "tindex"): [r[3] for r in rows], col("pfp", "trk", "len"): [r[4] for r in rows]}
    for a in "xyz":
        data[col("pfp", "trk", "start", a)] = [10.0 if a == "x" else 0.0 if a == "y" else 100.0] * len(rows)
        data[col("pfp", "trk", "end", a)] = [50.0, 50.0, 50.0, 50.0] if a != "z" else [150.0] * len(rows)
        data[col("pfp", "trk", "dir", a)] = [0.0, 0.0, 0.0, 0.0] if a == "y" else [0.6] * 4 if a == "x" else [0.8] * 4
    for k in ("rangeP", "mcsP"):
        pre = "p_" if k == "rangeP" else "fwdP_"
        data[col("pfp", "trk", k, pre + "muon")] = [r[4] / 100 for r in rows]
        data[col("pfp", "trk", k, pre + "pion")] = [r[4] / 100 for r in rows]
    for h in ("muon", "pion"):
        data[col("pfp", "trk", "chi2pid", "I2", "chi2_" + h)] = [1.0] * len(rows)
    df = pd.DataFrame(data, index=idx)
    mip = np.array([r[5] for r in rows])
    feat = pd.DataFrame(dict(nu_d=True, valid=True, ts=0.8, len=[r[4] for r in rows], dist=1.0, chi2mu=np.where(mip, 1.0, 100.0),
                             chi2p=200.0, shw_e=0.0, edge=50.0, cathode=False, highyz=False, vis=0.1, nchild=0), index=idx)
    base = pd.DataFrame({col("slc", "vertex", a): [10.0 if a == "x" else 0.0 if a == "y" else 100.0] * 2 for a in "xyz"},
                        index=idx.droplevel(3).unique())
    return base, candidate_tracks(df, feat), feat


def test_mip_pair_skips_the_longer_non_mip_and_orders_by_length():
    base, trk, feat = frames()
    out = add_mip_pair(base, trk, feat)
    assert list(out[col("long1_mip", "tindex")]) == [2, 0]
    assert out[col("long2_mip", "tindex")].iloc[0] == 1 and np.isnan(out[col("long2_mip", "tindex")].iloc[1])
    # muon momentum 0.8, pion 0.4, both along (0.6, 0, 0.8)
    assert out[col("reco_pt_mip")].iloc[0] == pytest.approx(0.6 * 1.2) and np.isnan(out[col("reco_pt_mip")].iloc[1])
    again = add_mip_pair(out, trk, feat)      # rebuilding replaces the columns
    assert list(again.columns) == list(out.columns)


def test_mip_pair_follows_the_thresholds():
    base, trk, feat = frames()
    out = add_mip_pair(base, trk, feat, mip_chi2mu_max=1000)
    assert out[col("long1_mip", "tindex")].iloc[0] == 0 and out[col("long2_mip", "tindex")].iloc[0] == 2
