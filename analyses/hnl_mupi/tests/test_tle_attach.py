"""pid.tle_attach: hit tables -> TLE track dicts for the scored mu/pi pairs -> (g, 'tle', p_muon|p_pion) columns."""
import pickle

import numpy as np
import pandas as pd
import pytest

from frames import col
from cafpybara.analyses.hnl_mupi.pid import mupi_pair as mp, tle_attach as ta

IDX = ["__ntuple", "entry", "slc"]


def slices(rows):
    """Slice frame: ``rows`` = per slice {(group.path): value}; index (ntuple, entry, slc) = (0, i, 0)."""
    base = {}
    for g in ("long1_mip", "long2_mip"):
        base.update({f"{g}.trk_contained": 1.0, f"{g}.bdt.mupi": -999.0, f"{g}.tindex": np.nan})
    df = pd.DataFrame([{**base, **r} for r in rows])
    df.columns = pd.MultiIndex.from_tuples([col(c) for c in df.columns])
    df.index = pd.MultiIndex.from_arrays([[0] * len(df), range(len(df)), [0] * len(df)], names=IDX)
    return df


def hits(spec):
    """``spec``: {(ntuple, entry, slc, pfp): n_hits} -> tlehit-like frame (flat, index ntuple/entry/slc/pfp/hit)."""
    ix, rows = [], []
    for (n, e, s, p), nh in spec.items():
        for h in range(nh):
            ix.append((n, e, s, p, h))
            rows.append({"rr": 0.4 * (h + 1), "dedx": 2.0 + 0.01 * h, "pitch": 0.4, "plane": 2})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(ix, names=IDX + ["pfp", "hit"]))


PAIR = {"long1_mip.bdt.mupi": 1.0, "long2_mip.bdt.mupi": -1.0, "long1_mip.tindex": 7.0, "long2_mip.tindex": 9.0}


def test_scored_tracks_matches_assign_mupi_definition():
    df = slices([PAIR, {**PAIR, "long2_mip.trk_contained": 0.0}, {}])
    ok1, ok2 = mp.scored_tracks(df)
    assert list(ok1) == [True, True, False] and list(ok2) == [True, False, False]


def test_tracks_only_for_scored_contained_pairs_with_both_hypotheses():
    df = slices([PAIR, {**PAIR, "long2_mip.trk_contained": 0.0}, {}])
    h = hits({(0, 0, 0, 7): 5, (0, 0, 0, 9): 4, (0, 1, 0, 7): 3, (0, 1, 0, 9): 3})
    tr = ta.tle_tracks(df, h)
    assert sorted((t["id"][3], t["pdg"]) for t in tr) == [(7, 13), (7, 211), (9, 13), (9, 211)]
    t = next(t for t in tr if t["id"][3] == 7 and t["pdg"] == 13)
    assert t["id"][:3] == (0, 0, 0) and len(t["rr"]) == 5 and t["best_plane"] == 2
    assert np.all(np.diff(t["rr"]) > 0)


def test_track_without_hits_gets_no_dict_and_no_tle_value():
    df = slices([PAIR])
    tr = ta.tle_tracks(df, hits({(0, 0, 0, 7): 5}))          # long2 has no hit rows
    assert {t["id"][3] for t in tr} == {7}


def test_attach_writes_columns_by_group_and_hypothesis_nan_elsewhere():
    df = slices([PAIR, {}])
    res = {(0, 0, 0, 7, 13): 0.31, (0, 0, 0, 7, 211): 0.33, (0, 0, 0, 9, 13): -1.0, (0, 0, 0, 9, 211): 0.52}
    ta.attach_tle(df, res)
    g = lambda grp, h: df[col(f"{grp}.tle.p_{h}")].to_numpy()
    assert g("long1_mip", "muon")[0] == 0.31 and g("long1_mip", "pion")[0] == 0.33
    assert np.isnan(g("long2_mip", "muon")[0]) and g("long2_mip", "pion")[0] == 0.52     # P <= 0: no value
    assert np.isnan(g("long1_mip", "muon")[1])


def test_assign_mupi_uses_attached_tle():
    df = slices([PAIR])
    for g in ("long1_mip", "long2_mip"):
        for k, v in (("len", 50.0), ("dir.x", 0.0), ("dir.y", 0.0), ("dir.z", 1.0), ("rangeP.p_muon", 0.3), ("rangeP.p_pion", 0.32),
                     ("mcsP.fwdP_muon", 0.4), ("mcsP.fwdP_pion", 0.42)):
            df[col(f"{g}.trk.{k}")] = v
    ta.attach_tle(df, {(0, 0, 0, 7, 13): 0.31, (0, 0, 0, 9, 211): 0.52})
    out = mp.assign_mupi(df)
    assert out[col("mupi.mu_p")].iloc[0] == 0.31 and out[col("mupi.pi_p")].iloc[0] == 0.52


def test_cache_roundtrip_skips_the_estimator(tmp_path):
    df = slices([PAIR])
    h = hits({(0, 0, 0, 7): 5, (0, 0, 0, 9): 4})
    calls = []
    def fake(tracks, **kw):
        calls.append(len(tracks)); return {t["id"]: 0.4 for t in tracks}
    cache = tmp_path / "c.pkl"
    ta.run_tle(df, h, build_dir="x", cache=cache, tle_fn=fake)
    ta.run_tle(df, h, build_dir="x", cache=cache, tle_fn=fake)
    assert calls == [4]                                  # second call: everything from the cache
    assert (df[col("long1_mip.tle.p_muon")] == 0.4).all()


def _write_tlehit(path, index):
    h = pd.DataFrame({"rr": [0.4, 0.8, 0.4], "dedx": [2.0, 2.1, 2.0], "pitch": [0.4] * 3, "plane": [2, 2, 2]}, index=index)
    with pd.HDFStore(path, "w") as s:
        s["split"] = pd.DataFrame({"n_split": [1]})
        s["tlehit_0"] = h


def test_load_tlehit_multiindex(tmp_path):
    ix = pd.MultiIndex.from_tuples([(0, 0, 0, 7, 0), (0, 0, 0, 7, 1), (0, 1, 0, 9, 0)])
    _write_tlehit(tmp_path / "a.df", ix)
    t = ta.load_tlehit(str(tmp_path / "a.df"))
    assert t.index.nlevels == 5 and list(t.index.names) == ["__ntuple", "entry", "slc", "pfp", "hit"]


def test_load_tlehit_tuple_index(tmp_path):
    """The BNB 50k frame has the table's index as one object index of tuples (a merge of per-job pieces, some of them empty)."""
    ix = pd.Index([(0, 0, 0, 7, 0), (0, 0, 0, 7, 1), (0, 1, 0, 9, 0)], tupleize_cols=False)
    _write_tlehit(tmp_path / "b.df", ix)
    t = ta.load_tlehit(str(tmp_path / "b.df"))
    assert t.index.nlevels == 5 and list(t.index.names) == ["__ntuple", "entry", "slc", "pfp", "hit"]
    assert t.index[1] == (0, 0, 0, 7, 1)


def test_update_tle_cache_runs_only_what_is_missing_and_reads_hits_only_then(tmp_path):
    df = slices([PAIR])
    cache, reads, ran = tmp_path / "tle.pkl", [], []

    def load_hits():
        reads.append(1)
        return hits({(0, 0, 0, 7): 5})                        # track 9 has no stored hits

    def fake(tracks, **kw):
        ran.append([t["id"] for t in tracks])
        return {t["id"]: 0.5 for t in tracks}

    args = dict(load_hits=load_hits, build_dir=tmp_path, cache=cache, groups=("long1_mip", "long2_mip"), tle_fn=fake)
    assert ta.update_tle_cache(df, **args) == 2               # track 7, both hypotheses
    assert ta.update_tle_cache(df, **args) == 0
    assert len(reads) == 1 and len(ran) == 1
    out = ta.attach_tle(df, pickle.load(open(cache, "rb")))
    assert out[col("long1_mip.tle.p_muon")].iloc[0] == 0.5 and np.isnan(out[col("long2_mip.tle.p_muon")].iloc[0])
