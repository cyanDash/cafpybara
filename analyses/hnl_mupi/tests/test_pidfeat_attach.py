"""attach_pidfeat_file / has_pidfeat: the ``pidfeat`` table of a frame joins to the track groups and feeds the BDTs."""
import numpy as np
import pandas as pd
import pytest

from cafpybara.analyses.hnl_mupi.pid import pid_bdt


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
