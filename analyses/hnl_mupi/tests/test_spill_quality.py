import numpy as np, pandas as pd
from cafpybara.analyses.hnl_mupi.io.spill_quality import good_fom, spill_quality


def _spills(foms, t0=1000):
    ix = pd.MultiIndex.from_product([[0], [0], range(len(foms))], names=['__ntuple', 'entry', 'i'])
    return pd.DataFrame({'TOR875': 1.0, 'FOM': foms, 'spill_time_sec': [t0 + i for i in range(len(foms))],
                         'spill_time_nsec': 0}, index=ix)


def test_good_fom():
    assert list(good_fom([0, 4, 0.5, 0.979, 0.98, 1.0])) == [False, False, False, False, True, True]


def test_matches_last_earlier_spill_and_normalises_to_good_spills():
    pot = _spills([1.0, 0.5, 1.0, 4])
    tr = pd.DataFrame({'global_trigger_time': [1000.5e9, 1001.5e9, 1002.5e9, 1003.5e9]},
                      index=pd.MultiIndex.from_product([[0], range(4)], names=['__ntuple', 'entry']))
    keep, info = spill_quality(tr, pot)
    assert list(keep) == [True, False, True, False]
    assert info['pot_good'] == 2.0 and info['n_spills_good'] == 2 and info['n_fallback'] == 0


def test_short_run_dropped():
    pot = _spills([1.0] * 4)
    tr = pd.DataFrame({'global_trigger_time': [1000.5e9, 1001.5e9, 1002.5e9, 1003.5e9]},
                      index=pd.MultiIndex.from_product([[0], range(4)], names=['__ntuple', 'entry']))
    hdr = pd.DataFrame({'run': [1, 1, 2, 2]}, index=tr.index)  # both runs span < 20 min
    keep, info = spill_quality(tr, pot, hdr=hdr)
    assert not keep.any() and info["pot_good"] == 0.0 and info['short_runs'] == [1, 2]


def test_dropped_run_periods_remove_their_pot():
    import pandas as pd
    idx = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (0, 2)], names=["__ntuple", "entry"])
    trig = pd.DataFrame({"global_trigger_time": [10.5e9, 20.5e9, 30.5e9]}, index=idx)
    pot = pd.DataFrame({"TOR875": [1.0, 2.0, 4.0], "FOM": [1.0, 1.0, 1.0], "spill_time_sec": [10, 20, 30], "spill_time_nsec": [0, 0, 0]},
                       index=pd.MultiIndex.from_tuples([(0, 0, 0), (0, 1, 0), (0, 2, 0)], names=["__ntuple", "entry", "i"]))
    keep, info = spill_quality(trig, pot, include=[(0, 25e9)], exclude=[(15e9, 22e9)])
    assert list(keep) == [True, False, False]
    assert info["pot_good"] == 1.0 and info["pot_out_of_period"] == 6.0
