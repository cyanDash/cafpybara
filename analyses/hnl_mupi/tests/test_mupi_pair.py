"""pid.assign_mupi: which track is the muon, where the momenta come from, and the pair kinematics."""
import numpy as np
import pandas as pd
import pytest

from frames import col
from cafpybara.analyses.hnl_mupi.pid import mupi_pair as mp


def pair_frame(rows):
    """``rows``: per slice, {(group, path...): value}; missing fields get defaults."""
    base = {}
    for g, z in (("long1", 1.0), ("long2", 0.0)):
        base.update({f"{g}.trk.len": 100.0 if g == "long1" else 50.0, f"{g}.trk.dir.x": 0.0, f"{g}.trk.dir.y": 0.0,
                     f"{g}.trk.dir.z": 1.0, f"{g}.trk_contained": 1.0, f"{g}.bdt.mupi": -999.0, f"{g}.bdt.proton": -999.0,
                     f"{g}.trk.rangeP.p_muon": 0.30, f"{g}.trk.rangeP.p_pion": 0.32,
                     f"{g}.trk.mcsP.fwdP_muon": 0.40, f"{g}.trk.mcsP.fwdP_pion": 0.42})
    df = pd.DataFrame([{**base, **r} for r in rows])
    df.columns = pd.MultiIndex.from_tuples([col(c) for c in df.columns])
    return df


def get(df, k):
    return df[col(f"mupi.{k}")].to_numpy()


def test_higher_score_is_the_muon_when_both_tracks_are_scored_and_contained():
    df = mp.assign_mupi(pair_frame([{"long1.bdt.mupi": -1.0, "long2.bdt.mupi": 2.0},
                                    {"long1.bdt.mupi": 3.0, "long2.bdt.mupi": 2.0}]))
    assert list(get(df, "case")) == [2, 2]
    assert list(get(df, "swap")) == [1, 0]
    assert list(get(df, "mu_len")) == [50.0, 100.0]
    assert list(get(df, "mu_score")) == [2.0, 3.0]
    # both scored: range momentum with the assigned hypothesis
    assert get(df, "mu_p")[0] == 0.30 and get(df, "pi_p")[0] == 0.32


def test_uncontained_or_single_score_falls_back_to_length_and_mcs():
    df = mp.assign_mupi(pair_frame([
        {"long1.bdt.mupi": -1.0, "long2.bdt.mupi": 2.0, "long2.trk_contained": 0.0},   # side-exit score: not trusted
        {"long2.bdt.mupi": 2.0},                                                         # one scored
        {},                                                                              # none scored
    ]))
    assert list(get(df, "case")) == [1, 1, 0]
    assert not get(df, "swap").any()
    np.testing.assert_allclose(get(df, "mu_p"), 0.40)    # long1, MCS muon hypothesis
    np.testing.assert_allclose(get(df, "pi_p"), 0.42)    # long2, MCS pion hypothesis
    assert np.isnan(get(df, "mu_score")[2])


def test_tle_momentum_replaces_range_when_cached():
    df = mp.assign_mupi(pair_frame([{"long1.bdt.mupi": 1.0, "long2.bdt.mupi": -1.0,
                                     "long2.tle.p_pion": 0.55, "long1.tle.p_muon": -1.0}]))
    assert get(df, "pi_p")[0] == 0.55          # TLE value used
    assert get(df, "mu_p")[0] == 0.30          # no TLE value (-1): range


def test_pair_kinematics_of_back_to_back_and_collinear_tracks():
    # muon along +x, pion along -x, equal momenta: pT = 0, mass = E_mu + E_pi, opening angle 180 deg
    df = mp.assign_mupi(pair_frame([{"long1.trk.dir.z": 0.0, "long1.trk.dir.x": 1.0,
                                     "long2.trk.dir.z": 0.0, "long2.trk.dir.x": -1.0,
                                     "long1.trk.mcsP.fwdP_muon": 0.2, "long2.trk.mcsP.fwdP_pion": 0.2}]))
    e = np.sqrt(0.04 + mp.M_MUON ** 2) + np.sqrt(0.04 + mp.M_PION ** 2)
    assert get(df, "pt")[0] == pytest.approx(0.0, abs=1e-12)
    assert get(df, "mass")[0] == pytest.approx(e)
    assert get(df, "open_angle")[0] == pytest.approx(180.0)
    assert get(df, "t")[0] == pytest.approx(e ** 2)              # (E - p_z)^2 with p_z = 0
    assert get(df, "mu_theta_z")[0] == pytest.approx(90.0)
    assert get(df, "mu_ke")[0] == pytest.approx(np.sqrt(0.04 + mp.M_MUON ** 2) - mp.M_MUON)
