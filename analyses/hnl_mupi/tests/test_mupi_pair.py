"""pid.assign_mupi: which track is the muon, where the momenta come from, and the pair kinematics."""
import numpy as np
import pandas as pd
import pytest

from frames import col
from cafpybara.analyses.hnl_mupi.pid import mupi_pair as mp


def pair_frame(rows):
    """``rows``: per slice, {(group, path...): value}; missing fields get defaults."""
    base = {}
    for g, z in (("long1_mip", 1.0), ("long2_mip", 0.0)):
        base.update({f"{g}.trk.len": 100.0 if g == "long1_mip" else 50.0, f"{g}.trk.dir.x": 0.0, f"{g}.trk.dir.y": 0.0,
                     f"{g}.trk.dir.z": 1.0, f"{g}.trk_contained": 1.0, f"{g}.bdt.mupi": -999.0, f"{g}.bdt.proton": -999.0,
                     f"{g}.trk.rangeP.p_muon": 0.30, f"{g}.trk.rangeP.p_pion": 0.32,
                     f"{g}.trk.mcsP.fwdP_muon": 0.40, f"{g}.trk.mcsP.fwdP_pion": 0.42})
    df = pd.DataFrame([{**base, **r} for r in rows])
    df.columns = pd.MultiIndex.from_tuples([col(c) for c in df.columns])
    return df


def get(df, k):
    return df[col(f"mupi.{k}")].to_numpy()


def test_higher_score_is_the_muon_when_both_tracks_are_scored_and_contained():
    df = mp.assign_mupi(pair_frame([{"long1_mip.bdt.mupi": -1.0, "long2_mip.bdt.mupi": 2.0},
                                    {"long1_mip.bdt.mupi": 3.0, "long2_mip.bdt.mupi": 2.0}]))
    assert list(get(df, "case")) == [2, 2]
    assert list(get(df, "swap")) == [1, 0]
    assert list(get(df, "mu_len")) == [50.0, 100.0]
    assert list(get(df, "mu_score")) == [2.0, 3.0]
    # both scored: range momentum with the assigned hypothesis
    assert get(df, "mu_p")[0] == 0.30 and get(df, "pi_p")[0] == 0.32


def test_uncontained_or_single_score_falls_back_to_length_and_mcs():
    df = mp.assign_mupi(pair_frame([
        {"long1_mip.bdt.mupi": -1.0, "long2_mip.bdt.mupi": 2.0, "long2_mip.trk_contained": 0.0},   # side-exit score: not trusted
        {"long2_mip.bdt.mupi": 2.0},                                                         # one scored
        {},                                                                              # none scored
    ]))
    assert list(get(df, "case")) == [1, 1, 0]
    assert not get(df, "swap").any()
    np.testing.assert_allclose(get(df, "mu_p"), 0.40)    # long1, MCS muon hypothesis
    np.testing.assert_allclose(get(df, "pi_p"), 0.42)    # long2, MCS pion hypothesis
    assert np.isnan(get(df, "mu_score")[2])


def test_tle_momentum_replaces_range_when_cached():
    df = mp.assign_mupi(pair_frame([{"long1_mip.bdt.mupi": 1.0, "long2_mip.bdt.mupi": -1.0,
                                     "long2_mip.tle.p_pion": 0.55, "long1_mip.tle.p_muon": -1.0}]))
    assert get(df, "pi_p")[0] == 0.55          # TLE value used
    assert get(df, "mu_p")[0] == 0.30          # no TLE value (-1): range


def test_pair_kinematics_of_back_to_back_and_collinear_tracks():
    # muon along +x, pion along -x, equal momenta: pT = 0, mass = E_mu + E_pi, opening angle 180 deg
    df = mp.assign_mupi(pair_frame([{"long1_mip.trk.dir.z": 0.0, "long1_mip.trk.dir.x": 1.0,
                                     "long2_mip.trk.dir.z": 0.0, "long2_mip.trk.dir.x": -1.0,
                                     "long1_mip.trk.mcsP.fwdP_muon": 0.2, "long2_mip.trk.mcsP.fwdP_pion": 0.2}]))
    e = np.sqrt(0.04 + mp.M_MUON ** 2) + np.sqrt(0.04 + mp.M_PION ** 2)
    assert get(df, "pt")[0] == pytest.approx(0.0, abs=1e-12)
    assert get(df, "mass")[0] == pytest.approx(e)
    assert get(df, "open_angle")[0] == pytest.approx(180.0)
    assert get(df, "t")[0] == pytest.approx(e ** 2)              # (E - p_z)^2 with p_z = 0
    assert get(df, "mu_theta_z")[0] == pytest.approx(90.0)
    assert get(df, "mu_ke")[0] == pytest.approx(np.sqrt(0.04 + mp.M_MUON ** 2) - mp.M_MUON)


def test_pair_kinematics_function_matches_assign_mupi_and_known_cases():
    # back to back, equal momentum: pT = 0, mass = 2E, t = (E - pz)^2 summed; collinear: mass from the two hypotheses
    p_mu, p_pi = np.array([0.3, 0.5]), np.array([0.3, 0.2])
    d_mu = np.array([[0, 0, 1.0], [0, 0, 1.0]])
    d_pi = np.array([[0, 0, -1.0], [0, 0, 1.0]])
    k = mp.pair_kinematics(p_mu, p_pi, d_mu, d_pi)
    e_mu, e_pi = np.sqrt(p_mu ** 2 + mp.M_MUON ** 2), np.sqrt(p_pi ** 2 + mp.M_PION ** 2)
    assert np.allclose(k["pt"], 0)
    assert np.allclose(k["mass"][0], e_mu[0] + e_pi[0])                       # momenta cancel
    assert np.allclose(k["mass"][1] ** 2, (e_mu[1] + e_pi[1]) ** 2 - 0.7 ** 2)
    assert np.allclose(k["t"][1], ((e_mu[1] + e_pi[1]) - 0.7) ** 2)
    assert np.allclose(k["e_mu"], e_mu) and np.allclose(k["e_pi"], e_pi)
    # flipping the hypotheses (muon mass on the pion track) changes the mass but not the sum of momenta
    f = mp.pair_kinematics(p_mu, p_pi, d_mu, d_pi, m_mu=mp.M_PION, m_pi=mp.M_MUON)
    assert not np.allclose(f["mass"], k["mass"]) and np.allclose(f["pt"], k["pt"])
    # the slice frame gives the same numbers
    df = mp.assign_mupi(pair_frame([{"long1_mip.bdt.mupi": 3.0, "long2_mip.bdt.mupi": 2.0}]))
    kk = mp.pair_kinematics(np.array([0.30]), np.array([0.32]), np.array([[0, 0, 1.0]]), np.array([[0, 0, 1.0]]))
    assert np.allclose(get(df, "t"), kk["t"]) and np.allclose(get(df, "mass"), kk["mass"]) and np.allclose(get(df, "pt"), kk["pt"])


def test_a_frame_without_the_mip_pair_assigns_long1_long2():
    df = pair_frame([{}])
    df.columns = pd.MultiIndex.from_tuples([(c[0].replace("_mip", ""), *c[1:]) for c in df.columns])
    out = mp.assign_mupi(df)
    assert get(out, "case")[0] == 0 and get(out, "mu_len")[0] == 100.0      # long1 = muon
    np.testing.assert_allclose(get(out, "mu_p"), 0.40)
