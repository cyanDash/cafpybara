"""pid.wrong_pid: the truth-correct pair reproduces the truth for perfect reco, and the flipped pair differs in a known way."""
import numpy as np
import pandas as pd

from frames import col
from cafpybara.analyses.hnl_mupi.pid import wrong_pid as wp
from cafpybara.analyses.hnl_mupi.pid.mupi_pair import M_MUON, M_PION


def frame(rows):
    """Slices with perfect reco: reco momentum under the true hypothesis = true momentum, directions = truth directions."""
    out = []
    for r in rows:
        d = {}
        for g, (pdg, p, dirn) in zip(("long1_mip", "long2_mip"), r):
            m = M_MUON if pdg == 13 else M_PION
            dirn = np.asarray(dirn, float) / np.linalg.norm(dirn)
            d.update({f"{g}.trk.truth.p.pdg": pdg, f"{g}.trk.truth.p.startE": np.sqrt(p ** 2 + m ** 2),
                      f"{g}.trk.truth.bestmatch.hit_purity": 0.9, f"{g}.trk.truth.bestmatch.hit_completeness": 0.9,
                      f"{g}.trk.truth.p.end_process": 0.0, f"{g}.trk_contained": 1.0,
                      f"{g}.trk.dir.x": dirn[0], f"{g}.trk.dir.y": dirn[1], f"{g}.trk.dir.z": dirn[2],
                      f"{g}.trk.truth.p.genp.x": p * dirn[0], f"{g}.trk.truth.p.genp.y": p * dirn[1], f"{g}.trk.truth.p.genp.z": p * dirn[2]})
            # a range estimator under the wrong hypothesis returns a different momentum (same range, other mass: here +10 % for the muon-vs-pion swap)
            right, wrong = p, p * (1.1 if pdg == 13 else 1 / 1.1)
            d.update({f"{g}.trk.rangeP.p_muon": right if pdg == 13 else wrong, f"{g}.trk.rangeP.p_pion": right if pdg == 211 else wrong,
                      f"{g}.trk.mcsP.fwdP_muon": right if pdg == 13 else wrong, f"{g}.trk.mcsP.fwdP_pion": right if pdg == 211 else wrong})
        out.append(d)
    df = pd.DataFrame(out)
    df.columns = pd.MultiIndex.from_tuples([col(c) for c in df.columns])
    return df


ROWS = [[(13, 0.4, (0, 0.3, 1)), (211, 0.25, (0.2, -0.3, 1))],      # long1 = muon
        [(211, 0.25, (0.2, -0.3, 1)), (13, 0.4, (0, 0.3, 1))],      # long2 = muon (the same pair swapped in the frame)
        [(13, 0.4, (0, 0.3, 1)), (13, 0.3, (0, 0.2, 1))]]            # mu + mu: not a clean mu/pi pair


def test_clean_pair_selection_and_role_mapping():
    T = wp.pair_table(frame(ROWS))
    assert list(T.ok) == [True, True, False]
    assert list(T.a_is_long1[:2]) == [True, False]
    # the same physical pair in both orderings gives identical A / B quantities
    a, b = T.iloc[0], T.iloc[1]
    assert np.isclose(a.ptrueA, b.ptrueA) and np.isclose(a.range_A_muon, b.range_A_muon) and np.isclose(a.dB_x, b.dB_x)


def test_correct_assignment_reproduces_truth_and_flipped_does_not():
    T = wp.pair_table(frame(ROWS))[lambda t: t.ok]
    true = wp.kinematics(T, "range", "true")
    good = wp.kinematics(T, "range", "correct")
    flip = wp.kinematics(T, "range", "flipped")
    for k in ("pt", "t", "mass"):
        assert np.allclose(good[k], true[k]), k
        assert not np.allclose(flip[k], true[k]), k
    # in the flipped pair the "muon" is the true pion track and carries its muon-hypothesis momentum
    assert np.allclose(flip["p_mu"], T.range_B_muon) and np.allclose(flip["p_pi"], T.range_A_pion)
    assert np.allclose(T.ptrueA, 0.4) and np.allclose(T.ptrueB, 0.25)
