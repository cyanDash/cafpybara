"""Muon / pion assignment of the two longest tracks and the pair kinematics (the inputs of the HNL BDT).

Applied to a collapsed slice frame with the PID BDT scores attached (``attach_pidfeat_tables``):
the two tracks are ``long1`` and ``long2`` (the two longest track-like PFPs; after the ``mip`` cut
these are, in almost every slice, the two MIP tracks).

A track counts as **scored** when it has a mu/pi BDT score (all five inputs present) **and** is
reco-contained (``trk_contained == 1``). The recalo chi2 uses only fiducial-volume hits within the
last 26 cm of the track, so tracks leaving forward get no score; tracks leaving through a side
often do, but that score is computed near the exit point, not on a Bragg peak, and the BDT was
trained on non-exiting tracks: those are treated as unscored.

* Both tracks scored: the higher mu/pi score is the muon, the other the pion. Momenta: TLE with
  that hypothesis when ``(g, 'tle', 'p_muon' | 'p_pion')`` columns are present, otherwise the
  range momentum with that hypothesis (until the TLE values are cached).
* Otherwise (one or no track scored): ``long1`` = muon, ``long2`` = pion, both momenta from the
  forward MCS fit with that hypothesis.

Adds the ``mupi`` group (per slice): ``case`` (2 both scored, 1 one, 0 none), ``swap`` (muon is
``long2``), ``mu_p``/``pi_p`` [GeV/c], ``mu_ke``/``pi_ke`` (kinetic energy [GeV]), ``mu_len``/
``pi_len`` [cm], ``mu_theta_z``/``pi_theta_z`` [deg], ``open_angle`` [deg], ``pt`` [GeV], ``t``
[GeV^2], ``mass`` [GeV], ``mu_score``/``pi_score`` (mu/pi BDT, NaN if the track has none) and
``mu_pscore``/``pi_pscore`` (proton BDT, high = MIP-like, NaN if none).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ['M_MUON', 'M_PION', 'assign_mupi', 'pair_kinematics', 'scored_tracks']

M_MUON, M_PION = 0.105658, 0.13957
_NO_SCORE = -998.0          # pid_bdt.bdt_score gives -999 where an input is missing


def _c(*p):
    return tuple(list(p) + [''] * (6 - len(p)))


def _get(df, g, *path):
    col = _c(g, *path)
    return df[col].to_numpy(float).ravel() if col in df.columns else np.full(len(df), np.nan)


def _score(df, g, model):
    s = _get(df, g, 'bdt', model)
    return np.where(s > _NO_SCORE, s, np.nan)


def scored_tracks(df: pd.DataFrame):
    """``(ok1, ok2)``: boolean arrays, ``long1`` / ``long2`` is *scored* (mu/pi BDT score present and reco-contained, see the module docstring)."""
    return tuple(np.isfinite(_score(df, g, 'mupi')) & (_get(df, g, 'trk_contained') == 1) for g in ('long1', 'long2'))


def pair_kinematics(p_mu, p_pi, d_mu, d_pi, m_mu: float = M_MUON, m_pi: float = M_PION) -> dict:
    """Pair kinematics from the two momenta [GeV/c] (arrays) and unit directions (``(n, 3)`` arrays).

    ``m_mu`` / ``m_pi`` are the masses given to the "muon" and "pion" track: swap them (and the momenta) to evaluate a wrong
    assignment. Returns ``e_mu``, ``e_pi`` (total energy), ``pt``, ``t`` (``pT^2 + (E - pz)^2``) and ``mass``, all [GeV or GeV^2].
    """
    e_mu, e_pi = np.sqrt(p_mu ** 2 + m_mu ** 2), np.sqrt(p_pi ** 2 + m_pi ** 2)
    P = p_mu[:, None] * d_mu + p_pi[:, None] * d_pi
    E = e_mu + e_pi
    pt = np.hypot(P[:, 0], P[:, 1])
    return {'e_mu': e_mu, 'e_pi': e_pi, 'pt': pt, 't': pt ** 2 + (E - P[:, 2]) ** 2,
            'mass': np.sqrt(np.clip(E ** 2 - (P ** 2).sum(axis=1), 0, None))}


def assign_mupi(df: pd.DataFrame) -> pd.DataFrame:
    """Add the ``mupi`` group (see the module docstring) to ``df`` in place and return it."""
    if _c('long1', 'bdt', 'mupi') not in df.columns:
        print("assign_mupi: no mu/pi BDT scores attached (attach_pidfeat_tables): every slice falls back to length + MCS")
    s1, s2 = _score(df, 'long1', 'mupi'), _score(df, 'long2', 'mupi')
    ok1, ok2 = scored_tracks(df)
    both = ok1 & ok2
    swap = both & (s2 > s1)
    case = ok1.astype(int) + ok2.astype(int)

    def by_role(a1, a2):
        """(muon, pion) values from the long1 / long2 arrays."""
        return np.where(swap, a2, a1), np.where(swap, a1, a2)

    def momentum(g, hyp):
        tle = _get(df, g, 'tle', 'p_' + hyp)
        rng = _get(df, g, 'trk', 'rangeP', 'p_' + hyp)
        mcs = _get(df, g, 'trk', 'mcsP', 'fwdP_' + hyp)
        p = np.where(both, np.where(np.isfinite(tle) & (tle > 0), tle, rng), mcs)
        return np.where(p > 0, p, np.nan)

    # long1 as muon / as pion, long2 as muon / as pion; then pick by role
    p_mu = np.where(swap, momentum('long2', 'muon'), momentum('long1', 'muon'))
    p_pi = np.where(swap, momentum('long1', 'pion'), momentum('long2', 'pion'))
    d = {g: np.column_stack([_get(df, g, 'trk', 'dir', a) for a in 'xyz']) for g in ('long1', 'long2')}
    d_mu = np.where(swap[:, None], d['long2'], d['long1'])
    d_pi = np.where(swap[:, None], d['long1'], d['long2'])

    k = pair_kinematics(p_mu, p_pi, d_mu, d_pi)
    out = {
        'case': case.astype(float), 'swap': swap.astype(float),
        'mu_p': p_mu, 'pi_p': p_pi, 'mu_ke': k['e_mu'] - M_MUON, 'pi_ke': k['e_pi'] - M_PION,
        'open_angle': np.degrees(np.arccos(np.clip((d_mu * d_pi).sum(axis=1), -1, 1))),
        'pt': k['pt'], 't': k['t'], 'mass': k['mass'],
    }
    for name, (a1, a2) in {'len': (_get(df, 'long1', 'trk', 'len'), _get(df, 'long2', 'trk', 'len')),
                           'theta_z': (np.degrees(np.arccos(np.clip(d['long1'][:, 2], -1, 1))),
                                       np.degrees(np.arccos(np.clip(d['long2'][:, 2], -1, 1)))),
                           'score': (s1, s2),
                           'pscore': (_score(df, 'long1', 'proton'), _score(df, 'long2', 'proton'))}.items():
        out['mu_' + name], out['pi_' + name] = by_role(a1, a2)
    for k, v in out.items():
        df[_c('mupi', k)] = v
    n = len(df)
    if n:
        print(f"assign_mupi: {n} slices; both scored {np.mean(case == 2):.1%} (swapped {swap.sum() / max(both.sum(), 1):.1%} of those), "
              f"one {np.mean(case == 1):.1%}, none {np.mean(case == 0):.1%}")
    return df
