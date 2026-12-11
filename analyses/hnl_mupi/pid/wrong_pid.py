"""How a wrong muon/pion assignment changes the pair kinematics (truth-studies only: truth is never used in a cut).

:func:`pair_table` makes one row per slice from a collapsed slice frame (the :func:`~.mupi_pair.pair_of` tracks): which track is the true muon, the momentum of
each track under each hypothesis for every momentum scheme (``range`` contained tracks only, ``mcs`` forward MCS, ``tle`` the cached
TLE values of scored pairs), the reco directions, and the true pair. :func:`kinematics` then evaluates the pair with the **truth-correct**
or the **flipped** hypotheses, or the truth itself.

Naming: ``A`` is the true muon track, ``B`` the true pion track (``pA_mu`` = momentum of A under the muon hypothesis, ``pA_pi`` = under the
pion hypothesis, ...). Truth momentum of a track is ``sqrt(startE^2 - m^2)`` (first point in the active TPC, what a range/TLE estimator
measures); the true pair uses the generation-point ``genp``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mupi_pair import M_MUON, M_PION, pair_kinematics, pair_of

__all__ = ['SCHEMES', 'pair_table', 'kinematics', 'track_table']

SCHEMES = ('range', 'mcs', 'tle')
_MASS = {13: M_MUON, 211: M_PION}
_SRC = {'range': ('trk', 'rangeP', 'p_'), 'mcs': ('trk', 'mcsP', 'fwdP_'), 'tle': ('tle', None, 'p_')}


def _c(*p):
    return tuple(list(p) + [''] * (6 - len(p)))


def _get(df, g, *path):
    col = _c(g, *path)
    return df[col].to_numpy(float).ravel() if col in df.columns else np.full(len(df), np.nan)


def _mom(df, g, scheme, hyp):
    a, b, pre = _SRC[scheme]
    p = _get(df, g, a, *([b] if b else []), pre + hyp)
    return np.where(p > 0, p, np.nan)


def _true_p(df, g):
    """|p| [GeV/c] of the true particle at the first point in the active TPC, from ``startE`` and its PDG mass."""
    pdg = np.abs(_get(df, g, 'trk', 'truth', 'p', 'pdg'))
    m = np.where(pdg == 13, M_MUON, np.where(pdg == 211, M_PION, np.nan))
    return np.sqrt(np.clip(_get(df, g, 'trk', 'truth', 'p', 'startE') ** 2 - m ** 2, 0, None)) * np.where(np.isfinite(m), 1.0, np.nan)


def track_table(df: pd.DataFrame, g: str, min_pur: float = 0.5, min_comp: float = 0.5) -> pd.DataFrame:
    """One row per slice for track ``g``: truth species, containment, ``p_true`` and the momentum of each scheme under the matching hypothesis."""
    pdg = np.abs(_get(df, g, 'trk', 'truth', 'p', 'pdg'))
    good = (_get(df, g, 'trk', 'truth', 'bestmatch', 'hit_purity') > min_pur) & (_get(df, g, 'trk', 'truth', 'bestmatch', 'hit_completeness') > min_comp)
    t = pd.DataFrame({'pdg': pdg, 'good': good & np.isin(pdg, (13, 211)), 'contained': _get(df, g, 'trk_contained') == 1,
                      'p_true': _true_p(df, g), 'end_process': _get(df, g, 'trk', 'truth', 'p', 'end_process')}, index=df.index)
    for s in SCHEMES:
        for hyp in ('muon', 'pion'):
            t[f'{s}_{hyp}'] = _mom(df, g, s, hyp)
    return t


def pair_table(df: pd.DataFrame, min_pur: float = 0.5, min_comp: float = 0.5) -> pd.DataFrame:
    """One row per slice whose :func:`~.mupi_pair.pair_of` tracks are a clean true muon + charged pion pair (columns described in the module docstring).

    ``contA``/``contB``: reco-contained flags; ``case``: ``('mupi', 'case')`` when present (2 = both scored, the TLE slices).
    """
    g1, g2 = pair_of(df)
    t1, t2 = track_table(df, g1, min_pur, min_comp), track_table(df, g2, min_pur, min_comp)
    ok = t1.good.to_numpy() & t2.good.to_numpy() & (((t1.pdg == 13) & (t2.pdg == 211)) | ((t1.pdg == 211) & (t2.pdg == 13))).to_numpy()
    a_is_1 = (t1.pdg == 13).to_numpy()                 # the first track is the true muon (A)

    def pick(c1, c2, a):
        return np.where(a_is_1, c1, c2) if a else np.where(a_is_1, c2, c1)

    d = {g: np.column_stack([_get(df, g, 'trk', 'dir', x) for x in 'xyz']) for g in (g1, g2)}
    T = pd.DataFrame({'ok': ok, 'a_is_long1': a_is_1,
                      'contA': pick(t1.contained, t2.contained, True), 'contB': pick(t1.contained, t2.contained, False),
                      'ptrueA': pick(t1.p_true, t2.p_true, True), 'ptrueB': pick(t1.p_true, t2.p_true, False),
                      'endA': pick(t1.end_process, t2.end_process, True), 'endB': pick(t1.end_process, t2.end_process, False)}, index=df.index)
    for s in SCHEMES:
        for hyp in ('muon', 'pion'):
            T[f'{s}_A_{hyp}'] = pick(t1[f'{s}_{hyp}'], t2[f'{s}_{hyp}'], True)
            T[f'{s}_B_{hyp}'] = pick(t1[f'{s}_{hyp}'], t2[f'{s}_{hyp}'], False)
    dA = np.where(a_is_1[:, None], d[g1], d[g2])
    dB = np.where(a_is_1[:, None], d[g2], d[g1])
    for i, x in enumerate('xyz'):
        T[f'dA_{x}'], T[f'dB_{x}'] = dA[:, i], dB[:, i]
    # the true pair (generation point)
    gp = {g: np.column_stack([_get(df, g, 'trk', 'truth', 'p', 'genp', x) for x in 'xyz']) for g in (g1, g2)}
    gA = np.where(a_is_1[:, None], gp[g1], gp[g2])
    gB = np.where(a_is_1[:, None], gp[g2], gp[g1])
    for i, x in enumerate('xyz'):
        T[f'gA_{x}'], T[f'gB_{x}'] = gA[:, i], gB[:, i]
    T['case'] = _get(df, 'mupi', 'case') if _c('mupi', 'case') in df.columns else np.nan
    return T


def _vec(T, name):
    return T[[f'{name}_x', f'{name}_y', f'{name}_z']].to_numpy(float)


def kinematics(T: pd.DataFrame, scheme: str, mode: str) -> dict:
    """``pt``, ``t``, ``mass``, ``e_mu``, ``e_pi``, ``p_mu``, ``p_pi`` of the pair: ``mode`` ``'correct'`` (true muon gets the muon hypothesis),
    ``'flipped'`` (true muon treated as a pion and the pion as a muon) or ``'true'`` (generation-point truth, ``scheme`` ignored).
    ``e_mu`` / ``e_pi`` / ``p_mu`` / ``p_pi`` belong to the track *assigned* the muon / pion hypothesis."""
    dA, dB = _vec(T, 'dA'), _vec(T, 'dB')
    if mode == 'true':
        gA, gB = _vec(T, 'gA'), _vec(T, 'gB')
        pA, pB = np.linalg.norm(gA, axis=1), np.linalg.norm(gB, axis=1)
        k = pair_kinematics(pA, pB, gA / pA[:, None], gB / pB[:, None])
        return {**k, 'p_mu': pA, 'p_pi': pB}
    if mode == 'correct':
        p_mu, p_pi, d_mu, d_pi = T[f'{scheme}_A_muon'].to_numpy(float), T[f'{scheme}_B_pion'].to_numpy(float), dA, dB
    elif mode == 'flipped':
        p_mu, p_pi, d_mu, d_pi = T[f'{scheme}_B_muon'].to_numpy(float), T[f'{scheme}_A_pion'].to_numpy(float), dB, dA
    else:
        raise ValueError(mode)
    return {**pair_kinematics(p_mu, p_pi, d_mu, d_pi), 'p_mu': p_mu, 'p_pi': p_pi}
