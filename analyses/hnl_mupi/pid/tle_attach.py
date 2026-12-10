"""TLE momenta of the scored mu/pi pairs: ``tlehit`` hits -> track dicts -> :func:`tle_energy.tle_momentum` -> ``(g, 'tle', 'p_muon' | 'p_pion')``.

``tlehit`` (cafpyana ``make_tlehitdf``, in the ``*_savepfp`` frames) holds the best-plane recalo hits of the TLE-eligible tracks, indexed
``(__ntuple, entry, slc, pfp, hit)`` like the frame's own ``rec`` rows, so it joins to a slice frame loaded from the **same file** on
``(__ntuple, entry, slc)`` and the track's ``tindex`` (= pfp). Only the tracks :func:`mupi_pair.scored_tracks` accepts, in slices where **both**
long tracks are scored, get a value (that is where :func:`mupi_pair.assign_mupi` uses TLE); each is run under both hypotheses (muon 13, pion 211)
because the role is only the higher BDT score and the flipped-PID studies need the other one too. The dE/dx is already recalo: no ``recalo_dedx``.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .mupi_pair import scored_tracks

__all__ = ['load_tlehit', 'tle_tracks', 'attach_tle', 'run_tle']

HYPOTHESES = {13: 'muon', 211: 'pion'}
_TRK = ["__ntuple", "entry", "slc", "pfp"]


def load_tlehit(file: str) -> pd.DataFrame:
    """The ``tlehit`` table of ``file`` (index ``__ntuple, entry, slc, pfp, hit``; columns rr, dedx, pitch, plane), merged over the file's parts."""
    from ....core.io import load_dfs
    t = load_dfs(file, ["tlehit"])["tlehit"]
    if t.index.nlevels == 1:                       # e.g. the BNB 50k frame: one object index of tuples (a merge with empty per-job pieces)
        t.index = pd.MultiIndex.from_tuples(t.index.to_numpy().tolist())
    t.index = t.index.set_names(_TRK + ["hit"])
    return t


def _pair_tracks(df: pd.DataFrame, scored_only: bool = True, groups: tuple = ('long1', 'long2')):
    """``(ntuple, entry, slc, pfp)`` arrays of the long1 / long2 tracks of the slices where both are scored."""
    if scored_only and tuple(groups) != ('long1', 'long2'):
        raise ValueError('the BDT scores are those of long1 / long2: pass scored_only=False')
    if scored_only:
        ok1, ok2 = scored_tracks(df)
        both = ok1 & ok2
    else:
        both = np.ones(len(df), bool)
    ix = df.index
    out = []
    for g in groups:
        tid = df[(g, 'tindex', '', '', '', '')].to_numpy(float)
        sel = both & np.isfinite(tid)
        out.append(pd.MultiIndex.from_arrays([ix.get_level_values(0)[sel], ix.get_level_values(1)[sel], ix.get_level_values(2)[sel],
                                              tid[sel].astype(int)], names=_TRK))
    return out


def tle_tracks(df: pd.DataFrame, hits: pd.DataFrame, scored_only: bool = True, groups: tuple = ('long1', 'long2')) -> list[dict]:
    """Track dicts ``id=(ntuple, entry, slc, pfp, pdg), pdg, rr, dedx, pitch, best_plane`` for :func:`tle_energy.tle_momentum` (hits sorted by rr)."""
    wanted = pd.MultiIndex.from_tuples(sorted(set(out for ix in _pair_tracks(df, scored_only, groups) for out in ix)), names=_TRK)
    if len(wanted) == 0 or hits.empty:
        return []
    h = hits[hits.index.droplevel('hit').isin(wanted)].reset_index()
    tracks = []
    for key, g in h.groupby(_TRK, sort=False):
        g = g.sort_values("rr", kind="stable")
        rr, de, pi = (g[c].to_numpy(float) for c in ("rr", "dedx", "pitch"))
        plane = int(g["plane"].iloc[0])
        for pdg in HYPOTHESES:
            tracks.append({"id": (*(int(k) for k in key), pdg), "pdg": pdg, "rr": rr, "dedx": de, "pitch": pi, "best_plane": plane})
    return tracks


def attach_tle(df: pd.DataFrame, results: dict, groups: tuple = ('long1', 'long2')) -> pd.DataFrame:
    """Add ``(g, 'tle', 'p_muon' | 'p_pion')`` [GeV/c] to ``df`` from ``{id: P}``; NaN where there is no value (P <= 0 or the track was not run)."""
    ix = df.index
    for g in groups:
        tid = df[(g, 'tindex', '', '', '', '')].to_numpy(float)
        n0, n1, n2 = (ix.get_level_values(i).to_numpy() for i in range(3))
        for pdg, name in HYPOTHESES.items():
            col = np.full(len(df), np.nan)
            for i in range(len(df)):
                if np.isfinite(tid[i]):
                    p = results.get((int(n0[i]), int(n1[i]), int(n2[i]), int(tid[i]), pdg), -1.0)
                    if p > 0:
                        col[i] = p
            df[(g, 'tle', f'p_{name}', '', '', '')] = col
    return df


def run_tle(df: pd.DataFrame, hits: pd.DataFrame, build_dir, cache=None, workers: int = 8, use_data: bool = False, tle_fn=None, log=print):
    """Run TLE on the scored pairs of ``df`` (skipping tracks in ``cache``, a pickle of ``{id: P}``, which is updated) and attach the columns.

    ``use_data``: the data dE/dx maps (data frames); MC otherwise. ``tle_fn``: replaces :func:`tle_energy.tle_momentum` (tests).
    """
    from .tle_energy import tle_momentum
    fn = tle_fn or tle_momentum
    res = pickle.load(open(cache, "rb")) if cache and Path(cache).exists() else {}
    todo = [t for t in tle_tracks(df, hits) if t["id"] not in res]
    log(f"TLE: {len(todo)} tracks to run, {len(res)} cached")
    if todo:
        res.update(fn(todo, build_dir=build_dir, workers=workers, use_data=use_data))
        if cache:
            pickle.dump(res, open(cache, "wb"))
    return attach_tle(df, res)
