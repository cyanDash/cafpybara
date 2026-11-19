"""Hit-level calorimetry of selected tracks, read straight from the flatcaf files.

The ``*_savepfp`` frames carry only track-level quantities, so the per-hit dE/dx, dQ/dx, pitch,
residual range ... of the preprocessed ``long1``/``long2`` tracks is read from the flatcaf
(``rec.slc.reco.pfp.trk.calo.<plane>.points.*``, the branches of cafpyana ``makedf.branches``).

Tracks are matched to the file by ``(run, subrun, evt)`` of the event, the slice index and the
PFP index (``tindex``), never by ``__ntuple``: the BNB and data frames are merges of several
grid jobs, so ``__ntuple`` is only a hint for the file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ['read_hits', 'read_hits_many', 'event_keys']

PREFIX = "rec.slc.reco.pfp.trk.calo.%d.points."
HIT_COLS = ["dedx", "dqdx", "pitch", "integral", "rr", "phi", "efield", "tpc", "t", "x", "y", "z"]
_HDR = ["rec.hdr.run", "rec.hdr.subrun", "rec.hdr.evt", "rec.hdr.ismc"]


def event_keys(url: str) -> pd.DataFrame:
    """``entry, run, subrun, evt, ismc`` of every event of a flatcaf (header only, cheap)."""
    import uproot
    a = uproot.open(url)["recTree"].arrays(_HDR, library="np")
    return pd.DataFrame({"entry": np.arange(len(a[_HDR[0]])), "run": a[_HDR[0]], "subrun": a[_HDR[1]],
                         "evt": a[_HDR[2]],
                         "ismc": a[_HDR[3]].astype(bool)})


def _plane_hits(tree, plane, lo, hi, want):
    """Hits of plane ``plane`` for the wanted ``(entry, slc, pfp)`` triples with ``lo <= entry < hi``.

    The flatcaf stores the nested vectors flat (``..length``/``..index`` branches), so the reading goes through
    cafpyana ``pyanalib.pandas_helpers.loadbranches`` like ``makedf.make_trkhitdf``; the frame index is
    (entry, slice, pfp, point) with the entry counted from ``lo``.
    """
    from pyanalib.pandas_helpers import loadbranches
    names = [PREFIX % plane + c for c in HIT_COLS]
    df = loadbranches(tree, names, entry_start=lo, entry_stop=hi).rec.slc.reco.pfp.trk.calo["I%d" % plane].points
    ix = df.index
    out = df[HIT_COLS].reset_index(drop=True)
    out.insert(0, "point", ix.get_level_values(3).to_numpy())
    out.insert(0, "pfp", ix.get_level_values(2).to_numpy())
    out.insert(0, "slc", ix.get_level_values(1).to_numpy())
    out.insert(0, "entry", ix.get_level_values(0).to_numpy() + lo)
    out = out.merge(want, on=["entry", "slc", "pfp"], how="inner")
    out["plane"] = plane
    return out


def read_hits(url: str, wanted: pd.DataFrame, planes=(0, 1, 2), chunk: int = 25) -> pd.DataFrame:
    """Hits of the wanted tracks of one flatcaf.

    ``wanted``: columns ``run, subrun, evt, slc, pfp`` (+ any label columns, kept in the output).
    Returns one row per hit with the ``HIT_COLS``, ``plane``, ``point`` (index along the track) and the
    wanted columns. Tracks whose event is not in the file are absent (see :func:`read_hits_many`).
    """
    import uproot
    tree = uproot.open(url)["recTree"]
    keys = event_keys(url)
    want = wanted.merge(keys, on=["run", "subrun", "evt"], how="inner")
    if want.empty:
        return pd.DataFrame()
    out = []
    entries = np.sort(want.entry.unique())
    for lo in range(entries.min(), entries.max() + 1, chunk):
        hi = lo + chunk
        w = want[(want.entry >= lo) & (want.entry < hi)]
        if w.empty:
            continue
        for plane in planes:
            out.append(_plane_hits(tree, plane, lo, hi, w))
    if not out:
        return pd.DataFrame()
    h = pd.concat(out, ignore_index=True)
    h["url"] = url
    return h


def _worker(args):
    url, wanted, planes = args
    try:
        return url, read_hits(url, wanted, planes), None
    except Exception as ex:                                   # report, do not hide: the caller counts failures
        return url, pd.DataFrame(), repr(ex)


def read_hits_many(urls, wanted: pd.DataFrame, planes=(0, 1, 2), workers: int = 32, per_file: dict | None = None):
    """:func:`read_hits` over many files in a process pool; returns ``(hits, failed)``.

    ``failed`` = ``[(url, error)]`` of unreadable files. Every file is searched for every wanted
    event (``(run, subrun, evt)`` is unique across the sample), so ``wanted`` is shared. Where it is not
    (the BNB MC repeats subruns across files), pass ``per_file = {url: wanted rows of that file}``.
    """
    from multiprocessing import Pool
    hits, failed = [], []
    with Pool(workers) as pool:
        for url, h, err in pool.imap_unordered(_worker, [(u, wanted if per_file is None else per_file[u], planes) for u in urls]):
            if err:
                failed.append((url, err))
            elif len(h):
                hits.append(h)
    return (pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()), failed
