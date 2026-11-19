"""HNL mu-pi loaders: ``load_mc`` (BNB nu + cosmics) and ``load_mchnl`` (MeVPrtl HNL).

Both pre-fill :func:`cafpybara.core.io.load_mc` with ``rec_key='rec'``, this
analysis's preprocessing (PFP -> slice collapse, timing) and truth
categorisation.

``max_events`` keeps only the first N events (``(__ntuple, entry)`` pairs) of
each split before preprocessing, for quick layout checks. For a one-split file
the returned POT is the header POT up to the last kept event; otherwise it is
scaled by the kept fraction of header events, which is only approximate: use
it for layout, not for numbers.

``load_mchnl`` pre-fills :func:`cafpybara.core.io.load_mevprtl` (as hnlpi0
does) and returns ``(df, pot, info)`` with ``info = {'simU', 'hnlM'}``. Core
adds ``weights_mc`` = flux x ray x decay weight of the slice's HNL, falling back
to the event's ``mevprtl`` truth weight for slices without one (cosmic slices
in cosmic-overlay samples). ``sum(weights_mc) * pot_target / pot`` is the
expected number of slices at ``pot_target`` and ``info['simU']``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ....core.io import (load_mc as _core_load_mc, load_data as _core_load_data,
                        load_mevprtl as _core_load_mevprtl, load_dfs, get_n_split)
from ....core.selection import select
from ..selection.analysis import define_signal, define_signal_hnl, signal_dict
from ..selection.preprocess import preprocess_mcbnb, preprocess_mchnl, preprocess_databnb, preprocess_dataoff

__all__ = ['load_mc', 'load_mchnl', 'load_data']


def _apply_spill_quality(file, df, pot, ngates, onbeam):
    """On-beam: drop events of bad beam spills and short runs, renormalise POT and gates to the good spills.

    Needs a frame made with the cafpyana ``hnl_data_savepfp_spill`` config (``pot`` with FOM, ``trigger``).
    Off-beam: returned unchanged (no beam-spill table; the run-duration cut would drop the whole sparse
    off-beam sample). See :mod:`.spill_quality`.
    """
    from . import spill_quality as sq
    if not onbeam:
        print("spill quality (off-beam): nothing applied (no beam-spill table; run-duration cut not meaningful)")
        return df, pot, ngates
    t = load_dfs(file, ['hdr', 'pot', 'trigger'])
    hdr, spills, trig = t['hdr'], t['pot'], t['trigger']
    if 'FOM' not in spills.columns:
        raise ValueError(f"{file}: no FOM in the pot table; re-make it with the hnl_data_savepfp_spill config")
    keep, info = sq.spill_quality(trig, spills, hdr=hdr)
    pot = pot * info['pot_good'] / float(spills['TOR875'].sum())
    ngates = ngates * info['n_spills_good'] / info['n_spills']
    ev = df.index.droplevel(list(range(2, df.index.nlevels)))
    mask = keep.reindex(ev).fillna(False).to_numpy(dtype=bool)
    print(f"spill quality (on-beam): kept {info['n_events_kept']}/{info['n_events']} events, "
          f"{int(mask.sum())}/{len(df)} rows; short runs {info['short_runs']}")
    return df[mask], pot, ngates

REC_KEY = "rec"
WEIGHT_COL = ("weights_mc", "", "", "", "", "")
MEVPRTL_KEY = "mevprtl"


def _first_events(preprocess_fn, max_events, last_kept):
    def fn(df):
        events = df.index.droplevel(list(range(2, df.index.nlevels))).unique()[:max_events]
        keep = df.index.droplevel(list(range(2, df.index.nlevels))).isin(events)
        last_kept.append(events.max())
        return preprocess_fn(df[keep])
    return fn


def _kept_fraction(file, max_events, last_kept):
    """POT fraction of the first ``max_events`` events (see module docstring)."""
    hdr = load_dfs(file, ['hdr'], n_max_concat=get_n_split(file))['hdr']
    if get_n_split(file) == 1 and hdr.pot.sum() > 0:
        # The rec table only holds events with a preselected slice, so count
        # the header POT of every event up to the last kept one.
        ev = hdr.index.droplevel(list(range(2, hdr.index.nlevels))) if hdr.index.nlevels > 2 else hdr.index
        upto = np.array([e <= last_kept[0] for e in ev])
        return hdr.pot[upto].sum() / hdr.pot.sum()
    return min(1.0, max_events * get_n_split(file) / len(hdr))


def _load(file, preprocess_fn, define_signal_fn, cuts, max_events, **kwargs):
    if max_events is None:
        return _core_load_mc(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn,
                             define_signal_fn=define_signal_fn, cuts=cuts, **kwargs)
    last_kept = []
    df, pot, ngen = _core_load_mc(file, rec_key=REC_KEY,
                                  preprocess_fn=_first_events(preprocess_fn, max_events, last_kept),
                                  define_signal_fn=define_signal_fn, cuts=cuts, **kwargs)
    frac = _kept_fraction(file, max_events, last_kept)
    return df, pot * frac, ngen * frac


def load_mc(file: str, cuts=None, max_events: int | None = None,
            preprocess_fn=preprocess_mcbnb, define_signal_fn=define_signal, **kwargs):
    """Load a BNB nu + cosmics ``*_savepfp`` frame. See :func:`cafpybara.core.io.load_mc`.

    Adds ``weights_mc`` = 1 (no ``_wgt`` frames yet), which
    :func:`~cafpybara.core.funcs.get_total_cov` needs; hnlpi0 sets the same
    column in its notebook.
    """
    df, pot, ngen = _load(file, preprocess_fn, define_signal_fn, cuts, max_events, **kwargs)
    df[WEIGHT_COL] = 1.0
    return df, pot, ngen


def load_mchnl(file: str, cuts=None, max_events: int | None = None,
               preprocess_fn=preprocess_mchnl, define_signal_fn=define_signal_hnl, **kwargs):
    """Load a MeVPrtl HNL ``*_savepfp`` frame. See :func:`cafpybara.core.io.load_mevprtl`.

    Returns ``(df, pot, info)``: ``pot`` is the MeVPrtl generator POT
    (``histpotdf``), to be used with ``weights_mc``; ``info`` is
    ``{'simU', 'hnlM'}``.
    """
    if max_events is None:
        return _core_load_mevprtl(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn,
                                  define_signal_fn=define_signal_fn, mevprtl_key=MEVPRTL_KEY,
                                  cuts=cuts, **kwargs)
    last_kept = []
    df, pot, info = _core_load_mevprtl(file, rec_key=REC_KEY,
                                       preprocess_fn=_first_events(preprocess_fn, max_events, last_kept),
                                       define_signal_fn=define_signal_fn, mevprtl_key=MEVPRTL_KEY,
                                       cuts=cuts, **kwargs)
    return df, pot * _kept_fraction(file, max_events, last_kept), info


def load_data(file: str, onbeam: bool = True, cuts=None, preprocess_fn=None, spill_quality: bool = True,
              **kwargs):
    """Load a data ``*_savepfp`` frame (``hnl_data_savepfp``): on-beam BNB or off-beam+light.

    ``preprocess_fn`` defaults to :func:`~.preprocess.preprocess_databnb` (on-beam)
    or :func:`~.preprocess.preprocess_dataoff`. Returns ``(df, pot, ngates)``: on-beam
    POT and BNB gates, or (0, off-beam gates). Off-beam rows carry
    ``signal = signal_dict['offbeam']``. See :func:`cafpybara.core.io.load_data`.
    """
    if preprocess_fn is None:
        preprocess_fn = preprocess_databnb if onbeam else preprocess_dataoff
    if not spill_quality:
        return _core_load_data(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn, onbeam=onbeam,
                               cuts=cuts, offbeam_signal_value=signal_dict["offbeam"], **kwargs)
    df, pot, ngates = _core_load_data(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn, onbeam=onbeam,
                                      cuts=None, offbeam_signal_value=signal_dict["offbeam"], **kwargs)
    df, pot, ngates = _apply_spill_quality(file, df, pot, ngates, onbeam)
    return (select(df, cuts=cuts) if cuts is not None else df), pot, ngates
