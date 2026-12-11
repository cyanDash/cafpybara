"""HNL mu-pi loaders: ``load_mc`` (BNB nu + cosmics) and ``load_mchnl`` (MeVPrtl HNL).

Both pre-fill :func:`cafpybara.core.io.load_mc` with ``rec_key='rec'``, this
analysis's preprocessing (PFP -> slice collapse, timing) and truth
categorisation.

``max_events`` keeps only the first N events (``(__ntuple, entry)`` pairs) of
each split before preprocessing, for quick layout checks. For a one-split file
the returned POT is the header POT up to the last kept event; otherwise it is
scaled by the kept fraction of header events, which is only approximate: use
it for layout, not for numbers.

Every loader opens its file once (a ``root://`` URL is downloaded once) and takes ``workers``: processes for the
PID scoring and PFP collapse. ``None``: on JupyterHub/EAF 8 for :func:`load_mc` (BNB) and 2 for the smaller samples
(:func:`load_mchnl`, :func:`load_data`, :func:`load_cccoh_enriched`), 1 elsewhere; see :mod:`cafpybara.core.parallel`.

``load_mchnl`` pre-fills :func:`cafpybara.core.io.load_mevprtl` (as hnlpi0
does) and returns ``(df, pot, info)`` with ``info = {'simU', 'hnlM'}``. Core
adds ``weights_mc`` = flux x ray x decay weight of the slice's HNL, falling back
to the event's ``mevprtl`` truth weight for slices without one (cosmic slices
in cosmic-overlay samples). ``sum(weights_mc) * pot_target / pot`` is the
expected number of slices at ``pot_target`` and ``info['simU']``.
"""
from __future__ import annotations

from functools import wraps

import numpy as np
import pandas as pd

from ....core.io import (load_mc as _core_load_mc, load_data as _core_load_data,
                        load_mevprtl as _core_load_mevprtl, load_dfs, get_n_split, single_open)
from ....core.parallel import small_sample_workers
from ....core.selection import select
from ....core import timing_calibration as tc
from ....core.preprocess import is_fix_applied
from ..selection.analysis import define_signal, define_signal_hnl, signal_dict, in_fv
from ..selection.preprocess import preprocess_mcbnb, preprocess_mchnl, preprocess_databnb, preprocess_dataoff

__all__ = ['load_mc', 'load_mchnl', 'load_data', 'count_gen_cccoh', 'load_cccoh_enriched']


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
    # the timing calibration drops events of bad (or uncalibrated) run periods: their spills must not count either
    periods = {}
    if is_fix_applied(df, 'databnb_timing_calibration'):
        periods = dict(include=list(tc.good_period_dict.values()), exclude=list(tc.bad_period_dict.values()))
    keep, info = sq.spill_quality(trig, spills, hdr=hdr, **periods)
    pot = pot * info['pot_good'] / float(spills['TOR875'].sum())
    ngates = ngates * info['n_spills_good'] / info['n_spills']
    ev = df.index.droplevel(list(range(2, df.index.nlevels)))
    mask = keep.reindex(ev).fillna(False).to_numpy(dtype=bool)
    print(f"spill quality (on-beam): kept {info['n_events_kept']}/{info['n_events']} events, "
          f"{int(mask.sum())}/{len(df)} rows; short runs {info['short_runs']}")
    print(f"run periods: {info['pot_out_of_period'] / float(spills['TOR875'].sum()):.2%} of the POT is in dropped periods and not counted; "
          f"POT after all spill cuts {pot:.4e}")
    return df[mask], pot, ngates

def _with_pid(preprocess_fn, file, pidfeat):
    """``preprocess_fn``, with the PID features and BDT scores of ``file`` first added to its PFP rows
    (:func:`..pid.pid_bdt.attach_pfp_pid`).

    ``pidfeat=None``: only if the file carries the table (silent otherwise); ``True``: required; ``False``: skip.
    """
    if pidfeat is False:
        return preprocess_fn
    from ..pid import pid_bdt
    if not pid_bdt.has_pidfeat(file):
        if pidfeat:
            raise ValueError(f"{file}: no pidfeat table; re-make it with a *_savepfp config that includes make_pidfeatdf")
        return preprocess_fn
    table = pid_bdt.pfp_pid_table(file)

    def fn(df):
        df = pid_bdt.attach_pfp_pid(df, table)
        return preprocess_fn(df) if preprocess_fn is not None else df
    return fn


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


def _small_sample(loader):
    """Loader decorator, outside :func:`single_open`: ``workers=None`` means :func:`small_sample_workers`."""
    @wraps(loader)
    def wrapped(file, *args, workers: int | None = None, **kwargs):
        return loader(file, *args, workers=small_sample_workers() if workers is None else workers, **kwargs)
    return wrapped


@single_open
def load_mc(file: str, cuts=None, max_events: int | None = None,
            preprocess_fn=preprocess_mcbnb, define_signal_fn=define_signal, pidfeat: bool | None = None, **kwargs):
    """Load a BNB nu + cosmics ``*_savepfp`` frame. See :func:`cafpybara.core.io.load_mc`.

    Adds ``weights_mc`` = 1 (no ``_wgt`` frames yet), which
    :func:`~cafpybara.core.funcs.get_total_cov` needs; hnlpi0 sets the same
    column in its notebook.

    ``pidfeat``: attach the hit-level PID features and BDT scores from the frame's ``pidfeat`` table to every PFP before the
    collapse, so each track group has ``(g, 'pidfeat', ...)`` and ``(g, 'bdt', ...)``; ``None`` = when the table is present, ``True`` = required, ``False`` = skip.
    """
    preprocess_fn = _with_pid(preprocess_fn, file, pidfeat)
    df, pot, ngen = _load(file, preprocess_fn, define_signal_fn, cuts, max_events, **kwargs)
    df[WEIGHT_COL] = 1.0
    return df, pot, ngen


@_small_sample
@single_open
def load_mchnl(file: str, cuts=None, max_events: int | None = None,
               preprocess_fn=preprocess_mchnl, define_signal_fn=define_signal_hnl, pidfeat: bool | None = None, **kwargs):
    """Load a MeVPrtl HNL ``*_savepfp`` frame. See :func:`cafpybara.core.io.load_mevprtl`.

    Returns ``(df, pot, info)``: ``pot`` is the MeVPrtl generator POT
    (``histpotdf``), to be used with ``weights_mc``; ``info`` is
    ``{'simU', 'hnlM'}``. ``pidfeat``: as in :func:`load_mc`.
    """
    preprocess_fn = _with_pid(preprocess_fn, file, pidfeat)
    if max_events is None:
        df, pot, info = _core_load_mevprtl(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn,
                                           define_signal_fn=define_signal_fn, mevprtl_key=MEVPRTL_KEY,
                                           cuts=cuts, **kwargs)
        return df, pot, info
    last_kept = []
    df, pot, info = _core_load_mevprtl(file, rec_key=REC_KEY,
                                       preprocess_fn=_first_events(preprocess_fn, max_events, last_kept),
                                       define_signal_fn=define_signal_fn, mevprtl_key=MEVPRTL_KEY,
                                       cuts=cuts, **kwargs)
    return df, pot * _kept_fraction(file, max_events, last_kept), info


@_small_sample
@single_open
def load_data(file: str, onbeam: bool = True, cuts=None, preprocess_fn=None, spill_quality: bool = True,
              pidfeat: bool | None = None, **kwargs):
    """Load a data ``*_savepfp`` frame (``hnl_data_savepfp``): on-beam BNB or off-beam+light.

    ``preprocess_fn`` defaults to :func:`~.preprocess.preprocess_databnb` (on-beam)
    or :func:`~.preprocess.preprocess_dataoff`. Returns ``(df, pot, ngates)``: on-beam
    POT and BNB gates, or (0, off-beam gates). Off-beam rows carry
    ``signal = signal_dict['offbeam']``. See :func:`cafpybara.core.io.load_data`.
    ``pidfeat``: as in :func:`load_mc`.
    """
    if preprocess_fn is None:
        preprocess_fn = preprocess_databnb if onbeam else preprocess_dataoff
    preprocess_fn = _with_pid(preprocess_fn, file, pidfeat)
    if not spill_quality:
        df, pot, ngates = _core_load_data(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn, onbeam=onbeam,
                                          cuts=cuts, offbeam_signal_value=signal_dict["offbeam"], **kwargs)
        if onbeam:
            print("spill_quality=False: POT and gates are NOT corrected for bad spills or dropped run periods")
        return df, pot, ngates
    df, pot, ngates = _core_load_data(file, rec_key=REC_KEY, preprocess_fn=preprocess_fn, onbeam=onbeam,
                                      cuts=None, offbeam_signal_value=signal_dict["offbeam"], **kwargs)
    df, pot, ngates = _apply_spill_quality(file, df, pot, ngates, onbeam)
    return (select(df, cuts=cuts) if cuts is not None else df), pot, ngates


# ---------------------------------------------------------------------------
# CCCOH-enriched BNB sample (cccohpion): normalised to the BNB MC by generated counts, not by POT
# ---------------------------------------------------------------------------

def count_gen_cccoh(file: str) -> int:
    """Generated CC coherent neutrinos (``genie_mode == 3``) with the truth vertex in the FV, from the ``mcnu`` table of ``file``.

    ``mcnu`` is the generator-level neutrino table: it is not cut by the cafpyana preselection (events with no preselected slice
    are in it). The same truth definition as the ``CCCOH`` category of :func:`~..selection.analysis.define_signal`. In the BNB MC the
    TPC generator filter keeps every neutrino with a vertex in the TPC, so the FV count is complete even though the frames hold only
    ~27% of the generated events (the dirt filter drops the rest).
    """
    nu = load_dfs(file, ['mcnu'], n_max_concat=get_n_split(file))['mcnu']
    pos = nu['position']
    ok = in_fv(pos['x'], pos['y'], pos['z']).to_numpy() & (nu['iscc'].to_numpy(float).ravel() == 1) & (nu['genie_mode'].to_numpy(float).ravel() == 3)
    return int(ok.sum())


@_small_sample
@single_open
def load_cccoh_enriched(file: str, **kwargs):
    """Load the CCCOH-enriched BNB frame (same layout as :func:`load_mc`) and keep only its CCCOH-in-FV slices.

    The other slices (cosmics, neutrino vertices outside the FV) are not representative: this sample generates only CC coherent
    neutrinos in and around the TPC. Returns ``(df, n_gen)`` with ``n_gen = count_gen_cccoh(file)``; its POT is not used (it is not
    trusted): the caller weights it by ``n_gen`` against the BNB MC (see the CCCOH section of ``hnl_mupi_mc_data_hnl.ipynb``).
    The frame must hold each event once (the 2026-12-05 frame has the second copy of subrun 359 removed, see config).
    """
    df, _, _ = load_mc(file, **kwargs)
    return df[df['signal'].to_numpy().ravel() == signal_dict['CCCOH']], count_gen_cccoh(file)
