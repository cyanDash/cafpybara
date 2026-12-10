"""Beam-spill quality cut for on-beam data (ported from Luis Pelegrina's cc1pi FilterDataBadSpill).

Needs the ``pot`` (per-spill FOM, THCURR, spill time) and ``trigger`` tables made by the
cafpyana config ``hnl_data_savepfp_spill``. A spill is bad if its FOM is 0, 4 or below
``FOM_MIN`` (0.98), or if it falls in a run whose trigger-time span is under
``MIN_RUN_MIN`` (20) minutes. Events are matched to the last spill that starts at or before
their trigger time (within the same input file; the global spill list is the fallback).
Dropping spills changes the normalisation, so :func:`spill_quality` returns the good-spill
POT and spill count together with the event mask.
"""
import numpy as np
import pandas as pd

FOM_MIN = 0.98
MIN_RUN_MIN = 20.0
PAD_S = 2.0   # a spill precedes its trigger, so pad the run window when assigning spills to short runs


def good_fom(fom, fom_min=FOM_MIN):
    """FOM valid (not 0 or 4) and at least ``fom_min``."""
    fom = np.asarray(fom, float)
    return (fom >= fom_min) & (fom > 0) & (fom != 4)


def match_spills(trigger_s, ntuple, spills):
    """Index into ``spills`` (reset-indexed, with ``__ntuple`` and ``spill_time`` in s) of the spill of each event.

    ``trigger_s`` and ``ntuple`` are per-event arrays. Returns ``(idx, n_fallback)``.
    """
    trigger_s, ntuple = np.asarray(trigger_s, float), np.asarray(ntuple)
    idx = np.empty(len(trigger_s), dtype=int)
    n_fb = 0
    allt = spills['spill_time'].to_numpy()
    order_all = np.argsort(allt, kind='mergesort')
    by = {k: g['spill_time'].sort_values(kind='mergesort') for k, g in spills.groupby('__ntuple')}
    for k in np.unique(ntuple):
        m = ntuple == k
        if k in by:
            t, pos = by[k].to_numpy(), by[k].index.to_numpy()
        else:
            t, pos = allt[order_all], order_all
            n_fb += int(m.sum())
        j = np.clip(np.searchsorted(t, trigger_s[m], side='right') - 1, 0, len(t) - 1)
        idx[m] = pos[j]
    return idx, n_fb


def short_runs(trigger, hdr, min_run_min=MIN_RUN_MIN):
    """``(short run numbers, per-event run Series)``: runs whose trigger-time span is under ``min_run_min`` minutes."""
    run = hdr['run'].reindex(trigger.index)
    t = pd.DataFrame({'run': run.to_numpy(), 't': trigger['global_trigger_time'].astype(float).to_numpy()})
    span = t.groupby('run')['t'].agg(['min', 'max'])
    return [int(r) for r in span.index[(span['max'] - span['min']) / 60e9 < min_run_min]], run


def short_run_windows(trigger, hdr, runs):
    """``[(t_min, t_max)]`` in ns for each run in ``runs``."""
    run = hdr['run'].reindex(trigger.index)
    t = trigger['global_trigger_time'].astype(float)
    return [(float(t[run == r].min()), float(t[run == r].max())) for r in runs]


def spill_quality(trigger, pot, fom_min=FOM_MIN, min_run_min=MIN_RUN_MIN, hdr=None, include=None, exclude=()):
    """Event keep mask and good-spill normalisation.

    Parameters
    ----------
    trigger : DataFrame with ``global_trigger_time`` [ns], indexed (__ntuple, entry).
    pot : per-spill DataFrame (TOR875, FOM, spill_time_sec, spill_time_nsec), indexed (__ntuple, entry, bnbinfo index).
    hdr : optional DataFrame with ``run`` on the trigger index; enables the short-run cut.
    include, exclude : ``[(t_min, t_max)]`` in ns (Unix). Spills outside every ``include`` window (None: no restriction) or inside an
        ``exclude`` window are bad. Used for the run periods the timing calibration drops, so that their POT is not counted.

    Returns ``(keep, info)``: ``keep`` is a boolean Series on ``trigger.index``;
    ``info`` has ``pot_good``, ``n_spills``, ``n_spills_good``, ``n_events``, ``n_events_kept``,
    ``n_fallback``, ``short_runs``.
    """
    sp = pot.reset_index()
    sp['spill_time'] = sp['spill_time_sec'] + sp['spill_time_nsec'] * 1e-9
    sp = sp.reset_index(drop=True)
    good = good_fom(sp['FOM'])
    t_ns = (sp['spill_time'] * 1e9).to_numpy()
    inside = lambda windows: np.logical_or.reduce([(t_ns >= lo) & (t_ns <= hi) for lo, hi in windows] + [np.zeros(len(t_ns), bool)])
    in_period = (np.ones(len(sp), bool) if include is None else inside(include)) & ~inside(exclude)
    good &= in_period

    tr = trigger['global_trigger_time'].astype(float)
    short, run = [], None
    if hdr is not None:
        short, run = short_runs(trigger, hdr, min_run_min)
        for r_lo, r_hi in short_run_windows(trigger, hdr, short):
            good &= ~((sp['spill_time'] * 1e9 >= r_lo - PAD_S * 1e9) & (sp['spill_time'] * 1e9 <= r_hi + PAD_S * 1e9)).to_numpy()

    idx, n_fb = match_spills(tr.to_numpy() * 1e-9, trigger.index.get_level_values('__ntuple'), sp)
    keep = pd.Series(good[idx], index=trigger.index)
    if short:
        keep &= ~pd.Series(run.isin(short).to_numpy(), index=trigger.index)
    return keep, dict(pot_good=float(sp.loc[good, 'TOR875'].sum()), n_spills=len(sp),
                      n_spills_good=int(good.sum()), n_events=len(keep), n_events_kept=int(keep.sum()),
                      n_fallback=n_fb, short_runs=short,
                      pot_out_of_period=float(sp.loc[~in_period, 'TOR875'].sum()))
