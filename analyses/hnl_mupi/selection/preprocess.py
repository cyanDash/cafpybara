"""HNL mu-pi preprocessing: PFParticle -> slice collapse plus flash-timing fixes.

cafpyana's ``*_savepfp`` frames hold one row per PFParticle, indexed by
``(__ntuple, entry, rec.slc..index, rec.slc.reco.pfp..index)``. Every core
tool (``select``, ``merge_hdr``, ``plot_var``) expects one row per slice, so
:func:`collapse_pfp` reduces the frame to one row per
``(__ntuple, entry, rec.slc..index)`` with:

* the ``slc`` columns (identical on every PFP row of a slice),
* ``n_trk``: number of track-like PFPs in the slice,
* the per-slice PFP selection counts of :func:`pfp_selection` (``n_good``,
  ``n_mip``, ``n_shw``, ``mip_open_angle``, ``n_uncontained``, ``n_cathode``, ``n_cathode_trk``,
  ``n_michel``), cut on in ``analysis.TRACK_CUTS``,
* ``long1``/``long2``: the longest and second-longest track-like PFP, as
  column groups with the same sub-columns as ``pfp`` (``('long1', 'trk',
  'len', ...)``). NaN when the slice has fewer tracks. Ranked by length only;
  this is not a muon/pion assignment.
* ``reco_t``, ``reco_pt``: reconstructed |t| [GeV^2] and pair transverse momentum [GeV] of the two longest tracks (:func:`add_reco_t`),
  with ``long1``/``long2`` ``trk_contained`` and ``p_reco`` alongside.

Track-like = ``trackScore > TRACK_SCORE`` with a fitted track (``trk.len > 0``
and valid start/end), the same definition as the selection notebook.

Timing follows hnlpi0: the generator-specific BCFM flash-time bugfix is
applied in place to ``slc.barycenterFM.flashTime``, then
:func:`~cafpybara.core.preprocess.fix_timing_calibration` adds
``flashTime_calib`` and the bunch phase ``flashTime_calib_mod``. The -999
sentinel is set to NaN first, so the bugfix offset can't turn it into a
plausible-looking value.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from ....core import timing_calibration as tc
from ....core.parallel import map_event_blocks
from ....core.preprocess import (
    preprocess_mc, preprocess_data, fix_timing_calibration, fix_databnb_timing_calibration,
    _skip_if_applied, _mark_applied,
)

__all__ = [
    'TRACK_SCORE', 'SLICE_LEVELS', 'PFP_LEVEL', 'PFP_CUTS', 'in_high_yz', 'pfp_col', 'track_like',
    'pfp_features', 'pfp_flags', 'candidate_tracks', 'add_mip_pair', 'pfp_counts', 'pfp_selection', 'collapse_pfp', 'add_reco_t',
    'fix_bfm_flashtime_mcbnb', 'fix_bfm_flashtime_mchnl',
    'MCHNL_PDS_CABLE_LENGTH_US', 'MCHNL_PERIOD_CALIB', 'MCHNL_OFFSET_CALIB',
    'preprocess_mcbnb', 'preprocess_mchnl', 'preprocess_mcbnb_pfp', 'preprocess_mchnl_pfp',
    'preprocess_databnb', 'preprocess_dataoff', 'preprocess_databnb_pfp', 'preprocess_dataoff_pfp',
]

TRACK_SCORE = 0.51            # same track-like threshold as makedf (make_hnldf)
SLICE_LEVELS = [0, 1, 2]      # (__ntuple, entry, rec.slc..index)
# The PFP level (rec.slc.reco.pfp..index) is dropped by position, not as the
# last level: detvar frames carry an extra trailing ``file_idx`` level
# (core/detvar/store.py).
PFP_LEVEL = 3
_FT = ('slc', 'barycenterFM', 'flashTime', '', '', '')

# MeVPrtl (HNL) sample timing, ported from core.timing_calibration
# (bugfix_mchnl_bfm_flashtime, mchnl_*_calib), which hnlpi0 still uses.
# The MeVPrtl generator's BCFM flash time is late by the PDS cable length;
# after that fix the HNL sample takes the BNB MC calibration.
MCHNL_PDS_CABLE_LENGTH_US = 0.135
MCHNL_PERIOD_CALIB = tc.mcbnb_period_calib
MCHNL_OFFSET_CALIB = tc.mcbnb_offset_calib


def pfp_col(path: str, depth: int = 6) -> tuple:
    """``'pfp.trk.len'`` -> ``('pfp', 'trk', 'len', '', '', '')``."""
    p = path.split('.')
    return tuple(p + [''] * (depth - len(p)))


def track_like(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of track-like PFP rows."""
    return ((df.pfp.trackScore > TRACK_SCORE) & (df.pfp.trk.len > 0)
            & (df.pfp.trk.start.x != -999) & (df.pfp.trk.end.x != -999))


# Thresholds of the PFP-level selection (all reco-level; energies in GeV, lengths
# in cm). Every PFP of the slice is tested, so these are applied here, before
# the collapse to one row per slice. Tune by passing overrides to
# :func:`pfp_selection` through a ``functools.partial`` preprocess function.
PFP_CUTS = dict(
    trk_score=0.5,          # track-like: trackScore > this
    min_len=10.0,           # good track: length > this
    max_dist_vtx=15.0,      # good track: start-to-reco-vertex distance < this
    mip_min_len=10.0,       # MIP track: length > this ...
    mip_chi2mu_max=20.0,    # ... chi2_mu (per point, collection plane) < this ...
    mip_chi2p_min=85.0,     # ... and chi2_p > this
    shw_score=0.5,          # primary shower: 0 < trackScore < this ...
    shw_min_energy=0.055,   # ... and energy > this (lower-energy ones may be Michels)
    shw_max_dist_vtx=50.0,  # ... and start-to-reco-vertex distance < this
    contain_margin=2.0,     # contained: start and end this far inside the TPC
    michel_score=0.6,       # Michel-like: a MIP track with trackScore < this ...
    michel_max_len=25.0,    # ... MIP track shorter than this [cm], with no daughters
                              # ... and no daughter PFPs
)
_TPC = dict(x=(-200.0, 200.0), y=(-200.0, 200.0), z=(0.0, 500.0))
_M_PION = 0.13957
_M_MUON = 0.105658
# High y-z region (E-field distortions), East TPC only (x < 0): z > 250 cm and y > 100 cm. The West TPC (x > 0) has no such region.
# The complement of ``makedf.util.InFV(det="SBND_nohighyz")`` inside the FV box of ``InFV(det="SBND")`` (checked in the tests).
HIGHYZ_Z_MIN, HIGHYZ_Y_MIN = 250.0, 100.0


def in_high_yz(pos) -> np.ndarray:
    """Boolean array: ``pos`` (columns x, y, z) lies in the high y-z region (East TPC, x < 0)."""
    return ((pos.x < 0) & (pos.z > HIGHYZ_Z_MIN) & (pos.y > HIGHYZ_Y_MIN)).to_numpy()


def _edge_dist(pos):
    """Distance [cm] from ``pos`` to the nearest TPC face (negative outside)."""
    return np.minimum.reduce([np.minimum(pos[a] - lo, hi - pos[a]).to_numpy(float)
                              for a, (lo, hi) in _TPC.items()])


def pfp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Threshold-independent per-PFP quantities for :func:`pfp_counts` (reco only).

    Indexed like ``df`` (the PFP-level frame). Computed once, so a threshold
    scan only re-runs the cheap :func:`pfp_counts`. Columns: ``nu_d`` (daughter
    of the neutrino PFP), ``ts`` (trackScore), ``valid`` (fitted track), ``len``,
    ``dist`` (track start to reco vertex), ``chi2mu``/``chi2p`` (plane 2, per
    point, NaN if ``pid_ndof <= 0``), ``shw_e`` (shower energy, GeV), ``edge``
    (smallest distance of the track start/end to a TPC face), ``highyz`` (start or end
    in the high y-z region), ``cathode``
    (start and end on opposite sides of x = 0), ``vis`` (visible energy: shower
    energy if there is one, else range KE under the pion hypothesis),
    ``nchild`` (daughter PFPs) and ``dx``/``dy``/``dz`` (track direction).
    """
    p = df.pfp
    st, en = p.trk.start, p.trk.end
    pid = p.trk.chi2pid.I2
    ok = (pid.pid_ndof > 0).to_numpy()   # the CAF chi2pid values are already per point
    shw_e = p.shw.bestplane_energy.astype(float)
    ke = np.sqrt(p.trk.rangeP.p_pion.astype(float) ** 2 + _M_PION ** 2) - _M_PION
    lv = [df.index.get_level_values(i) for i in SLICE_LEVELS]
    par = pd.DataFrame({'a': lv[0], 'b': lv[1], 'c': lv[2], 'p': p.parent.to_numpy()})
    nchild = par.groupby(['a', 'b', 'c', 'p']).size().reindex(
        pd.MultiIndex.from_arrays([*lv, p.id.to_numpy()])).fillna(0).to_numpy()
    f = pd.DataFrame({
        'nu_d': ((p.parent_is_primary == 1) & (p.parent != -1)).to_numpy(),
        'ts': p.trackScore.astype(float).to_numpy(),
        'valid': ((p.trk.len > 0) & (st.x != -999) & (en.x != -999)).to_numpy(),
        'len': p.trk.len.astype(float).to_numpy(),
        'dist': np.sqrt(sum((st[a] - df.slc.vertex[a]) ** 2 for a in 'xyz')).to_numpy(float),
        'chi2mu': pid.chi2_muon.astype(float).where(ok).to_numpy(),
        'chi2p': pid.chi2_proton.astype(float).where(ok).to_numpy(),
        'shw_e': shw_e.to_numpy(),
        'edge': np.minimum(_edge_dist(st), _edge_dist(en)),
        'cathode': ((st.x * en.x) < 0).to_numpy(),
        'highyz': in_high_yz(st) | in_high_yz(en),
        'vis': shw_e.where(shw_e > 0, ke).to_numpy(),
        'nchild': nchild,
        'dx': p.trk.dir.x.to_numpy(float), 'dy': p.trk.dir.y.to_numpy(float),
        'dz': p.trk.dir.z.to_numpy(float),
    }, index=df.index)
    return f


def pfp_flags(feat: pd.DataFrame, **over) -> pd.DataFrame:
    """Per-PFP boolean flags behind the counts of :func:`pfp_counts` (same columns, same thresholds), indexed like ``feat``.
    ``flags['n_good']`` marks the good tracks."""
    c = {**PFP_CUTS, **over}
    f = feat
    nu_d, ts = f.nu_d.to_numpy(), f.ts.to_numpy()
    good = nu_d & f.valid.to_numpy() & (ts > c['trk_score']) & (f.len.to_numpy() > c['min_len']) \
        & (f.dist.to_numpy() < c['max_dist_vtx'])
    mip = good & (f.len.to_numpy() > c['mip_min_len']) & (f.chi2mu.to_numpy() < c['mip_chi2mu_max']) \
        & (f.chi2p.to_numpy() > c['mip_chi2p_min'])
    shw = nu_d & (ts > 0) & (ts < c['shw_score']) & (f.shw_e.to_numpy() > c['shw_min_energy']) \
        & (f.dist.to_numpy() < c['shw_max_dist_vtx'])
    uncont = good & (~(f.edge.to_numpy() > c['contain_margin']) | f.highyz.to_numpy())
    cathode = good & f.cathode.to_numpy()
    cathode_trk = nu_d & f.valid.to_numpy() & f.cathode.to_numpy()
    michel = mip & (ts < c['michel_score']) & (f.len.to_numpy() < c['michel_max_len']) \
        & (f.nchild.to_numpy() == 0)

    flags = pd.DataFrame({'n_good': good, 'n_mip': mip, 'n_shw': shw, 'n_uncontained': uncont,
                          'n_cathode': cathode, 'n_cathode_trk': cathode_trk, 'n_michel': michel}, index=f.index)
    return flags


def pfp_counts(feat: pd.DataFrame, **over) -> pd.DataFrame:
    """Per-slice counts from the cuts on every neutrino-daughter PFP, from :func:`pfp_features`.

    Returns a frame indexed like the slice (``PFP_LEVEL`` dropped) with:

    * ``n_good``: daughters of the neutrino with trackScore > ``trk_score``,
      length > ``min_len`` and start within ``max_dist_vtx`` of the reco vertex;
    * ``n_mip``: good tracks with length > ``mip_min_len``, chi2_mu <
      ``mip_chi2mu_max`` and chi2_p > ``mip_chi2p_min`` (plane 2, per point);
    * ``n_shw``: primary showers, 0 < trackScore < ``shw_score`` with energy >
      ``shw_min_energy`` and PFP start within ``shw_max_dist_vtx`` of the reco vertex;
    * ``mip_open_angle`` [deg]: between the two longest MIP tracks (NaN if < 2);
    * ``n_uncontained``: good tracks with an end less than ``contain_margin``
      inside the TPC or in the high y-z region;
    * ``n_cathode``: good tracks crossing the cathode (x = 0);
    * ``n_cathode_trk``: all valid neutrino-daughter tracks crossing the cathode (no quality cut: used by the
      early cathode cut, which needs no good-track thresholds);
    * ``n_michel``: MIP tracks with trackScore < ``michel_score``, length <
      ``michel_max_len`` [cm] and no daughter PFPs (track-length stand-in for
      the calorimetric-energy cut of the cc1pi Michel veto).
    """
    f = feat
    flags = pfp_flags(f, **over)
    mip = flags['n_mip'].to_numpy()
    slc_levels = [i for i in range(f.index.nlevels) if i != PFP_LEVEL]
    out = flags.groupby(level=slc_levels).sum()

    # opening angle between the two longest MIP tracks
    m = f.loc[mip, ['len', 'dx', 'dy', 'dz']].sort_values('len', ascending=False, kind='stable')
    m.index = m.index.droplevel(PFP_LEVEL)
    rank = m.groupby(level=list(range(m.index.nlevels))).cumcount()
    first, second = m[rank == 0], m[rank == 1]
    cosang = (first[['dx', 'dy', 'dz']] * second[['dx', 'dy', 'dz']].reindex(first.index)).sum(axis=1, min_count=3)
    out['mip_open_angle'] = np.degrees(np.arccos(np.clip(cosang, -1, 1))).reindex(out.index)
    return out


def pfp_selection(df: pd.DataFrame, **over) -> pd.DataFrame:
    """:func:`pfp_counts` of :func:`pfp_features` (see those)."""
    return pfp_counts(pfp_features(df), **over)


def _slice_index(idx: pd.MultiIndex) -> pd.MultiIndex:
    """PFP-level index -> slice-level index (drops ``PFP_LEVEL``)."""
    return idx.droplevel(PFP_LEVEL)


def _rank_group(trk: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rename the ``pfp`` columns of a one-row-per-slice track frame to ``name``."""
    out = trk['pfp'].copy()
    out.columns = pd.MultiIndex.from_tuples([(name,) + c for c in out.columns])
    out.index = _slice_index(trk.index)
    return out


def _add_track_derived(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Angle to the beam [deg], start-to-slice-vertex distance [cm] and plane-2
    chi2(mu)/chi2(pi) for a track group."""
    g = df[name]
    df[(name, 'theta_z', '', '', '', '')] = np.degrees(
        np.arccos(np.clip(g.trk.dir.z.astype(float), -1, 1)))
    df[(name, 'dist_vtx', '', '', '', '')] = np.sqrt(sum(
        (g.trk.start[a] - df.slc.vertex[a]) ** 2 for a in 'xyz'))
    pid = g.trk.chi2pid.I2
    df[(name, 'chi2_mu_over_pi_pl2', '', '', '', '')] = pid.chi2_muon / pid.chi2_pion
    for col in [c for c in df.columns if c[0] == name and c[1] == 'bdt']:
        df[col] = df[col].fillna(-999.0)          # no track, or no features: the "no score" value of pid_bdt.bdt_score
    return df


def _track_contained(g: pd.DataFrame, margin: float) -> pd.Series:
    """Per-track containment of a ``long1``/``long2`` group: start and end more than ``margin``
    inside the TPC and neither in the high y-z region (the flag behind ``n_uncontained``).
    NaN when the slice has no such track."""
    st, en = g.trk.start, g.trk.end
    cont = (np.minimum(_edge_dist(st), _edge_dist(en)) > margin) & ~(in_high_yz(st) | in_high_yz(en))
    return pd.Series(cont, index=g.index, dtype=float).where(g.trk.len.notna())


def add_reco_t(df: pd.DataFrame, contain_margin: float = PFP_CUTS['contain_margin'],
               groups: tuple = ('long1', 'long2'), suffix: str = '') -> pd.DataFrame:
    """Reconstructed |t| of the two longest tracks, as for coherent pion production.

    |t| = |sum p_T|^2 + (sum (E - p_z))^2 [GeV^2]: the neutrino along z with
    E_nu = E_mu + E_pi (no nuclear recoil energy). ``long1`` takes the muon mass and
    momentum hypothesis, ``long2`` the pion one, with no swap. Each track's momentum is
    range-based if that track is contained (:func:`_track_contained`) and the forward MCS
    fit otherwise; a missing or non-positive momentum gives NaN. Adds ``reco_t``, ``reco_pt`` (the transverse momentum
    of the mu-pi pair w.r.t. the beam axis z, |sum p_T| [GeV]), ``reco_mass`` (the mu-pi
    invariant mass [GeV], i.e. the HNL mass for signal; same momenta, no swap) and, per
    track group, ``trk_contained`` and ``p_reco`` (the momentum used, GeV).

    ``groups``: the (muon, pion) track groups to use; ``suffix`` is appended to the slice-level column names.
    """
    E = 0.0
    sum_px = sum_py = sum_pz = 0.0
    for g, hyp, m in ((groups[0], 'muon', _M_MUON), (groups[1], 'pion', _M_PION)):
        grp = df[g]
        cont = _track_contained(grp, contain_margin)
        p = grp.trk.rangeP['p_' + hyp].astype(float).where(cont == 1, grp.trk.mcsP['fwdP_' + hyp].astype(float))
        p = p.where(p > 0)
        df[(g, 'trk_contained', '', '', '', '')] = cont.to_numpy()
        df[(g, 'p_reco', '', '', '', '')] = p.to_numpy()
        d = grp.trk.dir
        E = E + np.sqrt(m ** 2 + p ** 2)
        sum_px = sum_px + p * d.x.astype(float)
        sum_py = sum_py + p * d.y.astype(float)
        sum_pz = sum_pz + p * d.z.astype(float)
    df[('reco_t' + suffix, '', '', '', '', '')] = (sum_px ** 2 + sum_py ** 2 + (E - sum_pz) ** 2).to_numpy()
    df[('reco_pt' + suffix, '', '', '', '', '')] = np.sqrt(sum_px ** 2 + sum_py ** 2).to_numpy()
    df[('reco_mass' + suffix, '', '', '', '', '')] = np.sqrt(((E ** 2) - (sum_px ** 2 + sum_py ** 2 + sum_pz ** 2)).clip(lower=0)).to_numpy()
    return df


def _pfp_overrides(thresholds):
    """The :data:`PFP_CUTS` entries of a thresholds dict (other keys, e.g. ``open_angle_max``, ignored)."""
    return {k: v for k, v in (thresholds or {}).items() if k in PFP_CUTS}


def collapse_pfp(df: pd.DataFrame, thresholds: dict | None = None, workers: int | None = None) -> pd.DataFrame:
    """One row per slice, with ``n_trk``, the PFP-selection counts, the ``long1``/``long2`` track groups and the MIP pair
    ``long1_mip``/``long2_mip`` (:func:`add_mip_pair` at the same thresholds; the pair of the mu/pi assignment).

    ``thresholds`` overrides :data:`PFP_CUTS` (see ``thresholds.read_thresholds``).
    ``workers``: processes, on blocks of whole events; same rows in the same order for any value (``None``: the
    loader's setting, see :mod:`cafpybara.core.parallel`).
    """
    name = 'pfp_collapse'
    if _skip_if_applied(df, name):
        return df
    return _mark_applied(map_event_blocks(partial(_collapse_events, thresholds=thresholds), df, workers), name)


def _collapse_events(df: pd.DataFrame, thresholds: dict | None) -> pd.DataFrame:
    """:func:`collapse_pfp` of the whole events in ``df``."""
    trk = df[track_like(df)]
    srt = trk.sort_values(pfp_col('pfp.trk.len'), ascending=False, kind='stable')
    slc_of = _slice_index(srt.index)
    first = ~slc_of.duplicated()
    rest = srt[~first]
    long1 = _rank_group(srt[first], 'long1')
    long2 = _rank_group(rest[~_slice_index(rest.index).duplicated()], 'long2')

    feat = pfp_features(df)
    sel = pfp_counts(feat, **_pfp_overrides(thresholds))
    slc_levels = [i for i in range(df.index.nlevels) if i != PFP_LEVEL]
    slc = df.drop(columns='pfp', level=0).groupby(level=slc_levels).head(1)
    slc.index = _slice_index(slc.index)
    n_trk = trk.groupby(level=slc_levels).size().reindex(slc.index).fillna(0)
    out = pd.concat([slc, long1.reindex(slc.index), long2.reindex(slc.index)], axis=1)
    out[('n_trk', '', '', '', '', '')] = n_trk.to_numpy()
    for k in sel.columns:
        out[(k, '', '', '', '', '')] = sel[k].reindex(out.index).to_numpy()
    for g in ('long1', 'long2'):
        out = _add_track_derived(out, g)
    out = add_reco_t(out, {**PFP_CUTS, **_pfp_overrides(thresholds)}['contain_margin'])
    return add_mip_pair(out, candidate_tracks(df, feat), feat, **_pfp_overrides(thresholds))


def candidate_tracks(df: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """The ``pfp`` columns of every PFP that can be a MIP track under any thresholds (fitted track, daughter of the neutrino PFP):
    what :func:`add_mip_pair` needs after the PFP-level frame ``df`` is gone. ``feat``: :func:`pfp_features` of ``df``."""
    return df.loc[(feat.nu_d & feat.valid).to_numpy(), df.columns.get_level_values(0) == 'pfp']


def add_mip_pair(base: pd.DataFrame, trk: pd.DataFrame, feat: pd.DataFrame, **over) -> pd.DataFrame:
    """``base`` (one row per slice) with the ``long1_mip`` / ``long2_mip`` track groups: the longest and second-longest MIP track
    (the ``n_mip`` flag of :func:`pfp_flags` at the thresholds ``over``), with the same sub-columns as ``long1`` / ``long2``, plus
    ``reco_t_mip``, ``reco_pt_mip`` and ``reco_mass_mip`` (:func:`add_reco_t`; ``long1_mip`` = muon). NaN where the slice has no such track.

    ``trk``: :func:`candidate_tracks`; ``feat``: :func:`pfp_features`, both of the same PFP-level frame. Returns a new frame;
    call it again after changing a good-track or MIP threshold.
    """
    c = {**PFP_CUTS, **over}
    mip = pfp_flags(feat, **c)['n_mip']
    rows = mip.index[mip.to_numpy()]
    rows = rows[_slice_index(rows).isin(base.index)]
    if not rows.isin(trk.index).all():
        raise ValueError('add_mip_pair: MIP tracks missing from trk; trk and feat are not of the same frame')
    srt = trk[trk.index.isin(rows)].sort_values(pfp_col('pfp.trk.len'), ascending=False, kind='stable')   # ties as in pfp_counts
    first = ~_slice_index(srt.index).duplicated()
    rest = srt[~first]
    pair = (('long1_mip', srt[first]), ('long2_mip', rest[~_slice_index(rest.index).duplicated()]))
    old = [k for k in base.columns if k[0] in ('long1_mip', 'long2_mip', 'reco_t_mip', 'reco_pt_mip', 'reco_mass_mip')]
    out = pd.concat([base.drop(columns=old)] + [_rank_group(t, g).reindex(base.index) for g, t in pair], axis=1)
    for g, _ in pair:
        out = _add_track_derived(out, g)
    return add_reco_t(out, c['contain_margin'], groups=('long1_mip', 'long2_mip'), suffix='_mip')


def _nan_flash_sentinel(df: pd.DataFrame) -> pd.DataFrame:
    df[_FT] = df[_FT].astype(float).where(df[_FT] > -998)
    return df


def fix_bfm_flashtime_mcbnb(df: pd.DataFrame) -> pd.DataFrame:
    """BNB-generator BCFM flash-time offset (+0.135 us cable, +2 bunch periods), in place."""
    name = 'bfm_flashtime_mcbnb'
    if _skip_if_applied(df, name):
        return df
    df = tc.bugfix_mcbnb_bfm_flashtime(_nan_flash_sentinel(df))
    return _mark_applied(df, name)


def fix_bfm_flashtime_mchnl(df: pd.DataFrame) -> pd.DataFrame:
    """MeVPrtl-generator BCFM flash-time offset (-0.135 us cable), in place."""
    name = 'bfm_flashtime_mchnl'
    if _skip_if_applied(df, name):
        return df
    df = _nan_flash_sentinel(df)
    df[_FT] = df[_FT] - MCHNL_PDS_CABLE_LENGTH_US
    return _mark_applied(df, name)


def preprocess_mcbnb(df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Collapse to slices, then BNB-generator flash-time fix and timing calibration.

    ``thresholds`` as in :func:`collapse_pfp`; pass it with ``functools.partial``.
    """
    df = collapse_pfp(preprocess_mc(df), thresholds)
    df = fix_bfm_flashtime_mcbnb(df)
    return fix_timing_calibration(df, period=tc.mcbnb_period_calib, t0_offset=tc.mcbnb_offset_calib)


def preprocess_mcbnb_pfp(df: pd.DataFrame) -> pd.DataFrame:
    """As :func:`preprocess_mcbnb` but keeping one row per PFP (no collapse), for threshold tuning."""
    df = fix_bfm_flashtime_mcbnb(preprocess_mc(df))
    return fix_timing_calibration(df, period=tc.mcbnb_period_calib, t0_offset=tc.mcbnb_offset_calib)


def preprocess_mchnl(df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Collapse to slices, then MeVPrtl-generator flash-time fix and timing calibration.

    ``thresholds`` as in :func:`collapse_pfp`; pass it with ``functools.partial``.
    """
    df = collapse_pfp(preprocess_mc(df), thresholds)
    df = fix_bfm_flashtime_mchnl(df)
    return fix_timing_calibration(df, period=MCHNL_PERIOD_CALIB, t0_offset=MCHNL_OFFSET_CALIB)


def preprocess_mchnl_pfp(df: pd.DataFrame) -> pd.DataFrame:
    """As :func:`preprocess_mchnl` but keeping one row per PFP (no collapse), for threshold tuning."""
    df = fix_bfm_flashtime_mchnl(preprocess_mc(df))
    return fix_timing_calibration(df, period=MCHNL_PERIOD_CALIB, t0_offset=MCHNL_OFFSET_CALIB)


def _frame_applied(flag):
    from ..io import config          # imported here: the io package imports this module
    return config.DATA_FRAME_APPLIED_AT_CAF if flag is None else bool(flag)


def preprocess_databnb(df: pd.DataFrame, thresholds: dict | None = None, frame_applied: bool | None = None, odict: dict | None = None) -> pd.DataFrame:
    """On-beam data: collapse to slices, then the per-run-period timing calibration.

    ``frame_applied``: the production already added ``frameApplyAtCaf`` to the flash time; ``None`` = ``config.DATA_FRAME_APPLIED_AT_CAF``.

    :func:`~cafpybara.core.preprocess.fix_databnb_timing_calibration` drops slices
    without RWM timing and the known-bad run periods (as hnlpi0 does). No generator
    flash-time bugfix: that is MC only.
    """
    df = collapse_pfp(preprocess_data(df), thresholds)
    return fix_databnb_timing_calibration(df, _frame_applied(frame_applied), odict)


def preprocess_dataoff(df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Off-beam (+light) data: collapse to slices, then the off-beam timing calibration."""
    df = collapse_pfp(preprocess_data(df), thresholds)
    return fix_timing_calibration(df, period=tc.offbeam_period_calib, t0_offset=tc.offbeam_offset_calib,
                                  ifData=True)


def preprocess_databnb_pfp(df: pd.DataFrame, frame_applied: bool | None = None, odict: dict | None = None) -> pd.DataFrame:
    """As :func:`preprocess_databnb` but keeping one row per PFP (collapse later with :func:`collapse_pfp`)."""
    return fix_databnb_timing_calibration(preprocess_data(df), _frame_applied(frame_applied), odict)


def preprocess_dataoff_pfp(df: pd.DataFrame) -> pd.DataFrame:
    """As :func:`preprocess_dataoff` but keeping one row per PFP (collapse later with :func:`collapse_pfp`)."""
    return fix_timing_calibration(preprocess_data(df), period=tc.offbeam_period_calib,
                                  t0_offset=tc.offbeam_offset_calib, ifData=True)
