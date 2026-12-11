"""Mu/pi and proton PID BDTs (Luis Pelegrina's cc1pi models, see ``models/README.md``) for the hnl_mupi frames.

The hit-level inputs come from the cafpyana ``hnl_pidfeat`` config (``make_pidfeatdf``): one row per track-like PFP of the preselected
slices. :func:`attach_pidfeat` joins them to the ``long1``/``long2`` tracks of a loaded slice frame on the event keys, the slice index
and the PFP index (never on ``__ntuple``: the frames are merges of several jobs), and :func:`add_bdt_scores` adds the BDT scores.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from functools import partial

import numpy as np
import pandas as pd

from ....core.io import load_dfs, get_n_split, open_store
from ....core.parallel import map_row_blocks

__all__ = ['has_pidfeat', 'attach_pidfeat_file', 'attach_pidfeat_tables', 'pidfeat_source', 'MODEL_DIR', 'MODELS', 'MUPI_INPUTS', 'PROTON_INPUTS', 'load_model', 'bdt_score', 'load_pidfeat', 'attach_pidfeat', 'add_bdt_scores', 'pfp_pid_table', 'attach_pfp_pid', 'update_proton_scores']

MODEL_DIR = Path(__file__).with_name("models")
MODELS = {"mupi": "bdtg_model_muon_pion_recalo.pkl",
          "mupi_gen1": "bdtg_model_muon_pion_gen1_recalo.pkl",
          "proton": "bdtg_model_proton_recalo.pkl"}
# input names (columns of the attached ``pidfeat`` group), in the order the models were trained with
MUPI_INPUTS = ["chi2_muon", "chi2_proton", "chi2_exp_pol", "scatter_angle_ratio", "max_daughter_hits"]
PROTON_INPUTS = ["chi2_muon", "chi2_proton", "chi2_exp_pol", "frac50"]
_FEATURES = ["chi2_muon", "chi2_proton", "chi2_exp_pol", "frac50", "scatter_angle_ratio", "max_daughter_hits", "nhit"]
_FEAT_COLS = {"chi2_muon": ("pfp", "trk", "chi2pid", "best", "chi2_muon", ""), "chi2_proton": ("pfp", "trk", "chi2pid", "best", "chi2_proton", ""),
              "chi2_exp_pol": ("pfp", "trk", "chi2_exp_pol", "", "", ""), "frac50": ("pfp", "trk", "frac50", "", "", ""),
              "scatter_angle_ratio": ("pfp", "scatter_angle_ratio", "", "", "", ""), "max_daughter_hits": ("pfp", "max_daughter_hits", "", "", "", ""),
              "nhit": ("pfp", "nhit", "", "", "", "")}
_KEY = ["slc", "pfp"]


def load_model(name: str):
    """The pickled sklearn pipeline of ``MODELS[name]``."""
    with open(MODEL_DIR / MODELS[name], "rb") as f:
        return pickle.load(f)


def bdt_score(X: pd.DataFrame, model, default: float = -999.0) -> np.ndarray:
    """Raw ``decision_function`` of ``model`` on the rows of ``X`` (columns in the training order); ``default`` where an input is NaN or negative
    (the ``add_bdt_score`` rule of Luis's make_cc1pidf)."""
    v = X.to_numpy(float)
    ok = np.isfinite(v).all(axis=1) & (v >= 0).all(axis=1)
    out = np.full(len(X), default)
    if ok.any():
        out[ok] = model.decision_function(v[ok])
    return out


def load_pidfeat(file: str, keys=("run", "subrun", "evt")):
    """Feature frame of a ``hnl_pidfeat`` .df, flat: ``keys``, ``slc``, ``pfp`` and the feature columns, one row per track-like PFP."""
    t = load_dfs(file, ["pidfeat", "hdr"])
    f, h = t["pidfeat"], t["hdr"]
    out = pd.DataFrame({"__ntuple": f.index.get_level_values(0), "entry": f.index.get_level_values(1),
                        "slc": f.index.get_level_values(2), "pfp": f.index.get_level_values(3)})
    for n in _FEATURES:
        out[n] = f[_FEAT_COLS[n]].to_numpy(float)
    hk = h[list(keys)].reset_index()
    out = out.merge(hk[["__ntuple", "entry", *keys]], on=["__ntuple", "entry"], how="left", validate="many_to_one")
    dup = out.duplicated([*keys, *_KEY]).sum()
    assert dup == 0, f"{dup} duplicated ({', '.join(keys)}, slice, pfp) rows: the keys do not identify a PFP"
    return out.drop(columns=["__ntuple", "entry"])


def attach_pidfeat(df: pd.DataFrame, feat: pd.DataFrame, keys=("run", "subrun", "evt"), base_hdr: pd.DataFrame | None = None,
                   groups=("long1", "long2")) -> pd.DataFrame:
    """Add ``(g, 'pidfeat', <name>)`` columns for each track group ``g`` of the slice frame ``df`` (adds nothing for tracks without a feature row).

    ``keys``: the event keys present in ``feat``. BNB and data: ``run, subrun, evt`` are columns of ``df``. HNL: the keys are not in ``df``
    (``--fix-subrun``): pass ``base_hdr`` = ``load_dfs(file, ['hdr'])['hdr']`` of the frame and ``keys=('cluster', 'proc', 'evt')``.
    Prints the fraction of the tracks that found their features.
    """
    ev = df.index.droplevel(list(range(2, df.index.nlevels)))
    if base_hdr is None:
        kv = {k: df[(k, "", "", "", "", "")].to_numpy().ravel() for k in keys}
    else:
        h = base_hdr[list(keys)].reindex(ev)
        kv = {k: h[k].to_numpy() for k in keys}
    slc = df.index.get_level_values(2).to_numpy()
    fk = feat.set_index([*keys, *_KEY])
    for g in groups:
        tid = df[(g, "tindex", "", "", "", "")].to_numpy(float)
        ok = np.isfinite(tid)
        q = pd.MultiIndex.from_arrays([*[np.asarray(kv[k])[ok].astype(feat[k].dtype) for k in keys], slc[ok], tid[ok].astype(int)])
        vals = fk[_FEATURES].reindex(q)
        for n in _FEATURES:
            col = np.full(len(df), np.nan)
            col[ok] = vals[n].to_numpy()
            df[(g, "pidfeat", n, "", "", "")] = col
        found = np.isfinite(df[(g, "pidfeat", "nhit", "", "", "")].to_numpy())
        print(f"pidfeat {g}: {found[ok].sum()}/{ok.sum()} tracks found their features ({100 * found[ok].mean():.1f}%)")
    return df


def add_bdt_scores(df: pd.DataFrame, groups=("long1", "long2"), models=("mupi", "mupi_gen1", "proton")) -> pd.DataFrame:
    """Add ``(g, 'bdt', <model>)``: the raw BDT score of each track (muon-like / MIP-like high), -999 where an input is missing."""
    for name in models:
        m = load_model(name)
        names = PROTON_INPUTS if name == "proton" else MUPI_INPUTS
        for g in groups:
            X = pd.DataFrame({n: df[(g, "pidfeat", n, "", "", "")].to_numpy(float) for n in names})
            df[(g, "bdt", name, "", "", "")] = bdt_score(X, m)
    return df


def has_pidfeat(file: str) -> bool:
    """True if the ``.df`` carries the ``pidfeat`` table (frames made with the ``*_savepfp`` configs that include ``make_pidfeatdf``)."""
    from ....core.io import open_store
    with open_store(file) as store:
        return any(k.lstrip("/").startswith("pidfeat") for k in store.keys())


def _pfp_col(group: str, name: str) -> tuple:
    return ("pfp", group, name, "", "", "")


def _score_rows(feat: pd.DataFrame, models: dict) -> pd.DataFrame:
    return pd.DataFrame({_pfp_col("bdt", name): bdt_score(feat[PROTON_INPUTS if name == "proton" else MUPI_INPUTS], m)
                         for name, m in models.items()}, index=feat.index)


def pfp_pid_table(file: str, models=("mupi", "mupi_gen1", "proton"), workers: int | None = None) -> pd.DataFrame:
    """The ``pidfeat`` table of ``file`` with its BDT scores, one row per track-like PFP, indexed
    ``(__ntuple, entry, slc, pfp)`` like the PFP rows of the same file's ``rec`` table.

    Columns ``('pfp', 'pidfeat', <feature>)`` and ``('pfp', 'bdt', <model>)``. The scoring runs in ``workers``
    processes (``None``: the loader's setting, see :mod:`cafpybara.core.parallel`).
    """
    t = load_dfs(file, ["pidfeat"], n_max_concat=get_n_split(file))["pidfeat"]
    ix = pd.MultiIndex.from_arrays([t.index.get_level_values(i) for i in range(4)])
    assert ix.is_unique, f"{file}: the pidfeat index does not identify a PFP"
    feat = pd.DataFrame({n: t[_FEAT_COLS[n]].to_numpy(float) for n in _FEATURES}, index=ix)
    loaded = {name: load_model(name) for name in models}          # before the fork: the workers inherit them
    scores = map_row_blocks(partial(_score_rows, models=loaded), feat, workers)
    feat.columns = pd.MultiIndex.from_tuples([_pfp_col("pidfeat", n) for n in _FEATURES])
    return pd.concat([feat, scores], axis=1)


def attach_pfp_pid(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the columns of :func:`pfp_pid_table` to the PFP-level frame ``df`` of the same file, in place
    (NaN on PFPs without a row, i.e. not track-like).

    Done before the PFP -> slice collapse, so every track group picked from the PFP rows (``long1``, ``long2_mip``,
    ...) carries them as ``(g, 'pidfeat', <feature>)`` and ``(g, 'bdt', <model>)``.
    """
    ix = pd.MultiIndex.from_arrays([df.index.get_level_values(i) for i in range(4)])
    pos = table.index.get_indexer(ix)
    found = pos >= 0
    for col in table.columns:
        values = np.full(len(df), np.nan)
        values[found] = table[col].to_numpy()[pos[found]]
        df[col] = values
    print(f"pidfeat: {int(found.sum())} PFP rows of {len(df)} have features ({len(table)} in the table)")
    return df


def update_proton_scores(index: pd.MultiIndex, path: str, source, cache) -> pd.Series:
    """Proton BDT score (high = muon/pion-like; -999 = no score) of the PFP rows ``index`` = ``(__ntuple, entry, slc, pfp)``
    of the frame ``path``, kept in the pickle ``cache``.

    ``source()`` gives what to open for ``path`` (itself or its URL); it is called, and the frame read, only when the
    cache is of another frame or lacks rows.
    """
    cache = Path(cache)
    old = pd.read_pickle(cache) if cache.exists() else None
    if old is not None and old["path"] == str(path) and index.isin(old["score"].index).all():
        print(f"proton BDT {cache.name}: {len(index)} PFPs cached")
        return old["score"].reindex(index)
    file = source()
    with open_store(file):
        table = pfp_pid_table(file, models=("proton",))
    score = table[_pfp_col("bdt", "proton")].reindex(index).fillna(-999.0)      # not in the table (not track-like there): no score
    print(f"proton BDT {cache.name}: {len(index)} PFPs scored, {int((score == -999.0).sum())} without a score")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    pd.to_pickle({"path": str(path), "score": score}, tmp)
    tmp.replace(cache)
    return score


def attach_pidfeat_file(df: pd.DataFrame, file: str, groups=("long1", "long2")) -> pd.DataFrame:
    """Attach the ``pidfeat`` table of ``file`` to the slice frame ``df`` loaded from the same file, then add the BDT scores.

    Event keys: ``run, subrun, evt`` when ``df`` carries them (BNB, data), else ``cluster, proc, evt`` through the frame's ``hdr``
    (HNL frames merged with ``--fix-subrun``). Same-file tables always share the key convention, so this is the default path of
    the loaders (``pidfeat=None``); frames made before the stage existed use :func:`load_pidfeat` + :func:`attach_pidfeat` by hand.
    """
    if ("run", "", "", "", "", "") in df.columns:
        keys, base_hdr = ("run", "subrun", "evt"), None
    else:
        keys, base_hdr = ("cluster", "proc", "evt"), load_dfs(file, ["hdr"])["hdr"]
    df = attach_pidfeat(df, load_pidfeat(file, keys=keys), keys=keys, base_hdr=base_hdr, groups=groups)
    return add_bdt_scores(df, groups=groups)


def pidfeat_source(path: str, stream: bool = False) -> str:
    """``path`` as the loaders should open it: a ``root://`` URL when ``stream`` and the file lives in dCache (``/pnfs/sbnd``,
    e.g. through ``~/persistent``); local data-area files stay as they are (the hub reads ``/exp``)."""
    import os
    from ....core.io import xrootd_url
    if stream and os.path.realpath(path).startswith("/pnfs/sbnd/"):
        return xrootd_url(path)
    return path


def attach_pidfeat_tables(df: pd.DataFrame, tables, base_file: str | None = None, stream: bool = False, groups=None) -> pd.DataFrame:
    """Attach separately stored ``pidfeat`` tables (a list of ``hnl_pidfeat`` .df paths, concatenated) to the slice frame ``df``, then add the BDT scores.

    Event keys: ``run, subrun, evt`` (columns of ``df``; BNB, data) when ``base_file`` is None; for the HNL frames (merged with ``--fix-subrun``,
    where ``run``/``subrun`` do not identify an event) pass ``base_file``, the frame ``df`` was loaded from: ``cluster, proc, evt`` come from its ``hdr``. ``stream``: open dCache
    files over xrootd (:func:`pidfeat_source`). Tracks the tables do not cover keep NaN features and a -999 BDT score; the covered
    fraction is printed by :func:`attach_pidfeat`.
    """
    if groups is None:          # every track group the frame has
        groups = tuple(g for g in ("long1", "long2", "long1_mip", "long2_mip") if (g, "tindex", "", "", "", "") in df.columns)
    if base_file is None:
        keys, base_hdr = ("run", "subrun", "evt"), None
    else:
        keys, base_hdr = ("cluster", "proc", "evt"), load_dfs(pidfeat_source(base_file, stream), ["hdr"])["hdr"]
    feats = []
    for t in tables:
        f = load_pidfeat(pidfeat_source(t, stream), keys=keys)
        for k in keys:
            f[k] = f[k].astype("int64")
        feats.append(f)
    feat = pd.concat(feats, ignore_index=True)
    assert not feat.duplicated([*keys, *_KEY]).any(), "a PFP is in two of the pidfeat tables"
    df = attach_pidfeat(df, feat, keys=keys, base_hdr=base_hdr, groups=groups)
    return add_bdt_scores(df, groups=groups)
