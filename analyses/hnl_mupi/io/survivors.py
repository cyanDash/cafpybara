"""Survivor lists: events passing the selection, and the source file of each.

BNB and data frames are merged without renumbering, so ``(run, subrun, evt)`` is
a SAM lookup key. HNL frames are merged with ``--fix-subrun``: ``hdr.subrun`` is a
global file number and the art subrun is ``hdr.subrun_orig`` (not unique across
files). The HNL source file is identified by ``(cluster, proc)`` of the job that
ran CAFMaker, unique per file (``hdr.cluster``/``hdr.proc`` in the df and in the
flatcaf). ``__ntuple`` is not a line number of the URL list, so
``hnl/helper_functions/build_hnl_file_table.py`` reads the header of every flatcaf
once, right after the merge, and :func:`hnl_file_table` loads that table.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ['survivor_table', 'survivor_flags', 'hnl_file_table', 'attach_hnl_files']


def survivor_table(df: pd.DataFrame, label: str, hdr: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per selected slice: ``__ntuple``, ``entry``, run, subrun, evt and ``sample`` = ``label``.

    ``df`` is a selected slice frame (from ``ana.select``); the loaders merge run/subrun/evt into it.
    For HNL pass ``hdr`` (``ana.load_dfs(file, ['hdr'])['hdr']``): adds ``subrun_orig`` (the art subrun),
    ``cluster`` and ``proc``, joined on ``(__ntuple, entry)``, which :func:`attach_hnl_files` needs.
    """
    i = df.index
    t = pd.DataFrame({'__ntuple': i.get_level_values(0), 'entry': i.get_level_values(1)})
    for c in ('run', 'subrun', 'evt'):
        t[c] = df[(c,) + ('',) * 5].to_numpy().ravel() if (c,) + ('',) * 5 in df.columns else df[c].to_numpy().ravel()
    if hdr is not None:
        h = hdr[['subrun_orig', 'cluster', 'proc']]
        t = t.join(h, on=['__ntuple', 'entry'])
    t['sample'] = label
    return t


def survivor_flags(df: pd.DataFrame, label: str, cuts, hdr: pd.DataFrame | None = None) -> pd.DataFrame:
    """:func:`survivor_table` of **every** slice of ``df`` (the preselection), plus ``slice``, ``signal`` and one 0/1 column per cut.

    The cut columns are cumulative, in the order of ``cuts``: 1 = the slice survived every cut up to and including that one, so the last
    cut column is the final selection and the cut that removed a slice is the first column with 0. ``contained`` (``n_uncontained == 0``,
    the split, not a cut) is added when the frame has it. ``hdr``: as in :func:`survivor_table` (HNL).
    """
    from ....core.selection import select
    if not df.index.is_unique:
        raise ValueError('the slice index of df is not unique; cannot map the cut survivors back to rows')
    t = survivor_table(df, label, hdr)
    t.insert(2, 'slice', df.index.get_level_values(2).to_numpy())
    t['signal'] = df['signal'].to_numpy().ravel() if 'signal' in df.columns.get_level_values(0) else -1   # data: no truth category
    st = select(df, cuts=cuts, savedict=True, check_preprocessed=False)
    for c in cuts:
        t[c.name] = df.index.isin(st[c.name].index).astype(int)
    if ('n_uncontained', '', '', '', '', '') in df.columns:
        t['contained'] = (df[('n_uncontained', '', '', '', '', '')].to_numpy(float).ravel() == 0).astype(int)
    return t


BUILDER = '/exp/sbnd/app/users/sdas1/hnl/helper_functions/build_hnl_file_table.py'


def hnl_file_table(url_list: str, cache: str) -> pd.DataFrame:
    """Load the table made by ``build_hnl_file_table.py``; never builds it. Raises if it is missing or holds files
    that are not in ``url_list`` (another sample); warns if listed files are not in it (not checked where
    ``url_list`` cannot be read, e.g. a host without /pnfs)."""
    p = Path(cache)
    if not p.exists():
        raise FileNotFoundError(f'no file table {p}; build it: python {BUILDER} {url_list} {p} --frame <merged .df>')
    t = pd.read_csv(p).dropna().astype({'cluster': 'int64', 'proc': 'int64'})
    lst = Path(url_list)
    if lst.exists():
        urls = set(lst.read_text().split())
        if set(t.url) - urls:
            raise ValueError(f'{p} holds {len(set(t.url) - urls)} files that are not in {lst}: it belongs to another list')
        if urls - set(t.url):
            print(f'WARNING: {len(urls - set(t.url))} files of {lst} are not in {p}; rerun the builder to add them')
    else:
        print(f'WARNING: {lst} not readable here; table {p} not checked against it')
    return t


def attach_hnl_files(surv: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the flatcaf ``url`` to HNL survivors by ``(cluster, proc)``. Raises ``FileNotFoundError`` if a survivor's
    file is not in the table, ``ValueError`` if its key belongs to more than one file."""
    key = ['cluster', 'proc']
    used = table.merge(surv[key].drop_duplicates(), on=key)
    dup = used[used.duplicated(key, keep=False)]
    if len(dup):
        raise ValueError(f'(cluster, proc) of {len(dup)} files is not unique:\n{dup.head().to_string(index=False)}')
    out = surv.merge(used, on=key, how='left')
    lost = out.loc[out.url.isna(), key].drop_duplicates()
    if len(lost):
        raise FileNotFoundError(f'file not found for {len(lost)} (cluster, proc) of the survivors:\n'
                                f'{lost.head().to_string(index=False)}')
    return out
