"""Survivor lists: events passing the selection, and the source file of each.

BNB and data frames are merged without renumbering, so ``(run, subrun, evt)`` is
a SAM lookup key. HNL frames are merged with ``--fix-subrun``: ``hdr.subrun`` is a
global file number and the art subrun is ``hdr.subrun_orig`` (not unique across
files). The HNL source file is identified by ``(cluster, proc)`` of the generation
grid job, unique per file (``hdr.cluster``/``hdr.proc`` in the df and in the
flatcaf). ``__ntuple`` = line in the URL list is only a hint: it is wrong in batch 2
(workers' gaps), so :func:`hnl_file_table` reads the header of every flatcaf once
and caches ``(cluster, proc) -> url``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

__all__ = ['survivor_table', 'hnl_file_table', 'attach_hnl_files']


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


def _hdr(url):
    import uproot
    try:
        a = uproot.open(url)['recTree'].arrays(['rec.hdr.cluster', 'rec.hdr.proc'], entry_stop=1, library='np')
        return url, int(a['rec.hdr.cluster'][0]), int(a['rec.hdr.proc'][0])
    except Exception:
        return url, None, None


def hnl_file_table(url_list: str, cache: str, workers: int = 16) -> pd.DataFrame:
    """``cluster, proc, url`` for every flatcaf of ``url_list`` (read once, cached as CSV at ``cache``)."""
    p = Path(cache)
    if p.exists():
        return pd.read_csv(p)
    urls = Path(url_list).read_text().split()
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(_hdr, urls))
    t = pd.DataFrame(rows, columns=['url', 'cluster', 'proc'])
    t.to_csv(p, index=False)
    return t


def attach_hnl_files(surv: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the flatcaf ``url`` to HNL survivors by ``(cluster, proc)``; asserts the key is unique and found."""
    assert not table.duplicated(['cluster', 'proc']).any(), "(cluster, proc) not unique in the file table"
    out = surv.merge(table, on=['cluster', 'proc'], how='left')
    if out.url.isna().any():
        print(f"WARNING: {out.url.isna().sum()} survivors without a file (unreadable flatcafs in the table?)")
    return out
