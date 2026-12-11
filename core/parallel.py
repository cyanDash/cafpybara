"""Event-parallel work on frames, and how many processes the loaders may use.

The smallest independent unit of a frame is an event, so a per-event step can run on consecutive blocks of whole
events in forked processes. The blocks are joined in input order: the result has the same rows in the same order
as a serial call.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd

__all__ = ['default_workers', 'small_sample_workers', 'current_workers', 'use_workers', 'event_blocks', 'map_event_blocks', 'map_row_blocks']

EAF_WORKERS = 8
SMALL_SAMPLE_WORKERS = 2    # for frames much smaller than BNB, which gain little from more
_workers = None          # set by use_workers
_job = None              # (fn, df), inherited by the forked workers so the input is not pickled


def default_workers() -> int:
    """``CAFPYBARA_WORKERS`` if set; else up to ``EAF_WORKERS`` on JupyterHub/EAF, and 1 (serial) anywhere else."""
    env = os.environ.get('CAFPYBARA_WORKERS')
    if env:
        return int(env)
    if 'JUPYTERHUB_USER' in os.environ:
        return min(EAF_WORKERS, len(os.sched_getaffinity(0)))
    return 1


def small_sample_workers() -> int:
    """``CAFPYBARA_WORKERS`` if set; else :func:`default_workers`, at most ``SMALL_SAMPLE_WORKERS``."""
    if os.environ.get('CAFPYBARA_WORKERS'):
        return default_workers()
    return min(SMALL_SAMPLE_WORKERS, default_workers())


def current_workers() -> int:
    return default_workers() if _workers is None else _workers


@contextmanager
def use_workers(workers: int | None):
    """Use ``workers`` processes inside the block; ``None`` leaves the setting as it is."""
    global _workers
    old = _workers
    if workers is not None:
        _workers = int(workers)
    try:
        yield
    finally:
        _workers = old


def event_blocks(index: pd.MultiIndex, n_blocks: int) -> list[tuple[int, int]]:
    """Up to ``n_blocks`` ``(start, stop)`` row ranges of similar size that never split an event.

    An event is ``(__ntuple, entry)``, plus ``file_idx`` when the index has it (detvar frames).
    Raises ``ValueError`` if the rows of an event are not consecutive.
    """
    n = len(index)
    levels = [0, 1] + [i for i, name in enumerate(index.names) if name == 'file_idx' and i > 1]
    codes = np.stack([np.asarray(index.codes[i]) for i in levels])
    new_event = np.ones(n, bool)
    new_event[1:] = (codes[:, 1:] != codes[:, :-1]).any(axis=0)
    starts = np.flatnonzero(new_event)
    if len(starts) != len(pd.DataFrame(codes.T).drop_duplicates()):
        raise ValueError('event_blocks: the rows of an event are not consecutive')
    targets = np.arange(1, n_blocks) * n / n_blocks
    cuts = starts[np.minimum(np.searchsorted(starts, targets), len(starts) - 1)]
    edges = np.unique(np.concatenate([[0], cuts, [n]]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _run_block(bounds):
    fn, df = _job
    return fn(df.iloc[bounds[0]:bounds[1]])


def _fork_map(fn, df: pd.DataFrame, blocks) -> pd.DataFrame:
    """``fn`` of each ``(start, stop)`` row block of ``df`` in a forked process, joined in block order."""
    global _job
    _job = (fn, df)
    try:
        # an executor, not mp.Pool: a killed worker (out of memory) raises instead of hanging
        with ProcessPoolExecutor(len(blocks), mp_context=mp.get_context('fork')) as pool:
            parts = list(pool.map(_run_block, blocks))       # results in block order
    finally:
        _job = None
    return pd.concat(parts)


def _serial(df: pd.DataFrame, workers: int) -> bool:
    return workers <= 1 or len(df) == 0 or mp.current_process().daemon


def map_event_blocks(fn, df: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """``fn(df)`` computed on blocks of whole events in ``workers`` forked processes, joined in input order.

    ``fn`` must treat every event on its own. ``workers=None``: :func:`current_workers`.
    Serial for ``workers <= 1``, for a single event and inside a daemon process (which cannot have children).
    """
    workers = current_workers() if workers is None else int(workers)
    if _serial(df, workers):
        return fn(df)
    blocks = event_blocks(df.index, workers)
    return fn(df) if len(blocks) == 1 else _fork_map(fn, df, blocks)


def map_row_blocks(fn, df: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """As :func:`map_event_blocks` for an ``fn`` that treats every row on its own: blocks of equal size."""
    workers = current_workers() if workers is None else int(workers)
    if _serial(df, workers) or len(df) < 2:
        return fn(df)
    edges = np.linspace(0, len(df), min(workers, len(df)) + 1).astype(int)
    return _fork_map(fn, df, list(zip(edges[:-1], edges[1:])))
