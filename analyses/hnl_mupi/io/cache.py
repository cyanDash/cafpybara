"""Pickle cache of the cosmic-rejected slices, so notebooks that only change later cuts need not reload the frames.

The cache freezes everything made at load time (timing calibration, signal labels, PFP features, POT scalars). It is read back only
if the ``meta`` dict matches exactly and the input files still have the sizes they had when it was written; ``meta`` should carry a
version number to bump when the load-time code changes.
"""
from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

from ....core.io import xrootd_url

__all__ = ['save_cache', 'load_cache', 'swap_hnl_cache']


def _size(path: str):
    """Size of ``path`` in bytes: local, else over xrootd (a host without /pnfs; needs a dCache token); None if neither works."""
    try:
        return os.path.getsize(path)
    except OSError:
        pass
    try:
        from fsspec.core import url_to_fs
        fs, p = url_to_fs(xrootd_url(path))
        return int(fs.size(p))
    except Exception:
        return None


def swap_hnl_cache(main: dict, old: int, hnl: dict) -> dict:
    """The payload of the main cut cache (backgrounds + HNL mass ``old``) with that HNL mass replaced by the per-mass payload ``hnl``
    (``examples/cut_inspection/build_hnl_cache.py``). The background entries are the same objects."""
    new = hnl["mass"]
    gone = {f"{p}{old}" for p in ("hnl", "hnlc", "hnlo")}
    out = dict(main)
    for k in ("BASE", "FEAT", "TRK"):
        out[k] = {s: v for s, v in main[k].items() if s != f"hnl{old}"} | {f"hnl{new}": hnl[k]}
    out["YIELDS"] = {st: {s: v for s, v in y.items() if s not in gone} | hnl["YIELDS"][st] for st, y in main["YIELDS"].items()}
    for k in ("SURV", "ROWS"):
        out[k] = {n: v for n, v in main[k].items() if n != f"hnl_m{old}"} | {f"hnl_m{new}": hnl[k]}
    for k in ("HNL_INFO", "POT_HNL", "HDR"):
        out[k] = {new: hnl[k]}
    return out


def save_cache(path, meta: dict, payload: dict, inputs: dict | None = None) -> int:
    """Write ``payload`` with its ``meta`` stamp (temporary file, then rename). ``inputs``: ``{name: path}`` of the
    frames read, whose sizes are recorded. Returns the size of the cache in bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump({"meta": meta, "written": time.strftime("%Y-%m-%d %H:%M %Z"),
                     "sizes": {k: _size(p) for k, p in (inputs or {}).items()}, "payload": payload}, f, protocol=5)
    os.replace(tmp, path)
    return path.stat().st_size


def load_cache(path, meta: dict, inputs: dict | None = None) -> dict:
    """The payload of ``path``; ``ValueError`` if it was written with another ``meta`` or an input file has changed size.
    A size that cannot be read now is reported and not checked."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    bad = [k for k in sorted(set(meta) | set(d["meta"])) if d["meta"].get(k) != meta.get(k)]
    if bad:
        raise ValueError(f"{path} (written {d['written']}) does not match this run in {bad}: "
                         f"cache {[d['meta'].get(k) for k in bad]}, now {[meta.get(k) for k in bad]}. Rebuild it (REBUILD_CACHE = True).")
    now = {k: _size(p) for k, p in (inputs or {}).items()}
    old = d.get("sizes", {})
    changed = [k for k in now if now[k] is not None and old.get(k) is not None and now[k] != old[k]]
    if changed:
        raise ValueError(f"{path}: input file(s) {changed} changed size since the cache was written. Rebuild it (REBUILD_CACHE = True).")
    unchecked = [k for k in now if now[k] is None or old.get(k) is None]
    print(f"cache {path} (written {d['written']}); input sizes checked: {len(now) - len(unchecked)}/{len(now)}"
          + (f", NOT checked: {unchecked}" if unchecked else ""))
    return d["payload"]
