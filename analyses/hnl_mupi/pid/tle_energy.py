"""TLE (track-length extension) momentum of tracks, through Luis's ``Hypfit::GetTLExtensionP`` (see ``tle/README.md``).

The estimator is C++/ROOT: :func:`tle_momentum` builds it once (:func:`build`) and runs it in worker processes of their own
(``tle/tle_worker.py``). Tracks are dicts ``id, pdg, rr, dedx, pitch, best_plane`` with the **recalo** dE/dx (the maps are those of the recalo refit).
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

__all__ = ['TLE_DIR', 'build', 'tle_momentum']

TLE_DIR = Path(__file__).with_name("tle")
# PyROOT of the JupyterHub / GPVM spack stack. The workers get only this on PYTHONPATH: the cvmfs python path of the login environment also
# carries numpy 1.26, which would shadow the numpy of the cafpybara environment (and break reading pickles made with numpy 2).
ROOT_PYTHONPATH = os.environ.get("TLE_ROOT_PYTHONPATH", "/cvmfs/larsoft.opensciencegrid.org/spack-fnal-v1.0.0/opt/spack/linux-x86_64_v2/"
                                 "root-6.28.12-vgs6mjswsg36hl3oarsrsyc2dcua6khe/lib/root")


def _env():
    env = {k: v for k, v in os.environ.items() if k != "JUPYTERHUB_API_TOKEN"}
    env["PYTHONPATH"] = ROOT_PYTHONPATH
    return env


def build(build_dir, python=None):
    """Compile ``Hypfit``/``PhysdEdx`` with ACLiC in ``build_dir`` (a ROOT-only process; deletes older build products there)."""
    r = subprocess.run([python or sys.executable, str(TLE_DIR / "tle_worker.py"), "build", str(build_dir)], capture_output=True, text=True, env=_env())
    assert "BUILD OK" in r.stdout, f"TLE build failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"


def tle_momentum(tracks, build_dir, workers: int = 8, use_data: bool = False, python=None, work_dir=None, log=print):
    """``{id: P [GeV/c]}`` for ``tracks``, split over ``workers`` processes (P = -1: the estimator returned no value)."""
    import tempfile
    work = Path(work_dir or tempfile.mkdtemp(prefix="tle_"))
    work.mkdir(parents=True, exist_ok=True)
    chunks = [tracks[i::workers] for i in range(workers)]
    procs = []
    for k, ch in enumerate(chunks):
        if not ch:
            continue
        pickle.dump(ch, open(work / f"in_{k}.pkl", "wb"))
        cmd = [python or sys.executable, str(TLE_DIR / "tle_worker.py"), "run", str(build_dir), str(work / f"in_{k}.pkl"), str(work / f"out_{k}.pkl")]
        procs.append((k, subprocess.Popen(cmd + (["--data"] if use_data else []), stdout=open(work / f"log_{k}.txt", "w"), stderr=subprocess.STDOUT, env=_env())))
    out = {}
    for k, p in procs:
        assert p.wait() == 0, f"TLE worker {k} failed, see {work / f'log_{k}.txt'}"
        out.update(dict(pickle.load(open(work / f"out_{k}.pkl", "rb"))))
    log(f"TLE: {len(out)} tracks, {sum(1 for v in out.values() if v < 0)} without a value")
    return out
