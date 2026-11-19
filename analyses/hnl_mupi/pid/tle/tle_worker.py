"""Build and run the TLE energy estimator (Hypfit/PhysdEdx, see README.md). Run as a script, in a process of its own.

    python tle_worker.py build <build_dir>
    python tle_worker.py run   <build_dir> <tracks.pkl> <out.pkl> [--data]

``ROOT`` is imported before numpy/pandas on purpose (see README.md). ``tracks.pkl``: list of dicts ``id, pdg, rr, dedx, pitch, best_plane``
(arrays, hits sorted by residual range); ``out.pkl``: list of ``(id, P)``, P in GeV/c (-1 when the estimator returns no value).
"""
import os
import shutil
import sys
import time

import ROOT                                  # first: nothing else loaded when ACLiC links the library

SRC = os.path.dirname(os.path.abspath(__file__))
MAX_RR = 500
CLEANING = "all"


def build(build_dir):
    os.makedirs(build_dir, exist_ok=True)
    for f in ("PhysdEdx.cpp", "PhysdEdx.h", "Hypfit.cpp", "Hypfit.h"):
        shutil.copy(os.path.join(SRC, f), build_dir)
    for f in os.listdir(build_dir):          # stale build products record library paths of another process
        if f.endswith(("_cpp.so", "_cpp.d")) or f.endswith(".pcm"):
            os.remove(os.path.join(build_dir, f))
    for name in ("PhysdEdx", "Hypfit"):
        st = ROOT.gSystem.CompileMacro(os.path.join(build_dir, name + ".cpp"), "kOf")
        assert st >= 0, f"ACLiC failed to compile {name}"
        assert ROOT.gSystem.Load(os.path.join(build_dir, name + "_cpp.so")) >= 0, f"cannot load {name}_cpp.so"
    print("BUILD OK", flush=True)


def _load_root_libs():
    """The ROOT libraries the compiled classes link to, found through the directory of the imported ROOT (a fresh process does not have them on the loader path)."""
    libdir = os.path.dirname(os.path.dirname(os.path.abspath(ROOT.__file__)))
    ROOT.gSystem.AddDynamicPath(libdir)
    for lib in ("libCore", "libRIO", "libMathCore", "libMathMore", "libHist", "libGraf", "libGpad", "libTree", "libMatrix", "libGeom", "libThread"):
        ROOT.gSystem.Load(lib)


def run(build_dir, tracks_pkl, out_pkl, use_data):
    _load_root_libs()
    for name in ("PhysdEdx", "Hypfit"):
        assert ROOT.gSystem.Load(os.path.join(build_dir, name + "_cpp.so")) >= 0, f"cannot load {name}_cpp.so (run build first)"
    ROOT.gInterpreter.ProcessLine(f'#include "{os.path.join(build_dir, "Hypfit.h")}"')
    import pickle
    import numpy as np
    h = ROOT.Hypfit()
    tracks = pickle.load(open(tracks_pkl, "rb"))
    maps = {}
    vec = lambda a: ROOT.std.vector("double")(np.ascontiguousarray(a, dtype=np.float64))
    out, t0 = [], time.time()
    for i, t in enumerate(tracks):
        pdg = int(t["pdg"])
        if pdg not in maps:
            maps[pdg] = h.get_conv_function_map(pdg, "shift", MAX_RR, use_data)
        rr, de, pi = (np.asarray(t[k], float) for k in ("rr", "dedx", "pitch"))
        ok = np.isfinite(rr) & np.isfinite(de) & np.isfinite(pi)
        P = -1.0
        if ok.sum() >= 1:
            o = np.argsort(rr[ok])
            P = float(h.GetTLExtensionP(pdg, vec(rr[ok][o]), vec(de[ok][o]), vec(pi[ok][o]), int(t["best_plane"]), CLEANING, maps[pdg]))
        out.append((t["id"], P))
        if i % 25 == 0:
            print(f"{i}/{len(tracks)} tracks, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(out, open(out_pkl, "wb"))
    print("RUN OK", len(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4], "--data" in sys.argv)
