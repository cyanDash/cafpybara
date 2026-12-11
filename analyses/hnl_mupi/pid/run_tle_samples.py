"""Run TLE on the scored mu/pi pairs of the hit-level frames and write one cache per frame (``{id: P}`` pickle, see ``tle_attach``).

    python run_tle_samples.py --out <dir> [--stream] [--workers N] [--samples hnl300 hnl365 bnb]

The slices that need TLE are those passing ``bdt_preselection`` with the mass-independent ``selection/thresholds_pretle.txt`` (the cut-inspection
notebook values), so each frame is read once and every mass needs the same tracks. Caches are keyed by ``(__ntuple, entry, slc, pfp, pdg)`` of the frame they were made from: use a cache only with that file.
``--stream``: read the frames over xrootd (hub; needs ``BEARER_TOKEN_FILE``). The 'data' sample is on-beam Run 1 and uses the data dE/dx maps (``use_data=True``).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from functools import partial
from pathlib import Path

APP = Path(__file__).resolve().parents[4]
for p in (str(APP), str(APP / "cafpyana")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("CAFPYANA_PATH", str(APP / "cafpyana"))

DF = "/nashome/s/sdas1/persistent/hnl_mupi/dataframes"
SAMPLES = {   # name: (frame, kind)
    "hnl300": (f"{DF}/hnl_m300_overlay_v10_14_02_10/hnl_mupi_m300_overlay_v10_14_02_10_savepfp.df", "hnl"),
    "hnl365": (f"{DF}/hnl_m365_overlay_v10_14_02_10/hnl_mupi_m365_overlay_v10_14_02_10_savepfp.df", "hnl"),
    "bnb": (f"{DF}/bnb/hnl_mupi_bnb_03_50k_savepfp.df", "bnb"),
    "data": (f"{DF}/data_run1_v10_14_02_10/run1_beam_v10_14_02_10.df", "data"),   # on-beam Run 1: data dE/dx maps (use_data)
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", nargs="+", default=list(SAMPLES), choices=list(SAMPLES))
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--build-dir", type=Path, default=None, help="TLE build dir (default <out>/tle_build)")
    a = ap.parse_args(argv)

    import cafpybara.analyses.hnl_mupi as ana
    from cafpybara.analyses.hnl_mupi.pid import tle_attach, tle_energy
    from cafpybara.analyses.hnl_mupi.pid.mupi_pair import pair_of
    a.out.mkdir(parents=True, exist_ok=True)
    build = a.build_dir or a.out / "tle_build"
    tle_energy.build(build, python=sys.executable)
    url = ana.xrootd_url if a.stream else (lambda p: p)
    if a.stream:
        ana.ensure_token(min_hours=0.5)
    cuts = ana.bdt_preselection()
    thr = ana.read_thresholds(ana.THRESHOLD_FILE.with_name("thresholds_pretle.txt"))
    for name in a.samples:
        path, kind = SAMPLES[name]
        cache = a.out / f"tle_cache_{name}.pkl"
        hits = tle_attach.load_tlehit(url(path))
        print(f"[{name}] {len(hits)} hit rows", flush=True)
        t0 = time.time()
        if kind == "data":
            df, pot, _ = ana.load_data(url(path), onbeam=True, cuts=cuts, preprocess_fn=partial(ana.preprocess_databnb, thresholds=thr), pidfeat=True)
        elif kind == "bnb":
            df, pot, _ = ana.load_mc(url(path), cuts=cuts, preprocess_fn=partial(ana.preprocess_mcbnb, thresholds=thr), pidfeat=True)
        else:
            df, pot, _ = ana.load_mchnl(url(path), cuts=cuts, preprocess_fn=partial(ana.preprocess_mchnl, thresholds=thr), pidfeat=True)
        print(f"[{name}] {len(df)} slices after bdt_preselection (POT {pot:.3e}, {time.time() - t0:.0f} s)", flush=True)
        t0 = time.time()
        tle_attach.run_tle(df, hits, build, cache=cache, workers=a.workers, use_data=(kind == "data"))
        g1, g2 = pair_of(df)
        both = df[(g1, "tle", "p_muon", "", "", "")].notna() | df[(g2, "tle", "p_pion", "", "", "")].notna()
        print(f"[{name}] slices with a TLE value {int(both.sum())}, {time.time() - t0:.0f} s", flush=True)
        del df
        print(f"[{name}] cache {cache}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
