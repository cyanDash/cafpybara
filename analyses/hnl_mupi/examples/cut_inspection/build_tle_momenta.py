#!/usr/bin/env python
"""TLE momenta of the two longest tracks of the cached slices, for ``reco_t`` / ``reco_pt`` in the cut inspection notebook.

    python build_tle_momenta.py [--mass 365] [--workers 32]

No PID BDT: every long1 / long2 track with stored TLE hits is run (both hypotheses; the notebook uses long1 = muon, long2 = pion).
Slices run: those with 2 good tracks, both contained and 2 MIP tracks, at the notebook's thresholds. TLE hits exist only for tracks with
a recalo chi2 (hits in the last 26 cm inside the calorimetry volume); the others keep the range / MCS momentum.
Output: ``<cache dir>/tle_<sample>.pkl`` = ``{(__ntuple, entry, slc, pfp, pdg): P [GeV/c]}``. Reads only the ``tlehit`` tables.
"""
import argparse
import json
import pickle
import sys

import build_hnl_cache as b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mass", type=int, default=365)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    C = b.cells()
    ns = {"__name__": "cut_inspection"}
    exec(C["setup"].replace("MASSES = (365,)  ", f"MASSES = ({a.mass},)  "), ns)
    assert ns["FROM_CACHE"], "no cut inspection cache for this mass"
    exec(C["load"], ns)
    code = ["".join(x["source"]) for x in json.loads(b.NOTEBOOK.read_text())["cells"] if x["cell_type"] == "code"]
    for src in code:      # thresholds of cuts 4-6
        if src.startswith("# === Cut ") and int(src.split()[3].rstrip(":")) in (4, 5, 6):
            exec(src.split("plot_cut(")[0].replace('V_GOOD = count_var("n_good")', "").replace('V_UNC = count_var("n_uncontained")', "")
                 .replace('V_MIP = count_var("n_mip")', ""), ns)
    ana, np = ns["ana"], ns["np"]
    from cafpybara.analyses.hnl_mupi.pid import tle_attach, tle_energy
    ana.ensure_token(min_hours=0.5)
    out_dir = ns["CACHE_FILE"].parent
    build = out_dir / "tle_build"
    tle_energy.build(build, python=sys.executable)
    hnl = f"hnl{a.mass}"
    for s in ("data", "off", "coh", hnl, "bnb"):
        out = out_dir / f"tle_{s}.pkl"
        if out.exists():
            print(f"[{s}] {out} exists, skipped", flush=True)
            continue
        cnt = ana.pfp_counts(ns["FEAT"][s], **{k: v for k, v in ns["THR"].items() if k in ana.PFP_CUTS}).reindex(ns["BASE"][s].index)
        df = ns["BASE"][s][((cnt.n_good == ns["N_GOOD"]) & (cnt.n_uncontained == 0) & (cnt.n_mip >= ns["N_MIP_MIN"])).to_numpy()]
        try:
            hits = tle_attach.load_tlehit(ana.xrootd_url(ns["PATHS"][s]))
            tracks = tle_attach.tle_tracks(df, hits, scored_only=False)
            del hits
        except ValueError as e:      # the off-beam frame's tlehit table lost its index levels in the merge: hits cannot be matched to tracks
            if s != "off":
                raise
            print(f"[{s}] tlehit table unusable ({e}); no TLE for this sample", flush=True)
            tracks = []
        print(f"[{s}] {len(df)} slices, {len(tracks) // 2} tracks with hits of {2 * len(df)}", flush=True)
        res = tle_energy.tle_momentum(tracks, build_dir=build, workers=a.workers, use_data=s in ("data", "off")) if tracks else {}
        got = tle_attach.attach_tle(df[[c for c in df.columns if c[0] in ("long1", "long2") and c[1] == "tindex"]].copy(), res)
        ok = tuple(got[(g, "tle", f"p_{h}", "", "", "")].notna().to_numpy() for g, h in (("long1", "muon"), ("long2", "pion")))
        late = df.index.get_level_values(0) >= 50000      # second half of the 100k BNB frame
        print(f"[{s}] TLE value: long1 {ok[0].mean():.3f}, long2 {ok[1].mean():.3f}, both {(ok[0] & ok[1]).mean():.3f}"
              + (f" | both, by BNB half: {(ok[0] & ok[1])[~late].mean():.3f} / {(ok[0] & ok[1])[late].mean():.3f}" if s == "bnb" else ""), flush=True)
        pickle.dump(res, open(out, "wb"))
    print("ALL TLE DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
