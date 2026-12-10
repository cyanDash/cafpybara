#!/usr/bin/env python
"""TLE momenta of the two longest MIP tracks (long1_mip, long2_mip) of the cached slices, for ``reco_t`` / ``reco_pt`` in the cut inspection notebook.

    python build_tle_momenta.py [--mass 365] [--workers 32]

No PID BDT: every long1_mip / long2_mip track with stored TLE hits is run (both hypotheses; the notebook uses long1_mip = muon,
long2_mip = pion). Tracks already in ``tle_<sample>.pkl`` are not run again; the new ones are added to it.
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
        old = pickle.load(open(out, "rb")) if out.exists() else {}
        cnt = ana.pfp_counts(ns["FEAT"][s], **{k: v for k, v in ns["THR"].items() if k in ana.PFP_CUTS}).reindex(ns["BASE"][s].index)
        df = ns["BASE"][s][((cnt.n_good == ns["N_GOOD"]) & (cnt.n_uncontained == 0) & (cnt.n_mip >= ns["N_MIP_MIN"])).to_numpy()]
        pair = ("long1_mip", "long2_mip")
        df = ana.add_mip_pair(df, ns["TRK"][s], ns["FEAT"][s], **{k: v for k, v in ns["THR"].items() if k in ana.PFP_CUTS})
        try:
            hits = tle_attach.load_tlehit(ana.xrootd_url(ns["PATHS"][s]))
            tracks = tle_attach.tle_tracks(df, hits, scored_only=False, groups=pair)
            del hits
        except ValueError as e:      # the off-beam frame's tlehit table lost its index levels in the merge: hits cannot be matched to tracks
            if s != "off":
                raise
            print(f"[{s}] tlehit table unusable ({e}); no TLE for this sample", flush=True)
            tracks = []
        n_hits = len(tracks) // 2
        tracks = [t for t in tracks if t["id"] not in old]
        print(f"[{s}] {len(df)} slices, {n_hits} tracks with hits of {2 * len(df)}, {len(tracks) // 2} not yet run", flush=True)
        res = tle_energy.tle_momentum(tracks, build_dir=build, workers=a.workers, use_data=s in ("data", "off")) if tracks else {}
        res = {**old, **res}
        got = tle_attach.attach_tle(df[[c for c in df.columns if c[0] in pair and c[1] == "tindex"]].copy(), res, groups=pair)
        ok = tuple(got[(g, "tle", f"p_{h}", "", "", "")].notna().to_numpy() for g, h in zip(pair, ("muon", "pion")))
        late = df.index.get_level_values(0) >= 50000      # second half of the 100k BNB frame
        print(f"[{s}] TLE value: long1_mip {ok[0].mean():.3f}, long2_mip {ok[1].mean():.3f}, both {(ok[0] & ok[1]).mean():.3f}"
              + (f" | both, by BNB half: {(ok[0] & ok[1])[~late].mean():.3f} / {(ok[0] & ok[1])[late].mean():.3f}" if s == "bnb" else ""), flush=True)
        pickle.dump(res, open(out, "wb"))
    print("ALL TLE DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
