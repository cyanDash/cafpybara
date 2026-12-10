#!/usr/bin/env python
"""Per-mass HNL cut caches, with the cosmic-cut plots, yields and survivor tables of the cut inspection notebook up to ``crlongtrkdiry``.

    python build_hnl_cache.py                    # every config.HNL_MASSES without a cache (365 lives in the main cache)
    python build_hnl_cache.py --masses 300 320 --rebuild

The plotting, cut and table code is the notebook's own cells, executed here, so the output is what the notebook would make.

* The main cache (backgrounds + m365) is only read, never written.
* The cosmic-cut plots need the background slices those cuts reject, which the main cache does not hold. They are read from the
  frames once and kept (plot columns only) in ``bkg_plotvars.pkl`` next to the main cache; later runs need only the HNL frames.
* Before a mass is saved, the background yields and survivor flags are compared with the main cache.
* Output: ``<cache dir>/hnl_m<mass>.pkl`` and ``<plot root>/m<mass>/``.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "hnl_mupi_cut_inspection.ipynb"
BKG = ("bnb", "coh", "off", "data")
SLIM = [("signal",), ("run",), ("subrun",), ("evt",), ("slc", "barycenterFM", "score"), ("slc", "barycenterFM", "flashTime_calib"),
        ("slc", "barycenterFM", "flashTime_calib_mod"), ("slc", "nuid", "crlongtrkdiry"),
        ("slc", "correctedOpFlash", "OpFlashT0"), ("slc", "correctedOpFlash", "OpFlashT0Corrected")]


def cells():
    """The notebook's code cells, picked by how they start."""
    code = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]

    def one(start):
        hit = [s for s in code if s.startswith(start)]
        assert len(hit) == 1, f"{len(hit)} notebook cells start with {start!r}"
        return hit[0]

    setup = [s for s in code if "TEST_MODE = " in s]
    assert len(setup) == 1
    return dict(setup=setup[0], load=one("SCALARS = ("), helpers=one("SIG = ana.signal_dict"),
                cuts=[one(f"# === Cut {i}:") for i in (1, 2, 3)], summary=one("stages = [s for s in ORDER"), survivors=one("# Survivor tables"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masses", type=int, nargs="*")
    ap.add_argument("--rebuild", action="store_true", help="remake existing hnl_m<mass>.pkl (never the main cache)")
    ap.add_argument("--test", action="store_true", help="the small test frames")
    ap.add_argument("--cache-dir", help="default: the notebook's cache folder")
    ap.add_argument("--plot-root", help="default: the notebook's plots/cut_inspection[_test]")
    a = ap.parse_args()
    C = cells()
    ns = {"__name__": "cut_inspection"}
    setup = C["setup"].replace("TEST_MODE = False ", f"TEST_MODE = {a.test} ", 1)
    assert f"TEST_MODE = {a.test} " in setup
    # the setup cell is run for the main cache's mass; PLOT_DIR and FROM_CACHE are set per mass below
    setup = setup.replace('PLOT_DIR.mkdir(parents=True, exist_ok=True)\n', '', 1).split("HNL_CACHE_FILE = ")[0] + setup[setup.index("THR = dict(ana.PFP_CUTS)"):]
    exec(setup, ns)
    ana, config, np, pd = ns["ana"], ns["config"], ns["np"], ns["pd"]
    cache_dir = Path(a.cache_dir) if a.cache_dir else ns["CACHE_FILE"].parent
    plot_root = Path(a.plot_root) if a.plot_root else ns["PLOT_DIR"].parent
    main_file, bkg_file = cache_dir / "cosmic_rejected.pkl", cache_dir / "bkg_plotvars.pkl"
    cache_mass = ns["CACHE_MASS"]
    masses = a.masses if a.masses else [m for m in config.HNL_MASSES if m != cache_mass]
    todo = [m for m in masses if a.rebuild or not (cache_dir / f"hnl_m{m}.pkl").exists()]
    print("masses to build:", todo, "| already cached:", [m for m in masses if m not in todo], flush=True)
    if not todo:
        return

    url = (lambda p: p)
    if ns["STREAM"]:
        ana.ensure_token(min_hours=0.5)
        url = ana.xrootd_url
    main_c = ana.load_cache(main_file, ns["CACHE_META"], inputs=ns["CACHE_META"]["paths"])

    # 1. everything that is streamed, first (the hub token is short-lived)
    hnl = {}
    for m in todo:
        path = config.sample_paths((m,), test=a.test)[f"hnl{m}"]
        df, pot, info = ana.load_mchnl(url(path), preprocess_fn=ana.preprocess_mchnl_pfp, max_events=ns["MAX_EVENTS"], pidfeat=False)
        feat = ana.pfp_features(df)
        hnl[m] = dict(path=path, pot=pot, info=info, feat=feat, trk=ana.candidate_tracks(df, feat), base=ana.collapse_pfp(df),
                      hdr=ana.load_dfs(url(path), ["hdr"])["hdr"])
        del df
        print(f"loaded m{m}: {len(hnl[m]['base'])} slices", flush=True)

    bkg_paths = {k: ns["CACHE_META"]["paths"][k] for k in BKG}
    bkg_meta = dict(version=ns["CACHE_VERSION"], test=a.test, max_events=ns["MAX_EVENTS"], pidfeat=ns["USE_PIDFEAT"], paths=bkg_paths)
    if bkg_file.exists():
        bkg = ana.load_cache(bkg_file, bkg_meta, inputs=bkg_paths)
    else:
        print("reading the background frames once for the plot columns", flush=True)
        ns.update(MASSES=(), FROM_CACHE=False)
        exec(C["load"], ns)
        bkg = {}
        for k in BKG:
            df = ns["BASE"][k]
            cols = [col for col in df.columns if any(col[:len(p)] == p and not any(col[len(p):]) for p in SLIM)]
            bkg[k] = df[cols].copy()
        for k in ("POT_BNB", "POT_DATA", "NGATES_ON", "NGATES_OFF", "N_COH_BNB", "N_COH_ENR"):
            assert np.isclose(ns[k], main_c[k], rtol=1e-12), f"{k}: frames {ns[k]}, main cache {main_c[k]}"
        size = ana.save_cache(bkg_file, bkg_meta, bkg, inputs=bkg_paths)
        print(f"wrote {bkg_file}: {size / 1e6:.1f} MB", flush=True)

    # 2. per mass: the notebook's own cells
    weights = C["load"][C["load"].index("\nW = POT_DATA / POT_BNB") + 1:]
    for m in todo:
        h = hnl[m]
        plot_dir = plot_root / f"m{m}"
        plot_dir.mkdir(parents=True, exist_ok=True)
        ns.update(MASSES=(m,), PLOT_DIR=plot_dir, FROM_CACHE=False, THR=dict(ana.PFP_CUTS),
                  BASE={**bkg, f"hnl{m}": h["base"]}, FEAT={f"hnl{m}": h["feat"]}, TRK={f"hnl{m}": h["trk"]},
                  POT_HNL={m: h["pot"]}, HNL_INFO={m: h["info"]}, HDR={m: h["hdr"]},
                  HNL_SCALE={m: ana.HNL_DISPLAY_SCALE.get(m, 1)}, HNL_SCALE_PHASE={m: 1},
                  **{k: main_c[k] for k in ("POT_BNB", "POT_DATA", "NGATES_ON", "NGATES_OFF", "N_COH_BNB", "N_COH_ENR")})
        print(f"===== m{m}", flush=True)
        exec(weights, ns)
        exec(C["helpers"], ns)
        for cut in C["cuts"]:
            exec(cut, ns)
        stages = ["preselection", *ns["CACHED_STAGES"]]
        for st in stages:
            for s in BKG:
                new, old = (ns["_wsum"](st, s), int(ns["PASS"][st][s].sum())), main_c["YIELDS"][st][s]
                assert np.isclose(new[0], old[0], rtol=1e-9) and new[1] == old[1], f"background {s} at {st}: {new} here, {old} in the main cache"
        tables = ns["survivor_tables"](list(ns["CACHED_STAGES"]))
        for n in ("bnb", "off", "data", "cccoh_enriched"):
            pd.testing.assert_frame_equal(tables[n], main_c["SURV"][n], check_dtype=False)
        print("background yields and survivor tables match the main cache")
        exec(C["summary"], ns)
        exec(C["survivors"], ns)

        keep = np.logical_or.reduce([ns["PASS"]["crlongtrkdiry"][f"{p}{m}"] for p in ("hnl", "hnlc", "hnlo")])
        base = h["base"][keep]
        feat = h["feat"][h["feat"].index.droplevel(ana.PFP_LEVEL).isin(base.index)]
        assert feat.index.droplevel(ana.PFP_LEVEL).nunique() == len(base)
        trk = h["trk"][h["trk"].index.droplevel(ana.PFP_LEVEL).isin(base.index)]
        payload = dict(mass=m, BASE=base, FEAT=feat, TRK=trk,
                       YIELDS={st: {f"{p}{m}": (ns["_wsum"](st, f"{p}{m}"), int(ns["PASS"][st][f"{p}{m}"].sum())) for p in ("hnl", "hnlc", "hnlo")} for st in stages},
                       SURV=tables[f"hnl_m{m}"], ROWS=np.flatnonzero(keep), HNL_INFO=h["info"], POT_HNL=h["pot"], HDR=h["hdr"])
        meta = dict(version=ns["CACHE_VERSION"], cuts=ns["CACHE_META"]["cuts"], test=a.test, mass=m, max_events=ns["MAX_EVENTS"],
                    pidfeat=ns["USE_PIDFEAT"], path=h["path"])
        out = cache_dir / f"hnl_m{m}.pkl"
        size = ana.save_cache(out, meta, payload, inputs={f"hnl{m}": h["path"]})
        print(f"wrote {out}: {size / 1e6:.1f} MB, {len(base)} slices; plots and tables in {plot_dir}", flush=True)
    print("ALL MASSES BUILT")


if __name__ == "__main__":
    sys.exit(main())
