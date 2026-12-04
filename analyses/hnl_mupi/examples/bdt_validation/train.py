#!/usr/bin/env python
"""Train the HNL mu-pi BDT for one mass: frames -> training table -> model.

Two steps, so the slow one runs once and the fast one can run anywhere:

  table   load the HNL and BNB MC frames (per-mass thresholds), apply analysis.bdt_preselection,
          attach the PID tables (config.PIDFEAT_FILES), assign the mu/pi pair (pid.assign_mupi),
          keep the BDT features + weight/signal/sample, write table_m<M>.h5 (a few MB).
          Needs the full frames: run on the hub/EAF or a GPVM.
  train   read that table, train with bdt.train_bdt, save model + history + scores
          to --out as bdt_m<M>_*.pkl. CPU only, minutes; runs on the hub, EAF or a grid node.
  all     both.

No off-beam data in the training (see bdt/bdt.py). Examples:

  env/bin/python analyses/hnl_mupi/examples/bdt_validation/train.py all --mass 365 --test --out /tmp/bdt_test
  env/bin/python analyses/hnl_mupi/examples/bdt_validation/train.py table --mass 365 --stream --out $OUT
  env/bin/python analyses/hnl_mupi/examples/bdt_validation/train.py train --mass 365 --out $OUT [--hyper-search]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
APP = HERE.parents[5]                       # /exp/sbnd/app/users/sdas1 (parent of cafpybara/)
for p in (str(APP), str(APP / "cafpyana")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("CAFPYANA_PATH", str(APP / "cafpyana"))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

DEFAULT_OUT = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/bdt"


def load_sample(ana, config, kind: str, path: str, thr: dict, cuts: list, url, stream: bool, pidfeat_key: str | None):
    """Load one sample with the per-mass thresholds and the pre-BDT cuts, attach its PID tables, assign the mu/pi pair.

    ``kind``: 'bnb' | 'hnl' | 'data' | 'off'. Returns ``(df, pot, extra)`` as the loader does.
    """
    from functools import partial as _p
    if kind == "bnb":
        df, pot, extra = ana.load_mc(url(path), cuts=cuts, preprocess_fn=_p(ana.preprocess_mcbnb, thresholds=thr))
    elif kind == "hnl":
        df, pot, extra = ana.load_mchnl(url(path), cuts=cuts, preprocess_fn=_p(ana.preprocess_mchnl, thresholds=thr))
    elif kind == "data":
        df, pot, extra = ana.load_data(url(path), onbeam=True, cuts=cuts, preprocess_fn=_p(ana.preprocess_databnb, thresholds=thr))
    else:
        df, pot, extra = ana.load_data(url(path), onbeam=False, cuts=cuts, preprocess_fn=_p(ana.preprocess_dataoff, thresholds=thr))
    if pidfeat_key is not None and len(df) and not ana.has_pidfeat(url(path)):   # frames of 26 Nov 2026 on carry their own pidfeat (attached by the loader)
        df = ana.attach_pidfeat_tables(df, config.PIDFEAT_FILES[pidfeat_key], base_file=url(path) if kind == "hnl" else None,
                                       stream=stream)
    return ana.assign_mupi(df), pot, extra


def make_table(mass: int, out: Path, test: bool, stream: bool, hnl_cosmics: bool, pidfeat: bool) -> Path:
    import cafpybara.analyses.hnl_mupi as ana
    from cafpybara.analyses.hnl_mupi import config
    from cafpybara.analyses.hnl_mupi.bdt import bdt

    t0 = time.time()
    thr = ana.read_thresholds(ana.THRESHOLD_FILE.with_name(f"thresholds_m{mass}.txt"))
    cuts = ana.bdt_preselection()
    paths = config.sample_paths(masses=(mass,), test=test)
    url = ana.xrootd_url if stream else (lambda p: p)
    if stream:
        ana.ensure_token(min_hours=0.5)
    bnb, pot_bnb, _ = load_sample(ana, config, "bnb", paths["bnb"], thr, cuts, url, stream, "bnb" if pidfeat else None)
    hnl, pot_hnl, info = load_sample(ana, config, "hnl", paths[f"hnl{mass}"], thr, cuts, url, stream,
                                     f"hnl{mass}" if pidfeat else None)
    stage = "bdt_preselection"
    print(f"loaded in {time.time() - t0:.0f} s: BNB {len(bnb)} slices (POT {pot_bnb:.3e}), "
          f"HNL m{mass} {len(hnl)} slices (POT {pot_hnl:.3e}), after {[c.name for c in cuts]}")
    sig, bkg = bdt.training_sample(hnl, bnb, pot_hnl, pot_bnb, bdt.FEATURES_MUPI, hnl_cosmics=hnl_cosmics)

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"table_m{mass}.h5"
    if path.exists():
        raise SystemExit(f"{path} exists; use a new --out")
    with pd.HDFStore(path, mode="w") as st:
        st.put("signal", sig)
        st.put("background", bkg)
    meta = {"mass": mass, "stage": stage, "cuts": [c.name for c in cuts], "thresholds": thr, "test": test, "pidfeat": pidfeat,
            "pot_bnb": pot_bnb, "pot_hnl": pot_hnl, "simU": info.get("simU"), "hnl_cosmics": hnl_cosmics,
            "n_signal": len(sig), "n_background": len(bkg), "files": {k: str(v) for k, v in paths.items()},
            "features": {"|".join(k): v for k, v in bdt.FEATURES_MUPI.items()}}
    (out / f"table_m{mass}.json").write_text(json.dumps(meta, indent=1))
    print(f"table → {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def train(mass: int, out: Path, hyper_search: bool, hyper_n_iter: int, xgb_params: dict | None) -> None:
    from cafpybara.analyses.hnl_mupi.bdt import bdt

    path = out / f"table_m{mass}.h5"
    with pd.HDFStore(path, mode="r") as st:
        sig, bkg = st["signal"], st["background"]
    tag = f"bdt_m{mass}"
    if (out / f"{tag}_model.pkl").exists():
        raise SystemExit(f"{out / (tag + '_model.pkl')} exists; use a new --out")
    t0 = time.time()
    bdt.train_bdt(sig, bkg, bdt.FEATURES_MUPI, hnl_label=f"HNL m{mass}", show_plots=False,
                  hyper_search=hyper_search, hyper_n_iter=hyper_n_iter, xgb_params=xgb_params,
                  save_model=True, save_dir=str(out), save_tag=tag)
    print(f"trained in {time.time() - t0:.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["table", "train", "all"])
    ap.add_argument("--mass", type=int, required=True, choices=[300, 365])
    ap.add_argument("--out", type=Path, default=None, help=f"output folder (default {DEFAULT_OUT}/<date>_m<mass>)")
    ap.add_argument("--no-pidfeat", action="store_true", help="skip the PID tables (every pair falls back to length + MCS)")
    ap.add_argument("--test", action="store_true", help="the small test frames (layout check, numbers not physical)")
    ap.add_argument("--stream", action="store_true", help="read the frames over xrootd (hub, grid)")
    ap.add_argument("--no-hnl-cosmics", action="store_true", help="leave the HNL-sample cosmic slices out of the background")
    ap.add_argument("--hyper-search", action="store_true")
    ap.add_argument("--hyper-n-iter", type=int, default=30)
    ap.add_argument("--xgb-params", type=json.loads, default=None, help='JSON, e.g. \'{"max_depth": 6}\'')
    a = ap.parse_args(argv)
    out = a.out or Path(DEFAULT_OUT) / f"{time.strftime('%Y%m%d')}_m{a.mass}"
    if a.step in ("table", "all"):
        make_table(a.mass, out, a.test, a.stream, not a.no_hnl_cosmics, not a.no_pidfeat)
    if a.step in ("train", "all"):
        train(a.mass, out, a.hyper_search, a.hyper_n_iter, a.xgb_params)


if __name__ == "__main__":
    main()
