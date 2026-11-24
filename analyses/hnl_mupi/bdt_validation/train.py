#!/usr/bin/env python
"""Train the HNL mu-pi BDT for one mass: frames -> training table -> model.

Two steps, so the slow one runs once and the fast one can run anywhere:

  table   load the HNL and BNB MC frames (per-mass thresholds), apply the cuts up to
          --stage, keep the BDT features + weight/signal/sample, write table_m<M>.h5
          (a few tens of MB). Needs the full frames: run on the hub/EAF or a GPVM.
  train   read that table, train with bdt.train_bdt, save model + history + scores
          to --out as bdt_m<M>_*.pkl. CPU only, minutes; runs on the hub, EAF or a grid node.
  all     both.

No off-beam data in the training (see selection/bdt.py). Examples:

  env/bin/python analyses/hnl_mupi/bdt_validation/train.py all --mass 365 --test --out /tmp/bdt_test
  env/bin/python analyses/hnl_mupi/bdt_validation/train.py table --mass 365 --stream --out $OUT
  env/bin/python analyses/hnl_mupi/bdt_validation/train.py train --mass 365 --out $OUT [--hyper-search]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve()
APP = HERE.parents[4]                       # /exp/sbnd/app/users/sdas1 (parent of cafpybara/)
for p in (str(APP), str(APP / "cafpyana")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("CAFPYANA_PATH", str(APP / "cafpyana"))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

DEFAULT_OUT = "/exp/sbnd/data/users/sdas1/hnl/mu_pi/bdt"
DEFAULT_STAGE = "trk_quality"


def stage_cuts(ana, thresholds: dict, stage: str) -> list:
    """The analysis cuts in order (DEFAULT_CUTS, then the track cuts without containment) up to and including ``stage``."""
    cuts = [c for c in ana.DEFAULT_CUTS + ana.track_cuts(thresholds["open_angle_max"], containment_last=True)
            if c.name != "contained"]
    names = [c.name for c in cuts]
    if stage == "preselection":
        return []
    if stage not in names:
        raise SystemExit(f"--stage {stage!r} not in {['preselection'] + names}")
    return cuts[:names.index(stage) + 1]


def make_table(mass: int, out: Path, stage: str, test: bool, stream: bool, hnl_cosmics: bool) -> Path:
    import cafpybara.analyses.hnl_mupi as ana
    from cafpybara.analyses.hnl_mupi import config
    from cafpybara.analyses.hnl_mupi.selection import bdt

    t0 = time.time()
    thr = ana.read_thresholds(ana.THRESHOLD_FILE.with_name(f"thresholds_m{mass}.txt"))
    cuts = stage_cuts(ana, thr, stage)
    paths = config.sample_paths(masses=(mass,), test=test)
    url = ana.xrootd_url if stream else (lambda p: p)
    if stream:
        ana.ensure_token(min_hours=0.5)
    bnb, pot_bnb, _ = ana.load_mc(url(paths["bnb"]), cuts=cuts or None,
                                  preprocess_fn=partial(ana.preprocess_mcbnb, thresholds=thr))
    hnl, pot_hnl, info = ana.load_mchnl(url(paths[f"hnl{mass}"]), cuts=cuts or None,
                                        preprocess_fn=partial(ana.preprocess_mchnl, thresholds=thr))
    print(f"loaded in {time.time() - t0:.0f} s: BNB {len(bnb)} slices (POT {pot_bnb:.3e}), "
          f"HNL m{mass} {len(hnl)} slices (POT {pot_hnl:.3e}), stage {stage}")
    sig, bkg = bdt.training_sample(hnl, bnb, pot_hnl, pot_bnb, bdt.FEATURES_MUPI, hnl_cosmics=hnl_cosmics)

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"table_m{mass}.h5"
    if path.exists():
        raise SystemExit(f"{path} exists; use a new --out")
    with pd.HDFStore(path, mode="w") as st:
        st.put("signal", sig)
        st.put("background", bkg)
    meta = {"mass": mass, "stage": stage, "cuts": [c.name for c in cuts], "thresholds": thr, "test": test,
            "pot_bnb": pot_bnb, "pot_hnl": pot_hnl, "simU": info.get("simU"), "hnl_cosmics": hnl_cosmics,
            "n_signal": len(sig), "n_background": len(bkg), "files": {k: str(v) for k, v in paths.items()},
            "features": {"|".join(k): v for k, v in bdt.FEATURES_MUPI.items()}}
    (out / f"table_m{mass}.json").write_text(json.dumps(meta, indent=1))
    print(f"table → {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def train(mass: int, out: Path, hyper_search: bool, hyper_n_iter: int, xgb_params: dict | None) -> None:
    from cafpybara.analyses.hnl_mupi.selection import bdt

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
    ap.add_argument("--stage", default=DEFAULT_STAGE, help="last analysis cut applied before training")
    ap.add_argument("--test", action="store_true", help="the small test frames (layout check, numbers not physical)")
    ap.add_argument("--stream", action="store_true", help="read the frames over xrootd (hub, grid)")
    ap.add_argument("--no-hnl-cosmics", action="store_true", help="leave the HNL-sample cosmic slices out of the background")
    ap.add_argument("--hyper-search", action="store_true")
    ap.add_argument("--hyper-n-iter", type=int, default=30)
    ap.add_argument("--xgb-params", type=json.loads, default=None, help='JSON, e.g. \'{"max_depth": 6}\'')
    a = ap.parse_args(argv)
    out = a.out or Path(DEFAULT_OUT) / f"{time.strftime('%Y%m%d')}_m{a.mass}"
    if a.step in ("table", "all"):
        make_table(a.mass, out, a.stage, a.test, a.stream, not a.no_hnl_cosmics)
    if a.step in ("train", "all"):
        train(a.mass, out, a.hyper_search, a.hyper_n_iter, a.xgb_params)


if __name__ == "__main__":
    main()
