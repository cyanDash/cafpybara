# HNL mu-pi BDT: training and validation

One BDT per HNL mass, HNL-matched slices against the BNB nu + CORSIKA cosmics MC
(plus the HNL sample's own cosmic slices). Off-beam data is never a training input:
it enters only the prediction in the validation. Code: `selection/bdt.py`.

| File | What | Where to run |
|---|---|---|
| `train.py table` | load HNL + BNB frames, cuts up to `--stage`, write `table_m<M>.h5` + `.json` | hub / EAF (needs the full frames) |
| `train.py train` | table -> `bdt_m<M>_{model,feat_dict,history,scores,test_masks}.pkl` | anywhere with the env (CPU, minutes) |
| `bdt_training.ipynb` | loss vs round, overtraining check, ROC, efficiencies, importance, correlations | GPVM or hub (reads only `OUT`) |
| `bdt_validation.ipynb` | yields / purity / Punzi vs cut, off-beam vs MC-cosmic check, blinded data check, cut-based vs BDT, variables after the cut | hub (loads all frames) |

## Run

```bash
cd /exp/sbnd/app/users/sdas1/cafpybara
# layout check on the small test frames (numbers not physical), ~10 s:
env/bin/python analyses/hnl_mupi/bdt_validation/train.py all --mass 365 --test --out /tmp/bdt_test
# full sample: table on the hub (or a GPVM with enough memory; BNB frame is 3.2 GB), then train
env/bin/python analyses/hnl_mupi/bdt_validation/train.py table --mass 365 --stream --out /exp/sbnd/data/users/sdas1/hnl/mu_pi/bdt/<date>_m365
env/bin/python analyses/hnl_mupi/bdt_validation/train.py train --mass 365 --out /exp/sbnd/data/users/sdas1/hnl/mu_pi/bdt/<date>_m365
```

Outputs are write-once: `train.py` refuses an `--out` that already holds a table or model.
Set `OUT` and `MASS` in the first cell of each notebook.

## Grid

Splitting the input across jobs is not a way to train one BDT: each job would see a
fraction of the slices and the models cannot be merged into one. It is also not needed:

* The slow part is loading the frames (`table`), done once. The training table is a few
  tens of MB (features + weight + label), and `train` takes minutes on one CPU.
* What the grid is good for is the **hyperparameter search**: every job trains on the
  **whole** table with a different setting (or one CV fold), writes its validation score,
  and the best setting is retrained once. Jobs are independent; ship the table as input,
  the `cafpybara/env` tarball as the environment, run `train.py train --xgb-params '{...}'`.
* Do the default training on the hub / EAF first; go to the grid only if a search of
  tens of settings is too slow there.
