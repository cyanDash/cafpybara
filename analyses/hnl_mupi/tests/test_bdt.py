"""selection.bdt: weights reach the fit, the three splits are disjoint, missing features become NaN."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from frames import col
from cafpybara.analyses.hnl_mupi.selection import bdt

X1, X2, W = col("slc.x1"), col("slc.x2"), bdt.WEIGHT_COL
FEATS = {X1: "x1", X2: "x2"}
FAST = dict(n_estimators=150, max_depth=3, learning_rate=0.3, min_child_weight=1, gamma=0.0, subsample=1.0)


def sample(x1, x2, w):
    df = pd.DataFrame({X1: x1, X2: x2, W: w})
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def toy(bkg_overlap_weight):
    """Signal at x1 ~ +2; background half at x1 ~ -2, half overlapping the signal with the given weight."""
    rng = np.random.default_rng(1)
    n = 1500
    sig = sample(rng.normal(2, 0.5, n), rng.normal(0, 1, n), np.ones(n))
    far = sample(rng.normal(-2, 0.5, n), rng.normal(0, 1, n), np.ones(n))
    near = sample(rng.normal(2, 0.5, n), rng.normal(0, 1, n), np.full(n, bkg_overlap_weight))
    return sig, pd.concat([far, near], ignore_index=True)


def train(sig, bkg, **kw):
    return bdt.train_bdt(sig, bkg, FEATS, xgb_params=FAST, early_stopping_rounds=50, **kw)


def test_weights_reach_the_fit():
    # Overlapping background weighted ~0 is invisible: signal-like slices score high.
    # Weighted 1, it holds half the (balanced) background weight there: they score 2/3.
    sig, bkg = toy(1e-6)
    _, _, s_hnl, _, _, _ = train(sig, bkg)
    sig1, bkg1 = toy(1.0)
    _, _, s_hnl1, _, _, _ = train(sig1, bkg1)
    assert np.median(s_hnl) > 0.8
    assert np.median(s_hnl1) == pytest.approx(2 / 3, abs=0.05)   # balanced: 0.5 / (0.5 + 0.25)


def test_splits_are_disjoint_and_saved(tmp_path):
    sig, bkg = toy(1.0)
    _, _, _, _, t_hnl, t_sm = train(sig, bkg, save_model=True, save_dir=str(tmp_path), save_tag="t")
    masks = pd.read_pickle(tmp_path / "t_test_masks.pkl")
    assert not np.any(masks["hnl"] & masks["val_hnl"]) and not np.any(masks["sm"] & masks["val_sm"])
    frac_test = (t_hnl.sum() + t_sm.sum()) / (len(t_hnl) + len(t_sm))
    frac_val = (masks["val_hnl"].sum() + masks["val_sm"].sum()) / (len(t_hnl) + len(t_sm))
    assert frac_test == pytest.approx(0.25, abs=0.01) and frac_val == pytest.approx(0.15, abs=0.01)
    model, fdict, names, th, ts = bdt.load_bdt("t", str(tmp_path))
    assert names == ["x1", "x2"] and np.array_equal(th, t_hnl)


def test_given_model_returns_the_same_shape_and_missing_feature_is_nan():
    sig, bkg = toy(1.0)
    model, *_ = train(sig, bkg)
    out = bdt.train_bdt(sig, bkg, FEATS, model=model)
    assert len(out) == 6 and out[4] is None
    no_x2 = sig.drop(columns=[X2])
    assert len(bdt.score_bdt(no_x2, model, FEATS)) == len(sig)


def test_bad_weights_and_missing_feat_dict_raise():
    sig, bkg = toy(1.0)
    bkg.loc[0, W] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        train(sig, bkg)
    with pytest.raises(ValueError, match="feat_dict is required"):
        bdt.train_bdt(sig, bkg, {})


def test_training_sample_moves_hnl_cosmics_to_background_on_the_bnb_pot_scale():
    from cafpybara.analyses.hnl_mupi.selection.analysis import signal_dict
    S = bdt.SIGNAL_COL
    hnl = sample([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.2, 0.4, 0.8])
    hnl[S] = [signal_dict["hnl"], signal_dict["hnl"], signal_dict["hnlcosmic"]]
    bnb = sample([0.0, -1.0], [0.0, 0.0], [1.0, 1.0])
    bnb[S] = [signal_dict["CCQE"], signal_dict["cosmic"]]
    sig, bkg = bdt.training_sample(hnl, bnb, pot_hnl=1e3, pot_bnb=1e5, feat_dict=FEATS)
    assert list(sig[bdt.SAMPLE_COL]) == ["hnl", "hnl"]
    assert list(bkg[bdt.SAMPLE_COL]) == ["bnb", "bnb", "hnlcosmic"]
    assert bkg[W].to_numpy()[-1] == pytest.approx(0.8 * 1e5 / 1e3)
    _, bkg_no = bdt.training_sample(hnl, bnb, 1e3, 1e5, FEATS, hnl_cosmics=False)
    assert len(bkg_no) == 2


def test_scan_cuts_matches_a_direct_sum():
    rng = np.random.default_rng(3)
    sh, wh, ss, ws = rng.random(500), rng.random(500), rng.random(800), rng.random(800)
    scan = bdt.scan_cuts(sh, wh, ss, ws, n=11)
    for _, r in scan.iterrows():
        assert r.S == pytest.approx(wh[sh >= r.cut].sum())
        assert r.B == pytest.approx(ws[ss >= r.cut].sum())
    assert scan.punzi.iloc[-1] == pytest.approx(scan.S.iloc[-1] / (0.5 + np.sqrt(scan.B.iloc[-1])))
