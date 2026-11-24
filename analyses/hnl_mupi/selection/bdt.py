"""XGBoost BDT separating HNL slices from the SM background (BNB nu + CORSIKA cosmics MC).

Adapted from ``analyses/hnlpi0/bdt.py``. Not star-imported by the package
(it pulls in xgboost/sklearn); use ``from cafpybara.analyses.hnl_mupi.selection import bdt``.
The training driver and the validation notebooks are in ``analyses/hnl_mupi/bdt_validation/``.

Training sample (:func:`training_sample`)
-----------------------------------------
* Signal: HNL slices matched to the HNL decay (``signal == hnl``).
* Background: the BNB nu + CORSIKA cosmics MC, plus the cosmic slices of the
  HNL overlay sample (``signal == hnlcosmic``), on the BNB MC POT scale.
* No off-beam data: all signal is simulation, so data in the background would
  let the BDT learn "looks like data = background" and under-score real HNLs.
  Off-beam enters only the prediction in :func:`eval_bdt` and the validation.

Weights
-------
Every slice is trained with its ``weights_mc`` (1 when the column is absent),
which must be its weight in the prediction; set it per slice for a stitched
sample (e.g. BNB CCCOH + an enriched CCCOH sample). Training rescales each
class so signal and background each sum to half the number of slices: shapes
are rate-weighted, the classes are balanced however many slices each sample
has, and ``min_child_weight`` keeps its meaning of "about that many slices".
Constant POT or |U|^2 factors cancel in that rescaling; :func:`eval_bdt`
applies them for the yields.

Splits
------
Train / validation / test (default 60 / 15 / 25), stratified on the class.
Early stopping watches the validation set only; the test set is never seen by
the fit. :func:`train_bdt` saves the loss history and every slice's score and
split, so :func:`plot_training` can redraw everything later.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

WEIGHT_COL = ('weights_mc', '', '', '', '', '')
SIGNAL_COL = ('signal', '', '', '', '', '')
SAMPLE_COL = ('sample', '', '', '', '', '')
FEATURES_REQUIRED = "feat_dict is required: {column tuple: short name} (e.g. bdt.FEATURES_MUPI)."


def _c(*p):
    return tuple(list(p) + [''] * (6 - len(p)))


# Starting feature set: slice-level reco quantities after the PFP collapse (no truth, no
# containment flags: containment is the analysis split, not a discriminant here).
# Not included: the BCFM flash time (data/MC timing differences) and the hit-level PID
# BDT scores (``bdt``; MC pidfeat tables are partial, so most MC slices would have NaN).
FEATURES_MUPI = {
    _c('slc', 'nu_score'): 'nu_score',
    _c('slc', 'barycenterFM', 'score'): 'bcfm_score',
    _c('slc', 'nuid', 'crlongtrkdiry'): 'crlongtrkdiry',
    _c('n_trk'): 'n_trk',
    _c('n_good'): 'n_good',
    _c('n_mip'): 'n_mip',
    _c('n_shw'): 'n_shw',
    _c('n_michel'): 'n_michel',
    _c('n_cathode'): 'n_cathode',
    _c('mip_open_angle'): 'mip_open_angle',
    _c('reco_t'): 'reco_t',
    _c('reco_pt'): 'reco_pt',
    _c('reco_mass'): 'reco_mass',
    **{_c(g, *path): f"{g}_{name}" for g in ('long1', 'long2') for path, name in (
        (('trk', 'len'), 'len'),
        (('theta_z',), 'theta_z'),
        (('dist_vtx',), 'dist_vtx'),
        (('chi2_mu_over_pi_pl2',), 'chi2_mu_over_pi'),
        (('trk', 'chi2pid', 'I2', 'chi2_muon'), 'chi2_mu'),
        (('trk', 'chi2pid', 'I2', 'chi2_proton'), 'chi2_p'),
        (('p_reco',), 'p_reco'),
    )},
}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def training_sample(hnl_df: pd.DataFrame, bnb_df: pd.DataFrame, pot_hnl: float, pot_bnb: float,
                    feat_dict: dict, hnl_cosmics: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signal and background frames for :func:`train_bdt`, reduced to the features + weight/signal/sample.

    ``hnl_df``/``bnb_df`` as returned by ``load_mchnl``/``load_mc`` (and the same cuts).
    HNL cosmic slices move to the background with weight ``weights_mc * pot_bnb / pot_hnl``
    (their rate in the HNL sample, on the BNB MC POT scale; BNB slices weigh 1).
    A ``sample`` column ('hnl', 'bnb', 'hnlcosmic') is added for diagnostics.
    """
    from .analysis import signal_dict
    keep = [c for c in feat_dict if c in hnl_df.columns or c in bnb_df.columns]

    def reduce(df, weight, tag):
        out = df.reindex(columns=keep).copy()
        out[WEIGHT_COL] = weight
        out[SIGNAL_COL] = df[SIGNAL_COL].to_numpy()
        out[SAMPLE_COL] = tag
        return out

    is_sig = (hnl_df[SIGNAL_COL] == signal_dict['hnl']).to_numpy()
    is_cos = (hnl_df[SIGNAL_COL] == signal_dict['hnlcosmic']).to_numpy()
    sig = reduce(hnl_df[is_sig], _weights(hnl_df[is_sig]), 'hnl')
    parts = [reduce(bnb_df, _weights(bnb_df), 'bnb')]
    if hnl_cosmics and is_cos.any():
        parts.append(reduce(hnl_df[is_cos], _weights(hnl_df[is_cos]) * pot_bnb / pot_hnl, 'hnlcosmic'))
    bkg = pd.concat(parts)
    for tag in ('bnb', 'hnlcosmic'):
        m = (bkg[SAMPLE_COL] == tag).to_numpy()
        if m.any():
            print(f"background {tag:<10}: {m.sum():>7} slices, weight {bkg[WEIGHT_COL].to_numpy()[m].sum():.4g} "
                  f"({100 * bkg[WEIGHT_COL].to_numpy()[m].sum() / bkg[WEIGHT_COL].sum():.2f}% of background)")
    print(f"signal     hnl       : {len(sig):>7} slices")
    return sig, bkg


def _matrix(df: pd.DataFrame, feat_dict: dict) -> np.ndarray:
    """Feature matrix in ``feat_dict`` order; a column ``df`` lacks becomes NaN (XGBoost's missing value)."""
    flat = df.reset_index()
    missing = [name for c, name in feat_dict.items() if c not in flat.columns]
    if missing:
        print(f"Warning: missing features (set to NaN): {missing}")
    return np.column_stack([flat[c].to_numpy(float).ravel() if c in flat.columns
                            else np.full(len(flat), np.nan) for c in feat_dict])


def _weights(df: pd.DataFrame) -> np.ndarray:
    """Per-slice ``weights_mc`` (ones without the column). Raises on NaN or negative weights."""
    if WEIGHT_COL not in df.columns:
        return np.ones(len(df))
    w = df[WEIGHT_COL].to_numpy(float).ravel()
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"weights_mc has {np.sum(~np.isfinite(w))} non-finite and {np.sum(w < 0)} negative entries")
    return w


def _balanced(w_sig: np.ndarray, w_bkg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale each class to sum to half the total number of slices (overall mean weight 1)."""
    half = 0.5 * (len(w_sig) + len(w_bkg))
    for w, name in ((w_sig, 'signal'), (w_bkg, 'background')):
        if w.sum() <= 0:
            raise ValueError(f"{name} weights sum to {w.sum()}")
    return w_sig * half / w_sig.sum(), w_bkg * half / w_bkg.sum()


def score_bdt(df: pd.DataFrame, model, feat_dict: dict) -> np.ndarray:
    """BDT score of every row of ``df`` (``feat_dict`` from :func:`train_bdt` or :func:`load_bdt`)."""
    return model.predict_proba(_matrix(df, feat_dict))[:, 1]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_bdt(hnl_df: pd.DataFrame,
              sm_df: pd.DataFrame,
              feat_dict: dict,
              hnl_label: str = "HNL",
              sm_label: str = r"BNB $\nu$ + cosmics MC",
              val_size: float = 0.15,
              test_size: float = 0.25,
              random_state: int = 42,
              xgb_params: dict | None = None,
              hyper_search: bool = False,
              hyper_n_iter: int = 30,
              early_stopping_rounds: int = 20,
              scale_pos_weight: float = 1.0,
              model=None,
              show_plots: bool = True,
              plot_dir: str | None = None,
              save_model: bool = False,
              save_dir: str = "BDT_training",
              save_tag: str = "bdt"):
    """Train the HNL-vs-SM BDT. See the module docstring for the sample, weights and splits.

    Parameters
    ----------
    hnl_df, sm_df : pd.DataFrame
        Signal and background slice frames (e.g. from :func:`training_sample`),
        MultiIndex columns; ``weights_mc`` is each slice's prediction weight.
    feat_dict : dict
        {column tuple: short feature name}, in model-input order.
    val_size, test_size : float
        Fractions of all slices for validation (early stopping) and test.
    scale_pos_weight : float
        Extra signal weight relative to the balanced classes; < 1 punishes
        background passing more.
    hyper_search : bool
        Random search of ``hyper_n_iter`` settings with weighted 3-fold
        ``xgb.cv`` on the training set (AUC-PR), before the final fit.
    model : xgb.XGBClassifier, optional
        Skip training and only score both frames.
    show_plots : bool
        Draw the training plots (:func:`plot_training`) at the end.
    plot_dir : str, optional
        Also save those figures there as PDF.
    save_model : bool
        Save to ``save_dir/<save_tag>_*.pkl``: ``model``, ``feat_dict``, ``test_masks``
        (test and validation masks), ``history`` (loss curves, parameters, gain)
        and ``scores`` (label, weight, score, split, sample of every slice).

    Returns
    -------
    model, feat_names, score_hnl, score_sm, test_mask_hnl, test_mask_sm
        Scores cover every row of both frames; the masks mark the test rows
        (None when ``model`` was given).
    """
    import xgboost as xgb
    from sklearn.model_selection import train_test_split

    if not feat_dict:
        raise ValueError(FEATURES_REQUIRED)
    sig, bkg = hnl_df.reset_index(), sm_df.reset_index()
    avail = {c: n for c, n in feat_dict.items() if c in sig.columns and c in bkg.columns}
    skipped = [n for c, n in feat_dict.items() if c not in avail]
    if skipped:
        print(f"Warning: features missing from a frame (skipped): {skipped}")
    feat_names = list(avail.values())
    X_sig, X_bkg = _matrix(hnl_df, avail), _matrix(sm_df, avail)
    print(f"Signal slices    : {len(X_sig)}")
    print(f"Background slices: {len(X_bkg)}")

    if model is not None:
        print("Using provided model: skipping training.")
        return (model, feat_names, model.predict_proba(X_sig)[:, 1], model.predict_proba(X_bkg)[:, 1],
                None, None)

    w_sig, w_bkg = _balanced(_weights(hnl_df), _weights(sm_df))
    w_sig = w_sig * scale_pos_weight
    n_sig = len(X_sig)
    X = np.vstack([X_sig, X_bkg])
    y = np.r_[np.ones(n_sig), np.zeros(len(X_bkg))]
    w = np.r_[w_sig, w_bkg]
    idx = np.arange(len(y))

    idx_rest, idx_test = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=y)
    idx_train, idx_val = train_test_split(idx_rest, test_size=val_size / (1 - test_size),
                                          random_state=random_state, stratify=y[idx_rest])
    print(f"Split train/val/test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}")
    split = np.empty(len(y), dtype=object)
    split[idx_train], split[idx_val], split[idx_test] = 'train', 'val', 'test'

    tr, va = (X[idx_train], y[idx_train], w[idx_train]), (X[idx_val], y[idx_val], w[idx_val])

    if hyper_search:
        print(f"\nxgb.cv random search ({hyper_n_iter} settings, weighted AUC-PR, early stop {early_stopping_rounds})")
        grid = {'max_depth': [4, 6, 8, 10], 'learning_rate': [0.02, 0.05, 0.1],
                'subsample': [0.6, 0.8, 1.0], 'colsample_bytree': [0.7, 0.8, 1.0],
                'min_child_weight': [5, 20, 50], 'gamma': [0.5, 1.0, 2.0]}
        dtrain = xgb.DMatrix(tr[0], label=tr[1], weight=tr[2])
        rng = np.random.RandomState(random_state)
        best = (-np.inf, None, 300)
        for i in range(hyper_n_iter):
            p = {k: rng.choice(v).item() for k, v in grid.items()}
            cv = xgb.cv({**p, 'objective': 'binary:logistic', 'eval_metric': 'aucpr', 'seed': random_state},
                        dtrain, num_boost_round=800, nfold=3, stratified=True,
                        early_stopping_rounds=early_stopping_rounds, seed=random_state, verbose_eval=False)
            score = cv['test-aucpr-mean'].iloc[-1]
            print(f"  [{i + 1:3d}/{hyper_n_iter}] AUCPR={score:.4f}  trees={len(cv)}  {p}")
            if score > best[0]:
                best = (score, p, len(cv))
        print(f"\nBest AUCPR (CV): {best[0]:.4f}\nBest params    : {best[1]}")
        params = dict(n_estimators=best[2], **best[1])
    else:
        params = dict(n_estimators=500, max_depth=10, learning_rate=0.03, subsample=0.6,
                      colsample_bytree=0.8, min_child_weight=50, gamma=2.0)
    params.update(eval_metric='logloss', random_state=random_state)
    if xgb_params:
        params.update(xgb_params)

    model = xgb.XGBClassifier(**params, early_stopping_rounds=early_stopping_rounds)
    model.fit(tr[0], tr[1], sample_weight=tr[2], eval_set=[tr[:2], va[:2]],
              sample_weight_eval_set=[tr[2], va[2]], verbose=False)

    score_all = model.predict_proba(X)[:, 1]
    evals = model.evals_result()
    gain = model.get_booster().get_score(importance_type='gain')
    sample = np.r_[sig[SAMPLE_COL].to_numpy() if SAMPLE_COL in sig.columns else np.full(n_sig, 'signal'),
                   bkg[SAMPLE_COL].to_numpy() if SAMPLE_COL in bkg.columns else np.full(len(X_bkg), 'background')]
    history = {'metric': list(evals['validation_0'])[0],
               'train': evals['validation_0'], 'val': evals['validation_1'],
               'best_round': model.best_iteration + 1, 'params': params,
               'feat_names': feat_names, 'gain': [gain.get(f"f{i}", 0.0) for i in range(len(feat_names))],
               'hnl_label': hnl_label, 'sm_label': sm_label}
    scores = pd.DataFrame({'label': y.astype(int), 'weight': w, 'score': score_all, 'split': split,
                           'sample': sample})
    print_metrics(scores)

    test_mask_hnl, test_mask_sm = (split == 'test')[:n_sig], (split == 'test')[n_sig:]
    if save_model:
        os.makedirs(save_dir, exist_ok=True)
        out = {'model': model, 'feat_dict': avail, 'history': history, 'scores': scores,
               'test_masks': {'hnl': test_mask_hnl, 'sm': test_mask_sm,
                              'val_hnl': (split == 'val')[:n_sig], 'val_sm': (split == 'val')[n_sig:]}}
        for key, obj in out.items():
            path = os.path.join(save_dir, f"{save_tag}_{key}.pkl")
            with open(path, 'wb') as fh:
                pickle.dump(obj, fh)
            print(f"{key:<10} → {path}")

    if show_plots:
        plot_training(history, scores, X_sig=X_sig, X_bkg=X_bkg, plot_dir=plot_dir, tag=save_tag)
    return model, feat_names, score_all[:n_sig], score_all[n_sig:], test_mask_hnl, test_mask_sm


def print_metrics(scores: pd.DataFrame, cut: float = 0.5):
    """Weighted (balanced-class) test-set metrics, and the slice-count confusion matrix at ``cut``."""
    from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
                                 recall_score, f1_score, confusion_matrix)
    te = scores[scores['split'] == 'test']
    y, p, w = te['label'].to_numpy(), te['score'].to_numpy(), te['weight'].to_numpy()
    yhat = (p >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    print(f"\n{'─' * 52}\n  Test set, weighted (balanced classes)")
    for name, val in (("AUC-ROC", roc_auc_score(y, p, sample_weight=w)),
                      ("AUC-PR", average_precision_score(y, p, sample_weight=w)),
                      ("Accuracy", accuracy_score(y, yhat, sample_weight=w)),
                      ("Precision", precision_score(y, yhat, sample_weight=w, zero_division=0)),
                      ("Recall", recall_score(y, yhat, sample_weight=w, zero_division=0)),
                      ("F1", f1_score(y, yhat, sample_weight=w, zero_division=0))):
        print(f"  {name:<18} {val:.4f}")
    print(f"{'─' * 52}\n  Confusion matrix at {cut}, slice counts (rows=true, cols=pred)")
    print(f"              Pred Bkg   Pred Sig\n  True Bkg  {tn:>8}   {fp:>8}\n  True Sig  {fn:>8}   {tp:>8}\n{'─' * 52}")


# ---------------------------------------------------------------------------
# Training plots
# ---------------------------------------------------------------------------

def _label(ax):
    ax.text(0.0, 1.02, "SBND Internal", transform=ax.transAxes, color='gray', fontweight='bold')


def _show(fig, plot_dir, name):
    fig.tight_layout()
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, f"{name}.pdf"), bbox_inches='tight')
    plt.show()
    plt.close(fig)


def plot_training(history: dict, scores: pd.DataFrame, X_sig=None, X_bkg=None,
                  plot_dir: str | None = None, tag: str = "bdt"):
    """Training plots from what :func:`train_bdt` saved (``history``, ``scores``).

    Loss vs boosting round (train, validation), score distributions (test vs train,
    an overtraining check), ROC and efficiencies vs cut on the test set, gain
    importance, and with ``X_sig``/``X_bkg`` the feature correlations per class.
    """
    from sklearn.metrics import roc_auc_score, roc_curve
    metric, names = history['metric'], history['feat_names']
    hl, sl = history.get('hnl_label', 'HNL'), history.get('sm_label', 'background')
    te, tr = scores[scores['split'] == 'test'], scores[scores['split'] == 'train']

    it = np.arange(1, len(history['train'][metric]) + 1)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(it, history['train'][metric], color='royalblue', lw=1.5, label='Train')
    ax.plot(it, history['val'][metric], color='tomato', lw=1.5, label='Validation')
    ax.axvline(history['best_round'], color='gray', lw=1.2, ls='--', label=f"Best round {history['best_round']}")
    ax.set_xlabel('Boosting round'); ax.set_ylabel(f'{metric} (weighted)')
    ax.legend(frameon=False); _label(ax)
    _show(fig, plot_dir, f"{tag}_loss")

    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for cls, color, lab in ((1, 'royalblue', hl), (0, 'tomato', sl)):
        a, b = te[te['label'] == cls], tr[tr['label'] == cls]
        ax.hist(a['score'], bins=bins, weights=a['weight'], density=True, histtype='step',
                color=color, lw=1.5, label=f'{lab} test')
        h, _ = np.histogram(b['score'], bins=bins, weights=b['weight'], density=True)
        ax.plot(0.5 * (bins[1:] + bins[:-1]), h, 'o', ms=3, color=color, label=f'{lab} train')
    ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised (weighted)')
    ax.set_xlim(0, 1); ax.set_yscale('log'); ax.legend(fontsize=9, frameon=False, ncol=2); _label(ax)
    _show(fig, plot_dir, f"{tag}_score")

    y, p, w = te['label'].to_numpy(), te['score'].to_numpy(), te['weight'].to_numpy()
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.plot(fpr, tpr, color='royalblue', lw=2, label=f'AUC = {roc_auc_score(y, p, sample_weight=w):.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('Background efficiency'); ax.set_ylabel('Signal efficiency')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False); _label(ax)
    _show(fig, plot_dir, f"{tag}_roc")

    thr = np.linspace(0, 1, 201)
    ws, wb, ps, pb = w[y == 1], w[y == 0], p[y == 1], p[y == 0]
    eff_s = np.array([ws[ps >= t].sum() for t in thr]) / ws.sum()
    eff_b = np.array([wb[pb >= t].sum() for t in thr]) / wb.sum()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(thr, eff_s, color='green', lw=2, label='Signal efficiency')
    ax.plot(thr, eff_b, color='tomato', lw=2, ls=':', label='Background efficiency')
    zero = np.flatnonzero(eff_b == 0)
    if len(zero):
        ax.axvline(thr[zero[0]], color='gray', lw=1.5, ls='--',
                   label=f'no test bkg above {thr[zero[0]]:.2f} (sig. eff. {eff_s[zero[0]]:.2f})')
    ax.set_xlabel('BDT score cut'); ax.set_ylabel('Fraction (weighted)'); ax.set_yscale('log')
    ax.set_xlim(0, 1); ax.legend(fontsize=10, frameon=False); _label(ax)
    _show(fig, plot_dir, f"{tag}_efficiency")

    imp = np.asarray(history['gain'])
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5), dpi=150)
    ax.barh([names[i] for i in order], imp[order], color='steelblue', edgecolor='k', lw=0.7)
    ax.set_xlabel('Feature importance (gain)'); _label(ax)
    _show(fig, plot_dir, f"{tag}_importance")

    if X_sig is None or X_bkg is None:
        return
    n = len(names)
    for Xc, lab, cls in ((X_sig, hl, 'signal'), (X_bkg, sl, 'background')):
        corr = pd.DataFrame(Xc, columns=names).corr().to_numpy()   # pairwise: NaN rows dropped per pair
        fig, ax = plt.subplots(figsize=(max(6, 0.45 * n),) * 2, dpi=150)
        im = ax.imshow(corr, cmap=mpl.cm.RdBu_r, vmin=-1, vmax=1, interpolation='none')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=60, ha='right', fontsize=7)
        ax.set_yticklabels(names, fontsize=7)
        for i in range(n):
            for j in range(n):
                if np.isfinite(corr[i, j]):
                    ax.text(j, i, f'{corr[i, j]:.1f}', ha='center', va='center', fontsize=5,
                            color='white' if abs(corr[i, j]) > 0.6 else 'black')
        ax.set_title(f'Feature correlation: {lab}', fontsize=11)
        _show(fig, plot_dir, f"{tag}_corr_{cls}")


def load_bdt(save_tag: str, save_dir: str = "BDT_training"):
    """Load what :func:`train_bdt` saved.

    Returns ``(model, feat_dict, feat_names, test_mask_hnl, test_mask_sm)``; the
    masks are None if not saved. See :func:`load_training` for the history and scores.
    """
    model, feat_dict = _read(save_dir, save_tag, 'model'), _read(save_dir, save_tag, 'feat_dict')
    masks = _read(save_dir, save_tag, 'test_masks', {})
    print(f"Loaded {save_tag} from {save_dir}  |  features: {len(feat_dict)}")
    return model, feat_dict, list(feat_dict.values()), masks.get('hnl'), masks.get('sm')


def load_training(save_tag: str, save_dir: str = "BDT_training") -> tuple[dict, pd.DataFrame]:
    """``(history, scores)`` saved by :func:`train_bdt`, for :func:`plot_training`."""
    return _read(save_dir, save_tag, 'history'), _read(save_dir, save_tag, 'scores')


def _read(save_dir, save_tag, key, default=None):
    path = os.path.join(save_dir, f"{save_tag}_{key}.pkl")
    if not os.path.exists(path):
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with open(path, 'rb') as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Evaluation at physical rates
# ---------------------------------------------------------------------------

def scan_cuts(score_hnl, w_hnl, score_sm, w_sm, n: int = 2001) -> pd.DataFrame:
    """Signal/background yield, purity and Punzi ``S / (0.5 + sqrt(B))`` for ``score >= cut`` on a grid."""
    thr = np.linspace(0, 1, n)
    o_h, o_s = np.argsort(score_hnl), np.argsort(score_sm)
    cs_h = np.r_[np.cumsum(np.asarray(w_hnl)[o_h][::-1])[::-1], 0.0]
    cs_s = np.r_[np.cumsum(np.asarray(w_sm)[o_s][::-1])[::-1], 0.0]
    S = cs_h[np.searchsorted(np.asarray(score_hnl)[o_h], thr, side='left')]
    B = cs_s[np.searchsorted(np.asarray(score_sm)[o_s], thr, side='left')]
    with np.errstate(invalid='ignore', divide='ignore'):
        purity = np.where(S + B > 0, 100 * S / (S + B), 0.0)
    return pd.DataFrame({'cut': thr, 'S': S, 'B': B, 'eff_S': S / S[0], 'eff_B': B / B[0],
                         'purity': purity, 'punzi': S / (0.5 + np.sqrt(B))})


def eval_bdt(model,
             feat_dict: dict,
             hnl_df: pd.DataFrame,
             sm_df: pd.DataFrame,
             purity_targets=None,
             scale_hnl: float = 1.0,
             scale_nu: float = 1.0,
             target_pot: float = 1e21,
             U2: float | None = None,
             U2_ref: float = 1e-7,
             hnl_label: str = "HNL",
             sm_label: str = r"SM $\nu$ + cosmics",
             plot_var=None,
             plot_bins=None,
             bdt_cut_plot: float = 0.5,
             **plot_kwargs):
    """Yields, efficiencies, purity and Punzi FOM at the loosest cut reaching each target purity.

    Yields are ``weights_mc`` x ``scale_hnl`` (HNL; times ``(U2/U2_ref)**2`` when
    ``U2`` is given: rate goes as |U|^4) and ``weights_mc`` x ``scale_nu`` (SM, e.g.
    BNB MC + off-beam with its scale in ``weights_mc``). Plots the BDT score at those
    rates, and with ``plot_var``/``plot_bins`` that variable after ``score >= bdt_cut_plot``
    through :func:`hnl_mupi.plots.plot_mc_hnl` (``plot_kwargs`` go there).

    Returns ``(score_hnl, score_sm, scan)`` (``scan`` from :func:`scan_cuts`), plus
    ``(fig, ax)`` of the variable plot when drawn.
    """
    if not feat_dict:
        raise ValueError(FEATURES_REQUIRED)
    if purity_targets is None:
        purity_targets = [0, 10, 30, 50, 60, 70, 80, 90, 95, 100]
    scale_hnl = scale_hnl * ((U2 / U2_ref) ** 2 if U2 is not None else 1.0)

    score_hnl, score_sm = score_bdt(hnl_df, model, feat_dict), score_bdt(sm_df, model, feat_dict)
    w_hnl, w_sm = _weights(hnl_df) * scale_hnl, _weights(sm_df) * scale_nu
    scan = scan_cuts(score_hnl, w_hnl, score_sm, w_sm)

    title = f"BDT evaluation: {hnl_label}  |  target POT = {target_pot:.0e}"
    if U2 is not None:
        title += f"  |  |U|^2 = {U2:.2e}"
    sep = "─" * 92
    print(f"\n{title}\n{sep}")
    print(f"  {'target pur%':>11}  {'BDT cut':>8}  {'HNL':>11}  {'HNL eff%':>9}  {'SM':>11}  "
          f"{'SM eff%':>8}  {'purity%':>8}  {'Punzi':>10}\n{sep}")
    for target in purity_targets:
        hit = np.flatnonzero(scan['purity'].to_numpy() >= target)
        if not len(hit):
            print(f"  {target:>10.0f}%  {'no cut reaches this purity':>60}")
            continue
        r = scan.iloc[hit[0]]
        print(f"  {target:>10.0f}%  {r.cut:>8.3f}  {r.S:>11.3e}  {100 * r.eff_S:>8.1f}%  {r.B:>11.3e}  "
              f"{100 * r.eff_B:>7.1f}%  {r.purity:>7.2f}%  {r.punzi:>10.4f}")
    best = scan.iloc[int(np.nanargmax(scan['punzi'].to_numpy()))]
    print(f"{sep}\n  max Punzi {best.punzi:.4f} at cut {best.cut:.3f}: HNL {best.S:.3e}, SM {best.B:.3e}\n{sep}")

    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.hist(score_sm, bins=bins, weights=w_sm, histtype='stepfilled', color='gray', alpha=0.5, label=sm_label)
    ax.hist(score_hnl, bins=bins, weights=w_hnl, histtype='step', color='black', lw=2, label=hnl_label)
    ax.set_xlabel('BDT score'); ax.set_ylabel('Slices / bin'); ax.set_yscale('log'); ax.set_xlim(0, 1)
    ax.legend(fontsize=10, frameon=False); _label(ax)
    fig.tight_layout(); plt.show()

    if plot_var is None:
        return score_hnl, score_sm, scan
    if plot_bins is None:
        raise ValueError("plot_bins is required when plot_var is set")
    from ..plots.plotting import plot_mc_hnl
    out = plot_mc_hnl(sm_df[score_sm >= bdt_cut_plot], hnl_df[score_hnl >= bdt_cut_plot], plot_var, plot_bins,
                      scale_nu=scale_nu, scale_hnl=scale_hnl, hnl_label=hnl_label, **plot_kwargs)
    plt.show()
    return score_hnl, score_sm, scan, out[0], out[1]
