"""XGBoost BDT separating HNL slices from the SM prediction (BNB nu + cosmics + off-beam).

Adapted from ``analyses/hnlpi0/bdt.py``. Not star-imported by the package
(it pulls in xgboost/sklearn); use ``from cafpybara.analyses.hnl_mupi.selection import bdt``.

Weights
-------
Every slice is trained with its ``weights_mc`` (1 when the column is absent).
That column must already be the slice's weight in the prediction: for a
stitched sample (e.g. BNB CCCOH + enriched CCCOH, or BNB cosmics + off-beam
data) set it per slice before calling :func:`train_bdt`. Training then
rescales each class so signal and background each sum to half the number of
slices: shapes are rate-weighted, the classes are balanced, and
``min_child_weight`` keeps its meaning of "about that many slices". Constant
POT or |U|^2 factors cancel in that rescaling, so :func:`train_bdt` takes none;
:func:`eval_bdt` applies them for the yields.

Splits
------
Train / validation / test (default 60 / 15 / 25), stratified on the class.
Early stopping watches the validation set only; every metric and plot of
:func:`train_bdt` uses the test set, which the fit never saw.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

WEIGHT_COL = ('weights_mc', '', '', '', '', '')
FEATURES_REQUIRED = ("feat_dict is required: {column tuple: short name}. "
                     "There is no default feature set for mu-pi yet.")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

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

def _label(ax):
    ax.text(0.0, 1.02, "SBND Internal", transform=ax.transAxes, color='gray', fontweight='bold')


def _show(fig, plot_dir, name):
    fig.tight_layout()
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, f"{name}.pdf"), bbox_inches='tight')
    plt.show()
    plt.close(fig)


def train_bdt(hnl_df: pd.DataFrame,
              sm_df: pd.DataFrame,
              feat_dict: dict,
              hnl_label: str = "HNL",
              sm_label: str = r"SM $\nu$ + cosmics",
              val_size: float = 0.15,
              test_size: float = 0.25,
              random_state: int = 42,
              xgb_params: dict | None = None,
              hyper_search: bool = False,
              hyper_n_iter: int = 30,
              early_stopping_rounds: int = 20,
              scale_pos_weight: float = 1.0,
              model=None,
              plot_dir: str | None = None,
              save_model: bool = False,
              save_dir: str = "BDT_training",
              save_tag: str = "bdt"):
    """Train the HNL-vs-SM BDT. See the module docstring for weights and splits.

    Parameters
    ----------
    hnl_df, sm_df : pd.DataFrame
        Signal (HNL-matched) and background slice frames, MultiIndex columns.
        ``weights_mc`` is each slice's prediction weight.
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
    plot_dir : str, optional
        Also save every figure there as PDF.
    save_model : bool
        Pickle model, feature dict and split masks to ``save_dir/<save_tag>_*.pkl``.

    Returns
    -------
    model, feat_names, score_hnl, score_sm, test_mask_hnl, test_mask_sm
        Scores cover every row of both frames; the masks mark the test rows
        (None when ``model`` was given).
    """
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                                 accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)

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

    def masks(sel):
        m = np.zeros(len(y), bool)
        m[sel] = True
        return m[:n_sig], m[n_sig:]
    test_mask_hnl, test_mask_sm = masks(idx_test)
    val_mask_hnl, val_mask_sm = masks(idx_val)

    tr, va, te = (X[idx_train], y[idx_train], w[idx_train]), (X[idx_val], y[idx_val], w[idx_val]), \
                 (X[idx_test], y[idx_test], w[idx_test])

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

    best_round = model.best_iteration + 1
    evals = model.evals_result()
    metric = list(evals['validation_0'])[0]

    p_te = model.predict_proba(te[0])[:, 1]
    p_tr = model.predict_proba(tr[0])[:, 1]
    yhat = (p_te >= 0.5).astype(int)
    auc = roc_auc_score(te[1], p_te, sample_weight=te[2])
    aucpr = average_precision_score(te[1], p_te, sample_weight=te[2])
    tn, fp, fn, tp = confusion_matrix(te[1], yhat).ravel()

    print(f"\n{'─' * 52}\n  Test set, weighted (balanced classes)")
    for name, val in (("AUC-ROC", auc), ("AUC-PR", aucpr),
                      ("Accuracy", accuracy_score(te[1], yhat, sample_weight=te[2])),
                      ("Precision", precision_score(te[1], yhat, sample_weight=te[2])),
                      ("Recall", recall_score(te[1], yhat, sample_weight=te[2])),
                      ("F1", f1_score(te[1], yhat, sample_weight=te[2]))):
        print(f"  {name:<18} {val:.4f}")
    print(f"{'─' * 52}\n  Confusion matrix at 0.5, slice counts (rows=true, cols=pred)")
    print(f"              Pred Bkg   Pred Sig\n  True Bkg  {tn:>8}   {fp:>8}\n  True Sig  {fn:>8}   {tp:>8}\n{'─' * 52}")

    # Loss curves
    it = np.arange(1, len(evals['validation_0'][metric]) + 1)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(it, evals['validation_0'][metric], color='royalblue', lw=1.5, label='Train')
    ax.plot(it, evals['validation_1'][metric], color='tomato', lw=1.5, label='Validation')
    ax.axvline(best_round, color='gray', lw=1.2, ls='--', label=f'Best round {best_round}')
    ax.set_xlabel('Boosting round'); ax.set_ylabel(f'{metric} (weighted)')
    ax.legend(frameon=False); _label(ax)
    _show(fig, plot_dir, f"{save_tag}_loss")

    # Score distributions: test (filled) vs train (points), a check for overtraining
    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for cls, color, lab in ((1, 'royalblue', hnl_label), (0, 'tomato', sm_label)):
        m_te, m_tr = te[1] == cls, tr[1] == cls
        ax.hist(p_te[m_te], bins=bins, weights=te[2][m_te], density=True, histtype='step',
                color=color, lw=1.5, label=f'{lab} test')
        h, _ = np.histogram(p_tr[m_tr], bins=bins, weights=tr[2][m_tr], density=True)
        ax.plot(0.5 * (bins[1:] + bins[:-1]), h, 'o', ms=3, color=color, label=f'{lab} train')
    ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised (weighted)')
    ax.set_xlim(0, 1); ax.set_yscale('log'); ax.legend(fontsize=9, frameon=False, ncol=2); _label(ax)
    _show(fig, plot_dir, f"{save_tag}_score")

    # ROC
    fpr, tpr, _ = roc_curve(te[1], p_te, sample_weight=te[2])
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.plot(fpr, tpr, color='royalblue', lw=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('Background efficiency'); ax.set_ylabel('Signal efficiency')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False); _label(ax)
    _show(fig, plot_dir, f"{save_tag}_roc")

    # Efficiencies vs cut (weighted shapes; physical purity is eval_bdt's job)
    thr = np.linspace(0, 1, 201)
    ws, wb = te[2][te[1] == 1], te[2][te[1] == 0]
    ps, pb = p_te[te[1] == 1], p_te[te[1] == 0]
    eff_s = np.array([ws[ps >= t].sum() for t in thr]) / ws.sum()
    eff_b = np.array([wb[pb >= t].sum() for t in thr]) / wb.sum()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(thr, eff_s, color='green', lw=2, label='Signal efficiency')
    ax.plot(thr, eff_b, color='tomato', lw=2, ls=':', label='Background efficiency')
    zero = np.flatnonzero(eff_b == 0)
    if len(zero):
        ax.axvline(thr[zero[0]], color='gray', lw=1.5, ls='--',
                   label=f'no test bkg above {thr[zero[0]]:.2f} (sig. eff. {eff_s[zero[0]]:.2f})')
    ax.set_xlabel('BDT score cut'); ax.set_ylabel('Fraction (weighted)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.legend(fontsize=10, frameon=False); _label(ax)
    _show(fig, plot_dir, f"{save_tag}_efficiency")

    # Feature importance (gain)
    gain = model.get_booster().get_score(importance_type='gain')
    imp = np.array([gain.get(f"f{i}", 0.0) for i in range(len(feat_names))])
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(feat_names) + 1.5), dpi=150)
    ax.barh([feat_names[i] for i in order], imp[order], color='steelblue', edgecolor='k', lw=0.7)
    ax.set_xlabel('Feature importance (gain)'); _label(ax)
    _show(fig, plot_dir, f"{save_tag}_importance")

    # Feature correlations per class (unweighted, rows with any NaN dropped)
    n = len(feat_names)
    for Xc, lab, tag in ((X_sig, hnl_label, 'signal'), (X_bkg, sm_label, 'background')):
        corr = pd.DataFrame(Xc, columns=feat_names).dropna().corr().to_numpy()
        fig, ax = plt.subplots(figsize=(max(6, 0.55 * n),) * 2, dpi=150)
        im = ax.imshow(corr, cmap=mpl.cm.RdBu_r, vmin=-1, vmax=1, interpolation='none')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(feat_names, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(feat_names, fontsize=9)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if abs(corr[i, j]) > 0.6 else 'black')
        ax.set_title(f'Feature correlation: {lab}', fontsize=12)
        _show(fig, plot_dir, f"{save_tag}_corr_{tag}")

    score_hnl = model.predict_proba(X_sig)[:, 1]
    score_sm = model.predict_proba(X_bkg)[:, 1]

    if save_model:
        os.makedirs(save_dir, exist_ok=True)
        out = {'model': model, 'feat_dict': avail,
               'test_masks': {'hnl': test_mask_hnl, 'sm': test_mask_sm,
                              'val_hnl': val_mask_hnl, 'val_sm': val_mask_sm}}
        for key, obj in out.items():
            path = os.path.join(save_dir, f"{save_tag}_{key}.pkl")
            with open(path, 'wb') as fh:
                pickle.dump(obj, fh)
            print(f"{key:<10} → {path}")

    return model, feat_names, score_hnl, score_sm, test_mask_hnl, test_mask_sm


def load_bdt(save_tag: str, save_dir: str = "BDT_training"):
    """Load what :func:`train_bdt` saved.

    Returns ``(model, feat_dict, feat_names, test_mask_hnl, test_mask_sm)``; the
    masks are None if not saved. Validation masks, when saved, are in
    ``<save_tag>_test_masks.pkl`` under ``val_hnl``/``val_sm``.
    """
    def read(key):
        with open(os.path.join(save_dir, f"{save_tag}_{key}.pkl"), 'rb') as fh:
            return pickle.load(fh)
    model, feat_dict = read('model'), read('feat_dict')
    masks = read('test_masks') if os.path.exists(os.path.join(save_dir, f"{save_tag}_test_masks.pkl")) else {}
    print(f"Loaded {save_tag} from {save_dir}  |  features: {len(feat_dict)}")
    return model, feat_dict, list(feat_dict.values()), masks.get('hnl'), masks.get('sm')


# ---------------------------------------------------------------------------
# Evaluation at physical rates
# ---------------------------------------------------------------------------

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
    ``U2`` is given: rate goes as |U|^4) and ``weights_mc`` x ``scale_nu`` (SM).
    Punzi is ``S / (0.5 + sqrt(B))`` (a = 1). Plots the BDT score at those rates,
    and with ``plot_var``/``plot_bins`` that variable after ``score >= bdt_cut_plot``
    through :func:`hnl_mupi.plots.plot_mc_hnl` (``plot_kwargs`` go there).

    Returns ``(score_hnl, score_sm)``, plus ``(fig, ax)`` of the variable plot when drawn.
    """
    if not feat_dict:
        raise ValueError(FEATURES_REQUIRED)
    if purity_targets is None:
        purity_targets = [0, 10, 30, 50, 60, 70, 80, 90, 95, 100]
    scale_hnl = scale_hnl * ((U2 / U2_ref) ** 2 if U2 is not None else 1.0)

    score_hnl, score_sm = score_bdt(hnl_df, model, feat_dict), score_bdt(sm_df, model, feat_dict)
    w_hnl, w_sm = _weights(hnl_df) * scale_hnl, _weights(sm_df) * scale_nu
    S0, B0 = w_hnl.sum(), w_sm.sum()

    thr = np.linspace(0, 1, 2001)
    S = np.array([w_hnl[score_hnl >= t].sum() for t in thr])
    B = np.array([w_sm[score_sm >= t].sum() for t in thr])
    with np.errstate(invalid='ignore', divide='ignore'):
        purity = np.where(S + B > 0, 100 * S / (S + B), 0.0)

    title = f"BDT evaluation: {hnl_label}  |  target POT = {target_pot:.0e}"
    if U2 is not None:
        title += f"  |  |U|^2 = {U2:.2e}"
    sep = "─" * 92
    print(f"\n{title}\n{sep}")
    print(f"  {'target pur%':>11}  {'BDT cut':>8}  {'HNL':>11}  {'HNL eff%':>9}  {'SM':>11}  "
          f"{'SM eff%':>8}  {'purity%':>8}  {'Punzi':>10}\n{sep}")
    for target in purity_targets:
        hit = np.flatnonzero(purity >= target)
        if not len(hit):
            print(f"  {target:>10.0f}%  {'no cut reaches this purity':>60}")
            continue
        i = hit[0]
        print(f"  {target:>10.0f}%  {thr[i]:>8.3f}  {S[i]:>11.3e}  {100 * S[i] / S0:>8.1f}%  {B[i]:>11.3e}  "
              f"{100 * B[i] / B0:>7.1f}%  {purity[i]:>7.2f}%  {S[i] / (0.5 + np.sqrt(B[i])):>10.4f}")
    print(sep)

    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.hist(score_sm, bins=bins, weights=w_sm, histtype='stepfilled', color='gray', alpha=0.5, label=sm_label)
    ax.hist(score_hnl, bins=bins, weights=w_hnl, histtype='step', color='black', lw=2, label=hnl_label)
    ax.set_xlabel('BDT score'); ax.set_ylabel('Slices / bin'); ax.set_yscale('log'); ax.set_xlim(0, 1)
    ax.legend(fontsize=10, frameon=False); _label(ax)
    fig.tight_layout(); plt.show()

    if plot_var is None:
        return score_hnl, score_sm
    if plot_bins is None:
        raise ValueError("plot_bins is required when plot_var is set")
    from ..plots.plotting import plot_mc_hnl
    out = plot_mc_hnl(sm_df[score_sm >= bdt_cut_plot], hnl_df[score_hnl >= bdt_cut_plot], plot_var, plot_bins,
                      scale_nu=scale_nu, scale_hnl=scale_hnl, hnl_label=hnl_label, **plot_kwargs)
    plt.show()
    return score_hnl, score_sm, out[0], out[1]
