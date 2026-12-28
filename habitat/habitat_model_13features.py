# -*- coding: utf-8 -*-
"""
STEP 3: K=2 habitat model on 1-mm two-channel radiomics features
================================================================
Standard funnel applied to the K=2 habitat features extracted from the
1 x 1 x 1 mm volumes (habitat_feature_extraction.py):

  Train-only median imputation -> variance filter (sd > 1e-6) ->
  z-score (Train mean/sd) -> Spearman |rho| < 0.90 collinearity filter
  (Kruskal-Wallis ranked greedy) -> multinomial LASSO 10-fold 1-SE
  (2-SE if > MAX_SEL features) -> class-balanced multinomial LR.

The FOUR sub-regions are intra_hab1/2 and peri3_hab1/2 (K=2 x intra/peri3);
the feature pool is every `_original_`-class PyRadiomics feature plus the
`voxel_fraction` of each sub-region.

Input : RERUN_FULL/02_Habitat/features/habitat_features_k2_1mm.csv
        RERUN_FULL/00_Split/00_dataset_assignments.csv
Output: models/final_13feature_lasso_coefficients.csv
        models/k2_1mm_summary.txt
        RERUN_FULL/02_Habitat/std_k2_1mm/  (predictions + metrics)
Run with the py39 interpreter.
"""
import os
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '8')
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             balanced_accuracy_score, f1_score)

warnings.filterwarnings('ignore')

BASE = os.path.abspath(os.path.expanduser(os.environ.get('LUNG_DATA_ROOT') or '~/lung_data'))
ROOT = f'{BASE}/RERUN_FULL'
PKG = os.path.dirname(os.path.abspath(__file__))
FEAT = f'{ROOT}/02_Habitat/features/habitat_features_k2_1mm.csv'
SPLIT = f'{ROOT}/00_Split/00_dataset_assignments.csv'
OUT = f'{ROOT}/02_Habitat/std_k2_1mm'
MODEL_DIR = f'{PKG}/models'
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DS_NAMES = ['Train', 'Internal_Val', 'External_Val_1', 'External_Val_2']
CLASS_NAMES = ['AAH/AIS', 'MIA', 'IAC']
PREFIXES = {'intra', 'peri3'}
MAX_SEL = 14          # 1-SE rule; fall back to 2-SE / top-14 if > MAX_SEL
N_BOOT = 2000
RNG = np.random.RandomState(42)


def rps_multi(y, P):
    K = P.shape[1]
    yoh = np.zeros_like(P)
    yoh[np.arange(len(y)), y] = 1
    return np.mean(np.sum((np.cumsum(P, 1) - np.cumsum(yoh, 1)) ** 2, 1) / (K - 1))


def kw_statistics(X, y):
    return np.array([sps.kruskal(*[X[y == c, j] for c in np.unique(y)]).statistic
                     for j in range(X.shape[1])])


def reduce_redundant(X, cols, y, tr_mask, thresh=0.90, tag=''):
    Xtr = X[tr_mask]
    kw = kw_statistics(Xtr, y[tr_mask])
    rho = pd.DataFrame(Xtr).corr(method='spearman').abs().values
    kept = []
    for i in np.argsort(-kw):
        if kept and np.max(rho[i, kept]) >= thresh:
            continue
        kept.append(int(i))
    kept = sorted(kept)
    print(f'  [{tag}] collinearity |rho|<{thresh}: {len(cols)} -> {len(kept)}',
          flush=True)
    return X[:, kept], [cols[i] for i in kept]


def lasso_select(X, y, cols, tag, se_mult=1.0):
    cv10 = StratifiedKFold(10, shuffle=True, random_state=42)
    Cs = np.logspace(-4, 0, 15)
    fold = {C: [] for C in Cs}
    for C in Cs:
        for tr_i, va_i in cv10.split(X, y):
            lr = LogisticRegression(penalty='l1', C=C, solver='saga',
                                    max_iter=2000, tol=0.01, random_state=42,
                                    class_weight='balanced')
            lr.fit(X[tr_i], y[tr_i])
            if np.all(np.abs(lr.coef_) < 1e-8):
                fold[C].append(0.5)
            else:
                fold[C].append(roc_auc_score(y[va_i], lr.predict_proba(X[va_i]),
                                             multi_class='ovr', average='macro'))
    mean_auc = np.array([np.mean(fold[C]) for C in Cs])
    se = np.array([np.std(fold[C], ddof=1) / np.sqrt(10) for C in Cs])
    best_i = int(np.argmax(mean_auc))
    thr = mean_auc[best_i] - se_mult * se[best_i]
    sel_i = min(i for i in range(len(Cs)) if mean_auc[i] >= thr)
    lr = LogisticRegression(penalty='l1', C=Cs[sel_i], solver='saga',
                            max_iter=3000, tol=0.01, random_state=42,
                            class_weight='balanced')
    lr.fit(X, y)
    nz = np.where(np.any(np.abs(lr.coef_) > 1e-8, axis=0))[0]
    print(f'  [{tag}] LASSO {se_mult}-SE C={Cs[sel_i]:.5f} -> {len(nz)} feats',
          flush=True)
    sel = [cols[i] for i in nz]
    cdf = pd.DataFrame({'Feature': sel,
                        'LASSO_Coef_class1': lr.coef_[0, nz],
                        'LASSO_Coef_class2': lr.coef_[1, nz],
                        'LASSO_Coef_class3': lr.coef_[2, nz]})
    cdf['AbsMax_Coef'] = cdf.iloc[:, 1:4].abs().max(axis=1)
    cdf = cdf.sort_values('AbsMax_Coef', ascending=False).reset_index(drop=True)
    return sel, cdf, {'C': float(Cs[sel_i]), 'se_mult': se_mult,
                      'cv_auc': float(mean_auc[sel_i]), 'n_cv': len(cols),
                      'n_sel': len(sel)}


def pool_hab(tab):
    out = []
    for c in tab.columns:
        p = c.split('_hab', 1)
        if (len(p) == 2 and p[0] in PREFIXES
                and ('_original_' in c or c.endswith('voxel_fraction'))):
            out.append(c)
    return out


def main():
    feat = pd.read_csv(FEAT)
    assign = pd.read_csv(SPLIT)
    feat['ID'] = feat.ID.astype(int)
    assign['ID'] = assign.ID.astype(int)
    df = feat.merge(assign[['ID', 'Dataset', 'Output']], on='ID', how='inner')
    print(f'Merged: {df.shape}', flush=True)

    pool_cols = pool_hab(feat)
    print(f'Feature pool (K=2 x intra/peri3): {len(pool_cols)}',
          flush=True)

    # Train-only median imputation
    keep = list(pool_cols)
    tr = df['Dataset'] == 'Train'
    med = df.loc[tr, keep].median()
    df[keep] = df[keep].fillna(med)
    sd = df.loc[tr, keep].std()
    keep = sd[sd > 1e-6].index.tolist()
    mu = df.loc[tr, keep].mean()
    sv = df.loc[tr, keep].std().replace(0, 1)
    X = ((df[keep] - mu) / sv).values
    cols = list(keep)
    y = df['Output'].values - 1
    tr_mask = df['Dataset'].values == 'Train'

    X, cols = reduce_redundant(X, cols, y, tr_mask, 0.90, 'hab_both')
    sel, cdf, linfo = lasso_select(X[tr_mask], y[tr_mask], cols, 'hab_both', 1.0)
    if len(sel) > MAX_SEL:
        sel, cdf, linfo = lasso_select(X[tr_mask], y[tr_mask], cols, 'hab_both', 2.0)
        if len(sel) > MAX_SEL:
            sel = cdf['Feature'].head(MAX_SEL).tolist()
            cdf = cdf.head(MAX_SEL).reset_index(drop=True)
    idx = [cols.index(c) for c in sel]
    lr = LogisticRegression(max_iter=2000, class_weight='balanced')
    lr.fit(X[tr_mask][:, idx], y[tr_mask])

    rows, preds = [], []
    for d in DS_NAMES:
        m = df['Dataset'].values == d
        if m.sum() == 0:
            continue
        P = lr.predict_proba(X[m][:, idx])
        yy = y[m]
        yh = P.argmax(1)
        aucs = [roc_auc_score((yy == c).astype(int), P[:, c]) for c in range(3)]
        rows.append(dict(Dataset=d, N=int(m.sum()),
                         AUC_macro=np.mean(aucs),
                         Accuracy=accuracy_score(yy, yh),
                         Balanced_acc=balanced_accuracy_score(yy, yh),
                         F1_macro=f1_score(yy, yh, average='macro',
                                          zero_division=0),
                         RPS=rps_multi(yy, P), n_features=len(sel)))
        for i in range(len(yy)):
            preds.append(dict(Dataset=d, ID=int(df['ID'].values[m][i]),
                              True_class=int(yy[i] + 1),
                              Pred_class=int(yh[i] + 1),
                              p_class1=P[i, 0], p_class2=P[i, 1],
                              p_class3=P[i, 2]))
    metrics = pd.DataFrame(rows)
    pred = pd.DataFrame(preds)

    cdf.to_csv(f'{MODEL_DIR}/final_13feature_lasso_coefficients.csv', index=False)
    pred.to_csv(f'{OUT}/habitat_predictions_k2_1mm.csv', index=False)
    metrics.round(4).to_csv(f'{OUT}/habitat_metrics_k2_1mm.csv', index=False)

    with open(f'{MODEL_DIR}/k2_1mm_summary.txt', 'w', encoding='utf-8') as f:
        f.write('K=2 TWO-CHANNEL HABITAT MODEL ON 1-mm RESAMPLED INPUTS\n')
        f.write('=' * 60 + '\n')
        f.write('Features: HU + 3x3x3 local Shannon entropy; K=2; '
                'intra + pruned peri3 (3 mm); 4 sub-regions.\n')
        f.write('Funnel: Train median imputation -> '
                'sd>1e-6 -> z-score -> Spearman |rho|<0.90 -> '
                'LASSO 10-fold 1-SE/2-SE -> balanced LR.\n\n')
        f.write(f'Funnel: {linfo}\n')
        f.write(f'Selected {len(sel)} features:\n')
        f.write(cdf[['Feature', 'AbsMax_Coef']].round(4).to_string(index=False))
        f.write('\n\nmacro AUROC:\n')
        f.write(metrics.round(4).to_string(index=False))
    print('\nmacro AUROC (K=2, 1-mm):')
    print(metrics.round(4).to_string(index=False))
    print('\nDONE ->', MODEL_DIR)


if __name__ == '__main__':
    main()
