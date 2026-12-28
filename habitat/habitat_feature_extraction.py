# -*- coding: utf-8 -*-
"""
STEP 2: K=2 two-channel habitat feature extraction on 1 x 1 x 1 mm volumes
===========================================================================
Input CT/MASK are the 1 x 1 x 1 mm isotropic volumes produced by
../resample_1mm.py (so the 3-mm peritumoural ring = 3 voxels).

HABITAT DEFINITION (matches the deployed K=2 mainline):
  * clustering input  : TWO channels per voxel -- HU and local Shannon entropy
                        of the 3x3x3 cube (HU discretised with binWidth 25 over
                        the lung window [-1350, 150]).
  * both channels are z-scored with ONE global scaler fitted on the pooled
    TRAIN voxels (intra + pruned peri3), so the two channels enter KMeans with
    equal weight.
  * K = 2 clusters, KMeans(n_init=10, random_state=0) on a <=2,000,000-voxel
    subsample of the pooled TRAIN voxels; habitat labels H1/H2 are re-ordered
    by ascending centroid HU (H1 = low-density, H2 = high-density).
  * compartments      : intratumoural (intra) + 3-mm peritumoural ring (peri3)
                        using true Euclidean distance (scipy EDT with sampling
                        = voxel spacing = 1 mm).  The ring is intersected with
                        a local lung mask (HU < -400 -> closing -> fill holes
                        -> components touching the tumour -> fill holes) to
                        remove chest wall / mediastinum / bone, following
                        standard habitat practice.
  * per sub-region    : PyRadiomics Original 107 features (binWidth=25,
                        normalize=False) + n_voxels + voxel_fraction;
                        sub-regions with < MIN_VOX (=10) voxels are skipped.

Phase A  : fit the global two-channel scaler + K=2 KMeans on pooled TRAIN
           voxels, save to models/model_k2_1mm.json (or --refit to redo).
Phase B  : assign fixed habitat labels to every patient (all 4 cohorts) and
           extract radiomics for intra_hab1/2 and peri3_hab1/2.

Output -> habitat/models/model_k2_1mm.json   (Phase A: K=2 1-mm model)
          RERUN_FULL/02_Habitat/features/habitat_features_k2_1mm.csv
                                              (Phase B: feature table)
Run with the py39 interpreter (PyRadiomics v3.1.0, SimpleITK 2.5.6).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, csv, time, warnings
import numpy as np
import pandas as pd
import SimpleITK as sitk
import multiprocessing as mp
from scipy import ndimage
from sklearn.cluster import KMeans

if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    _dll_dir = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_dll_dir):
        _dll_handle = os.add_dll_directory(_dll_dir)
warnings.filterwarnings('ignore')
import logging
logging.disable(logging.WARNING)
logging.getLogger('radiomics').setLevel(logging.ERROR)
from radiomics import featureextractor

BASE = os.path.abspath(os.path.expanduser(os.environ.get('LUNG_DATA_ROOT') or '~/lung_data'))
SPLIT = f'{BASE}/RERUN_FULL/00_Split/00_dataset_assignments.csv'
OUT = f'{BASE}/RERUN_FULL/02_Habitat'
FEAT_DIR = f'{OUT}/features'
# Inputs are the 1 x 1 x 1 mm isotropic volumes produced by ../resample_1mm.py
CT_DIR, MASK_DIR = f'{BASE}/CT_1mm', f'{BASE}/MASK_1mm'
os.makedirs(FEAT_DIR, exist_ok=True)

K = 2
PAD_MM = 15.0
RING_MM = 3.0
PREFIXES = ['intra', 'peri3']
BINW, HU_LO, HU_HI, WIN = 25.0, -1350.0, 150.0, 3
AIR_HU = -400.0
MIN_VOX = 10
FIT_SUB = 2_000_000     # subsample cap for KMeans fitting
SEED = 0
KMEANS_NINIT = 10
N_WORKERS = 8

PKG = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = f'{PKG}/models'
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = f'{MODEL_DIR}/model_k2_1mm.json'
FPATH = f'{FEAT_DIR}/habitat_features_k2_1mm.csv'

# The 107 PyRadiomics Original features (fixed schema, identical to the
# mainline 10c_extract_cap.py / features_long.csv).
RAD107 = [
    'original_firstorder_10Percentile', 'original_firstorder_90Percentile',
    'original_firstorder_Energy', 'original_firstorder_Entropy',
    'original_firstorder_InterquartileRange', 'original_firstorder_Kurtosis',
    'original_firstorder_Maximum', 'original_firstorder_Mean',
    'original_firstorder_MeanAbsoluteDeviation', 'original_firstorder_Median',
    'original_firstorder_Minimum', 'original_firstorder_Range',
    'original_firstorder_RobustMeanAbsoluteDeviation',
    'original_firstorder_RootMeanSquared', 'original_firstorder_Skewness',
    'original_firstorder_TotalEnergy', 'original_firstorder_Uniformity',
    'original_firstorder_Variance',
    'original_glcm_Autocorrelation', 'original_glcm_ClusterProminence',
    'original_glcm_ClusterShade', 'original_glcm_ClusterTendency',
    'original_glcm_Contrast', 'original_glcm_Correlation',
    'original_glcm_DifferenceAverage', 'original_glcm_DifferenceEntropy',
    'original_glcm_DifferenceVariance', 'original_glcm_Id',
    'original_glcm_Idm', 'original_glcm_Idmn', 'original_glcm_Idn',
    'original_glcm_Imc1', 'original_glcm_Imc2',
    'original_glcm_InverseVariance', 'original_glcm_JointAverage',
    'original_glcm_JointEnergy', 'original_glcm_JointEntropy',
    'original_glcm_MCC', 'original_glcm_MaximumProbability',
    'original_glcm_SumAverage', 'original_glcm_SumEntropy',
    'original_glcm_SumSquares',
    'original_gldm_DependenceEntropy',
    'original_gldm_DependenceNonUniformity',
    'original_gldm_DependenceNonUniformityNormalized',
    'original_gldm_DependenceVariance',
    'original_gldm_GrayLevelNonUniformity', 'original_gldm_GrayLevelVariance',
    'original_gldm_HighGrayLevelEmphasis',
    'original_gldm_LargeDependenceEmphasis',
    'original_gldm_LargeDependenceHighGrayLevelEmphasis',
    'original_gldm_LargeDependenceLowGrayLevelEmphasis',
    'original_gldm_LowGrayLevelEmphasis',
    'original_gldm_SmallDependenceEmphasis',
    'original_gldm_SmallDependenceHighGrayLevelEmphasis',
    'original_gldm_SmallDependenceLowGrayLevelEmphasis',
    'original_glrlm_GrayLevelNonUniformity',
    'original_glrlm_GrayLevelNonUniformityNormalized',
    'original_glrlm_GrayLevelVariance',
    'original_glrlm_HighGrayLevelRunEmphasis', 'original_glrlm_LongRunEmphasis',
    'original_glrlm_LongRunHighGrayLevelEmphasis',
    'original_glrlm_LongRunLowGrayLevelEmphasis',
    'original_glrlm_LowGrayLevelRunEmphasis', 'original_glrlm_RunEntropy',
    'original_glrlm_RunLengthNonUniformity',
    'original_glrlm_RunLengthNonUniformityNormalized',
    'original_glrlm_RunPercentage', 'original_glrlm_RunVariance',
    'original_glrlm_ShortRunEmphasis',
    'original_glrlm_ShortRunHighGrayLevelEmphasis',
    'original_glrlm_ShortRunLowGrayLevelEmphasis',
    'original_glszm_GrayLevelNonUniformity',
    'original_glszm_GrayLevelNonUniformityNormalized',
    'original_glszm_GrayLevelVariance',
    'original_glszm_HighGrayLevelZoneEmphasis',
    'original_glszm_LargeAreaEmphasis',
    'original_glszm_LargeAreaHighGrayLevelEmphasis',
    'original_glszm_LargeAreaLowGrayLevelEmphasis',
    'original_glszm_LowGrayLevelZoneEmphasis',
    'original_glszm_SizeZoneNonUniformity',
    'original_glszm_SizeZoneNonUniformityNormalized',
    'original_glszm_SmallAreaEmphasis',
    'original_glszm_SmallAreaHighGrayLevelEmphasis',
    'original_glszm_SmallAreaLowGrayLevelEmphasis',
    'original_glszm_ZoneEntropy', 'original_glszm_ZonePercentage',
    'original_glszm_ZoneVariance',
    'original_ngtdm_Busyness', 'original_ngtdm_Coarseness',
    'original_ngtdm_Complexity', 'original_ngtdm_Contrast',
    'original_ngtdm_Strength',
    'original_shape_Elongation', 'original_shape_Flatness',
    'original_shape_LeastAxisLength', 'original_shape_MajorAxisLength',
    'original_shape_Maximum2DDiameterColumn',
    'original_shape_Maximum2DDiameterRow',
    'original_shape_Maximum2DDiameterSlice',
    'original_shape_Maximum3DDiameter', 'original_shape_MeshVolume',
    'original_shape_MinorAxisLength', 'original_shape_Sphericity',
    'original_shape_SurfaceArea', 'original_shape_SurfaceVolumeRatio',
    'original_shape_VoxelVolume',
]
assert len(RAD107) == 107

MODEL = None
FIELDS = None


# ------------------------------------------------------------------ image
def load_case(pid):
    """Read 1-mm CT + tumour mask, crop to bbox + PAD_MM."""
    cp, mkp = f'{CT_DIR}/{pid}.nii.gz', f'{MASK_DIR}/{pid}.nii.gz'
    if not (os.path.exists(cp) and os.path.exists(mkp)):
        return None
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(cp)
        reader.ReadImageInformation()
        spacing = reader.GetSpacing()
        m_full = sitk.GetArrayFromImage(sitk.ReadImage(mkp)) > 0
        if m_full.sum() < 4:
            return None
        c = np.where(m_full)
        pad = int(np.ceil(PAD_MM / min(spacing))) + 2
        z0, z1 = max(0, c[0].min() - pad), min(m_full.shape[0], c[0].max() + 1 + pad)
        y0, y1 = max(0, c[1].min() - pad), min(m_full.shape[1], c[1].max() + 1 + pad)
        x0, x1 = max(0, c[2].min() - pad), min(m_full.shape[2], c[2].max() + 1 + pad)
        tumor = m_full[z0:z1, y0:y1, x0:x1]
        reader.SetExtractSize([int(x1 - x0), int(y1 - y0), int(z1 - z0)])
        reader.SetExtractIndex([int(x0), int(y0), int(z0)])
        ct_img = reader.Execute()
        ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
        if ct.shape != tumor.shape:
            return None
        return dict(ct_img=ct_img, ct=ct, tumor=tumor,
                    sp=np.array(spacing[::-1], float))
    except Exception:
        return None


def local_entropy(ct):
    """Shannon entropy of HU-bin histogram in a 3x3x3 cube (float32)."""
    L = np.floor((np.clip(ct, HU_LO, HU_HI) - HU_LO) / BINW).astype(np.int16)
    H = np.zeros(ct.shape, np.float32)
    for cval in np.unique(L):
        p = ndimage.uniform_filter((L == cval).astype(np.float32),
                                   size=WIN, mode='reflect')
        m = p > 1e-12
        H[m] -= p[m] * np.log2(p[m])
    return H


def ring_edt(tumor, sp, mm):
    """True-millimetre EDT ring: 0 < distance <= mm outside the tumour."""
    dist = ndimage.distance_transform_edt(~tumor, sampling=tuple(sp))
    return (~tumor) & (dist > 0) & (dist <= mm)


def lung_local(ct, tumor):
    """Local lung mask (bool) or None if it fails."""
    air = ct < AIR_HU
    if not air.any():
        return None
    closed = ndimage.binary_closing(air, iterations=2)
    filled = ndimage.binary_fill_holes(closed)
    lab, n = ndimage.label(filled)
    if n == 0:
        return None
    near = ndimage.binary_dilation(tumor, iterations=2)
    ids = np.unique(lab[near])
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None
    lung = np.isin(lab, ids)
    return ndimage.binary_fill_holes(lung)


def pruned_ring(ct, tumor, sp, mm):
    """Ring intersected with the local lung; returns (ring, pruned_fraction)."""
    r = ring_edt(tumor, sp, mm)
    lung = lung_local(ct, tumor)
    if lung is None:
        return r, 0.0
    rp = r & lung
    if rp.sum() < max(3, 0.05 * r.sum()):
        return r, 0.0
    return rp, 1.0 - rp.sum() / max(1, r.sum())


def assign_labels(ct, ent, region, model):
    """Nearest global cluster centre on (HU, entropy) for voxels in `region`.

    Returns int8 array (full shape) with values -1 outside region / 0..k-1.
    """
    out = np.full(ct.shape, -1, np.int8)
    if not region.any():
        return out
    hu = ct[region].astype(np.float64)
    en = ent[region].astype(np.float64)
    X = (np.column_stack([hu, en]) - model['mu']) / model['sd']
    cz = np.asarray(model['centres_z'], float)
    d = ((X[:, None, :] - cz[None, :, :]) ** 2).sum(2)
    lab = np.asarray(model['remap'], int)[np.argmin(d, axis=1)]
    out[region] = lab
    return out


def two_channel(ct, ent, region):
    """Full (uncapped) (HU, entropy) voxels inside region."""
    if not region.any():
        return (np.array([]), np.array([]))
    hu = ct[region].astype(np.float32)
    en = ent[region].astype(np.float32)
    return hu, en


def build_extractor():
    ex = featureextractor.RadiomicsFeatureExtractor()
    ex.enableAllFeatures()
    ex.enableImageTypes(Original={})
    ex.settings['binWidth'] = 25
    ex.settings['normalize'] = False
    ex.settings['label'] = 1
    ex.settings['geometryTolerance'] = 1e-3
    ex.settings['minimumROIDimensions'] = 1
    return ex


def build_fields(k):
    fields = ['ID']
    for pref in PREFIXES:
        fields.append(f'{pref}_n_voxels')
        for h in range(1, k + 1):
            fields.append(f'{pref}_hab{h}_n_voxels')
            fields.append(f'{pref}_hab{h}_voxel_fraction')
            for r in RAD107:
                fields.append(f'{pref}_hab{h}_{r}')
    fields.append('peri3_pruned_frac')
    return fields


def _init_worker(model, fields):
    global MODEL, FIELDS
    MODEL, FIELDS = model, fields


def extract_region(ct_img, ct, ent, region, prefix, ex, k):
    out = {f'{prefix}_n_voxels': int(region.sum())}
    lab = assign_labels(ct, ent, region, MODEL)
    for h in range(k):
        sel = (lab == h)
        nv = int(sel.sum())
        out[f'{prefix}_hab{h+1}_n_voxels'] = nv
        out[f'{prefix}_hab{h+1}_voxel_fraction'] = nv / max(1, int(region.sum()))
        if nv < MIN_VOX:
            continue
        sub = np.zeros(region.shape, np.uint8)
        sub[sel] = 1
        mi = sitk.GetImageFromArray(sub)
        mi.CopyInformation(ct_img)
        try:
            res = ex.execute(ct_img, mi)
        except Exception:
            continue
        for kk, vv in res.items():
            if kk.startswith('diagnostic'):
                continue
            try:
                out[f'{prefix}_hab{h+1}_{kk}'] = float(vv)
            except Exception:
                out[f'{prefix}_hab{h+1}_{kk}'] = np.nan
    return out


def worker(pid):
    try:
        got = load_case(pid)
        if got is None:
            return None
        ct_img, ct, tumor, sp = got['ct_img'], got['ct'], got['tumor'], got['sp']
        ent = local_entropy(ct)
        ex = build_extractor()
        k = MODEL['k']
        row = {'ID': int(pid)}
        row.update(extract_region(ct_img, ct, ent, tumor, 'intra', ex, k))
        ring, pruned = pruned_ring(ct, tumor, sp, RING_MM)
        row.update(extract_region(ct_img, ct, ent, ring, 'peri3', ex, k))
        row['peri3_pruned_frac'] = pruned
        return row
    except Exception:
        return None


# --------------------------------------------------------------- Phase A
def sample_two_channel(pid):
    """Full (uncapped) (HU, entropy) voxels for intra + pruned peri3 of one patient."""
    got = load_case(pid)
    if got is None:
        return None
    ct, tumor, sp = got['ct'], got['tumor'], got['sp']
    ent = local_entropy(ct)
    ring, _ = pruned_ring(ct, tumor, sp, RING_MM)
    if ring.sum() < 3:
        return None
    ih, ie = two_channel(ct, ent, tumor)
    ph, pe = two_channel(ct, ent, ring)
    return ih, ie, ph, pe


def fit_model(train_pids):
    """Phase A: full-inclusion pooled TRAIN two-channel scaler + K=2 KMeans (cap=None)."""
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    Ih, Ie, Ph, Pe = [], [], [], []
    with mp.Pool(N_WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(sample_two_channel, train_pids,
                                                    chunksize=8), 1):
            if res is None:
                continue
            ih, ie, ph, pe = res
            if ih.size:
                Ih.append(ih); Ie.append(ie)
            if ph.size:
                Ph.append(ph); Pe.append(pe)
            if i % 300 == 0:
                print(f'  pooled {i}/{len(train_pids)} train patients '
                      f'({time.time()-t0:.0f}s)', flush=True)
    ih, ie = np.concatenate(Ih), np.concatenate(Ie)
    ph, pe = np.concatenate(Ph), np.concatenate(Pe)
    X = np.column_stack([np.concatenate([ih, ph]),
                         np.concatenate([ie, pe])]).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    Zf = Z[rng.choice(Z.shape[0], FIT_SUB, replace=False)] \
        if Z.shape[0] > FIT_SUB else Z
    km = KMeans(n_clusters=K, n_init=KMEANS_NINIT,
                random_state=SEED).fit(Zf)
    cz = km.cluster_centers_
    c_raw = cz * sd + mu
    order = np.argsort(c_raw[:, 0])
    remap = np.empty(K, int)
    remap[order] = np.arange(K)
    Hc = c_raw[order]
    print(f'Pooled {Z.shape[0]:,} FULL (uncapped) voxels from '
          f'{len(train_pids)} TRAIN patients; '
          f'fit subsample {Zf.shape[0]:,} ({time.time()-t0:.0f}s)', flush=True)
    for h in range(K):
        print(f'  H{h+1}: HU {Hc[h,0]:.1f}, entropy {Hc[h,1]:.3f}', flush=True)
    model = dict(k=K, cap=None, seed=SEED, fit_sub=int(Zf.shape[0]),
                 fit_patients=int(len(train_pids)),
                 mu=mu.tolist(), sd=sd.tolist(),
                 centres_z_native=cz.tolist(),
                 centres_raw_hordered=Hc.tolist(),
                 remap_native_to_H=remap.tolist(),
                 ring_mm=RING_MM, spacing_mm=1.0)
    with open(MODEL_PATH, 'w') as f:
        json.dump(model, f, indent=2)
    print(f'Saved {MODEL_PATH}', flush=True)
    return model


def load_model():
    with open(MODEL_PATH) as f:
        model = json.load(f)
    model['mu'] = np.array(model['mu'])
    model['sd'] = np.array(model['sd'])
    model['centres_z'] = np.array(model['centres_z_native'])
    model['remap'] = np.array(model['remap_native_to_H'], int)
    return model


def main():
    assign = pd.read_csv(SPLIT)
    train_pids = assign.loc[assign.Dataset == 'Train', 'ID'].astype(str).tolist()
    pids = assign['ID'].astype(str).tolist()
    smoke = '--smoke' in sys.argv

    if os.path.exists(MODEL_PATH) and '--refit' not in sys.argv:
        model = load_model()
        print('Loaded existing K=2 1-mm model: '
              + json.dumps(model['centres_raw_hordered']))
    else:
        print('Phase A: fitting global two-channel scaler + K=2 KMeans on TRAIN')
        fit_model(train_pids)
        model = load_model()

    global MODEL
    MODEL = model
    k = MODEL['k']
    fields = build_fields(k)

    if smoke:
        print(f'SMOKE TEST ({len(pids[:8])} patients)')
        for pid in pids[:8]:
            row = worker(pid)
            if row is None:
                print(f'  {pid}: FAILED')
                continue
            fr = [round(row.get(f'intra_hab{i}_voxel_fraction', -1), 3)
                  for i in range(1, k + 1)]
            print(f'  {pid}: cols={len(row)} intra fracs={fr}')
        print('SMOKE DONE')
        return

    done = set()
    if os.path.exists(FPATH):
        old = pd.read_csv(FPATH, usecols=['ID'])
        with open(FPATH, newline='') as f:
            hdr = next(csv.reader(f))
        if hdr == fields:
            done = set(old.ID.astype(str))
            print(f'resume: {len(done)} cases already done', flush=True)
        else:
            os.replace(FPATH, FPATH + '.incomplete')
    todo = [i for i in pids if i not in done]
    print(f'\nPhase B: extracting {len(todo)} patients ({k} habitats, '
          f'{len(fields)} columns), {N_WORKERS} workers', flush=True)
    t0, out = time.time(), []
    with open(FPATH, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if not done:
            w.writeheader()
        with mp.Pool(N_WORKERS, initializer=_init_worker,
                     initargs=(model, fields)) as pool:
            for i, res in enumerate(pool.imap_unordered(worker, todo,
                                                        chunksize=8), 1):
                if res is not None:
                    w.writerow(res)
                    out.append(res['ID'])
                if i % 500 == 0:
                    f.flush()
                    el = time.time() - t0
                    print(f'  {i}/{len(todo)} ok={len(out)} '
                          f'({el:.0f}s, {el/max(i,1):.2f} s/case)', flush=True)
    print(f'done: {len(done)+len(out)} cases -> {FPATH} '
          f'({time.time()-t0:.0f}s)', flush=True)
    d = pd.read_csv(FPATH)
    for pref in PREFIXES:
        for h in range(1, k + 1):
            col = f'{pref}_hab{h}_voxel_fraction'
            if col in d:
                print(f'{col}: median {d[col].median():.3f}', flush=True)


if __name__ == '__main__':
    main()
