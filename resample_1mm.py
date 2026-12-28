#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 0 (shared prerequisite for the habitat and deep-learning branches):
resample native CT + tumour mask to 1 x 1 x 1 mm isotropic spacing.

Both the habitat branch (habitat/habitat_feature_extraction.py) and the
deep-learning branch (deep_learning/preprocess_64cube.py) read the 1-mm
volumes produced here, so that the deployed pipeline matches the Methods
statement "CT images were resampled to an isotropic 1 x 1 x 1 mm spacing".

Resampling convention (identical to the original study pipeline):
  CT   : linear interpolation (order=1), HU preserved, outside FOV = -1024 HU,
         saved as int16.
  MASK : nearest-neighbour (order=0), labels 0/1, outside FOV = 0,
         saved as uint8.
  Grid : per case, from the source CT affine; spacing set to 1 mm while
         preserving orientation and origin; shape = ceil(src_shape *
         src_spacing / 1 mm). CT and MASK share the exact same target grid.

Resumable: skips cases whose CT_1mm + MASK_1mm already exist and are valid
(1 mm spacing, matching shape and affine).

Input  : CT/{ID}.nii.gz, mask/{ID}.nii.gz
         00_Split/00_dataset_assignments.csv   (column 'ID')
Output : CT_1mm/{ID}.nii.gz, MASK_1mm/{ID}.nii.gz, resample_1mm_QC.csv
Usage  : python resample_1mm.py [--workers 8]
"""
import os
import sys
import time
import traceback
import multiprocessing as mp
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import affine_transform

BASE = os.path.abspath(os.path.expanduser(os.environ.get('LUNG_DATA_ROOT') or '~/lung_data'))
CT_SRC = f'{BASE}/CT'
MK_SRC = f'{BASE}/mask'
CT_DST = f'{BASE}/CT_1mm'
MK_DST = f'{BASE}/MASK_1mm'
SPLIT = f'{BASE}/RERUN_FULL/00_Split/00_dataset_assignments.csv'
QC_CSV = f'{BASE}/resample_1mm_QC.csv'
TARGET = 1.0

for d in (CT_DST, MK_DST):
    os.makedirs(d, exist_ok=True)


def target_grid(affine, shape):
    """1-mm isotropic grid from the source CT affine (orientation preserved)."""
    A = np.asarray(affine, dtype=np.float64)
    sp = np.linalg.norm(A[:3, :3], axis=0)
    new_sp = np.array([TARGET, TARGET, TARGET])
    new_shape = tuple(int(np.ceil(s * o / t)) for s, o, t in zip(shape, sp, new_sp))
    Anew = A.copy()
    for i in range(3):
        Anew[:3, i] = A[:3, i] / sp[i] * new_sp[i]
    return Anew, new_shape, sp


def process_one(ident):
    ident = str(int(ident))
    t0 = time.time()
    ctp = os.path.join(CT_SRC, ident + '.nii.gz')
    mkp = os.path.join(MK_SRC, ident + '.nii.gz')
    ocp = os.path.join(CT_DST, ident + '.nii.gz')
    omp = os.path.join(MK_DST, ident + '.nii.gz')
    rec = {'ID': int(ident), 'status': 'error', 'error': ''}
    if not (os.path.exists(ctp) and os.path.exists(mkp)):
        rec['error'] = 'source CT or MASK missing'
        return rec
    try:
        ct = nib.load(ctp)
        mk = nib.load(mkp)
        Ca = np.asarray(ct.affine, dtype=np.float64)
        Ma = np.asarray(mk.affine, dtype=np.float64)
        rec['affine_match'] = int(np.allclose(Ca, Ma))
        ct_arr = np.asarray(ct.dataobj, dtype=np.float32)
        mk_arr = np.asarray(mk.dataobj)
        rec['src_ct_shape'] = 'x'.join(map(str, ct_arr.shape))
        rec['src_mk_shape'] = 'x'.join(map(str, mk_arr.shape))
        Anew, new_shape, sp = target_grid(Ca, ct_arr.shape)
        rec['src_spacing'] = '/'.join(f'{x:.4f}' for x in sp)
        rec['dst_shape'] = 'x'.join(map(str, new_shape))
        rec['dst_spacing'] = '1.0000/1.0000/1.0000'

        M = np.linalg.inv(Ca).dot(Anew)
        matrix, offset = M[:3, :3], M[:3, 3]

        ct_out = affine_transform(ct_arr, matrix, offset=offset,
                                  output_shape=new_shape, order=1,
                                  mode='constant', cval=-1024.0,
                                  prefilter=False)
        ct_out = np.rint(ct_out).astype(np.int16)
        mk_out = affine_transform(mk_arr, matrix, offset=offset,
                                  output_shape=new_shape, order=0,
                                  mode='constant', cval=0, prefilter=False)
        mk_out = (mk_out > 0).astype(np.uint8)

        rec['mk_vox_before'] = int(np.count_nonzero(mk_arr))
        rec['mk_vox_after'] = int(np.count_nonzero(mk_out))
        rec['volume_ratio'] = round(
            float(rec['mk_vox_after'] / max(rec['mk_vox_before'], 1)), 4)
        if rec['mk_vox_after'] < 5:
            rec['status'] = 'warning_tiny_mask'

        ct_img = nib.Nifti1Image(ct_out, Anew)
        ct_img.header.set_zooms((TARGET, TARGET, TARGET))
        nib.save(ct_img, ocp)
        mk_img = nib.Nifti1Image(mk_out, Anew)
        mk_img.header.set_zooms((TARGET, TARGET, TARGET))
        nib.save(mk_img, omp)
        if rec['status'] != 'warning_tiny_mask':
            rec['status'] = 'ok'
        rec['seconds'] = round(time.time() - t0, 2)
        del ct_arr, mk_arr, ct_out, mk_out
        return rec
    except Exception as e:
        rec['error'] = (str(e) or repr(e))[:200]
        rec['seconds'] = round(time.time() - t0, 2)
        rec['trace'] = traceback.format_exc()[-500:]
        return rec


def valid_done(ident):
    ocp = os.path.join(CT_DST, ident + '.nii.gz')
    omp = os.path.join(MK_DST, ident + '.nii.gz')
    if not (os.path.exists(ocp) and os.path.exists(omp)):
        return False
    try:
        a, b = nib.load(ocp), nib.load(omp)
        return (a.shape == b.shape and
                np.allclose(np.linalg.norm(a.affine[:3, :3], axis=0),
                            TARGET, atol=0.01) and
                np.allclose(a.affine, b.affine))
    except Exception:
        return False


def main():
    ids = sorted(set(int(x) for x in pd.read_csv(SPLIT)['ID']))
    print(f'dataset unique IDs = {len(ids)}', flush=True)

    old = {}
    if os.path.exists(QC_CSV):
        try:
            q = pd.read_csv(QC_CSV, dtype={'ID': int})
            old = {int(r.ID): r.to_dict() for _, r in q.iterrows()}
        except Exception:
            pass
    ok_ids = {i for i in ids if valid_done(str(i))}
    todo = [i for i in ids if i not in ok_ids]
    print(f'already valid = {len(ok_ids)}, to process = {len(todo)}', flush=True)
    if not todo:
        print('nothing to do', flush=True)
        return

    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f'workers = {n_workers}', flush=True)
    results, t0 = [], time.time()
    with mp.Pool(n_workers) as pool:
        for n, rec in enumerate(pool.imap_unordered(process_one, todo, chunksize=1), 1):
            results.append(rec)
            if n % 50 == 0 or n == len(todo):
                elapsed = time.time() - t0
                eta = elapsed / n * (len(todo) - n)
                nf = sum(1 for r in results if str(r['status']).startswith('ok'))
                print(f'{n}/{len(todo)} ok={nf} elapsed={elapsed/60:.1f}min '
                      f'ETA={eta/60:.1f}min', flush=True)

    keep_cols = ['ID', 'affine_match', 'src_ct_shape', 'src_mk_shape',
                 'src_spacing', 'dst_shape', 'dst_spacing',
                 'mk_vox_before', 'mk_vox_after', 'volume_ratio',
                 'seconds', 'status', 'error']
    newq = pd.DataFrame(results)
    for c in keep_cols:
        if c not in newq.columns:
            newq[c] = ''
    newq = newq[keep_cols]
    if old:
        olddf = pd.DataFrame(list(old.values()))
        for c in keep_cols:
            if c not in olddf.columns:
                olddf[c] = ''
        olddf = olddf[olddf.ID.isin(ok_ids)]
        combined = pd.concat([olddf[keep_cols], newq], ignore_index=True)
    else:
        combined = newq
    combined = combined.drop_duplicates('ID', keep='last').sort_values('ID')
    combined.to_csv(QC_CSV, index=False)
    print(f'QC saved: {len(combined)} rows -> {QC_CSV}', flush=True)
    print('status counts:', combined.status.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    main()
