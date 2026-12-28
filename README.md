# Code release

Reproduction code for the four final models: clinical, habitat, deep learning, fusion.

## Environment

| Component | Python | Key packages |
|---|---|---|
| Clinical / habitat / fusion | 3.9 | scikit-learn 1.6.1, PyRadiomics 3.1.0, SimpleITK 2.5.6, pandas, numpy, scipy, matplotlib |
| Deep learning | 3.10 (CUDA) | torch 2.8.0+cu128, torchvision, SimpleITK 2.5.4, nibabel 5.4.2, scikit-learn 1.7.2 |

```
pip install scikit-learn==1.6.1 pyradiomics==3.1.0 SimpleITK==2.5.6 \
            numpy pandas scipy matplotlib
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Input data

* `CT/{ID}.nii.gz`, `mask/{ID}.nii.gz` — native CT (HU) and tumour mask, same grid.
* `RERUN_FULL/00_Split/00_dataset_assignments.csv`, `00_clinical_all.csv`, `00_nodule_type.csv` — split and clinical tables. Set `LUNG_DATA_ROOT` to the directory containing your data. It defaults to `~/lung_data` in your home directory.
* Clinical features (7): `Tumor_Markers, SCG, Morphology, Air_Bronchogram, Pleural_Tag, LD_mm, CTmean`.

## Steps

Run in order.

**0. Resampling**
```
python resample_1mm.py
```
Resamples `CT/` + `mask/` to 1 × 1 × 1 mm isotropic (CT linear, outside FOV −1024 HU, int16; mask nearest-neighbour, 0/1, outside FOV 0, uint8), preserving orientation and origin; CT and mask share the same target grid. Writes `CT_1mm/`, `MASK_1mm/`, `resample_1mm_QC.csv`. Resumable.

**1. Inter-observer reproducibility screen**
Two physicians independently delineate 200 cases. Compute ICC(2,1) per feature; retain features with ICC(2,1) ≥ 0.75 for the subsequent analysis.

**2. Clinical**
```
python clinical/clinical_model.py
```
Seeded (`random_state=42`); reproduces the 7-feature RF in `clinical/models/final_hyperparameters.txt` and `final_features.txt`.

**3. Habitat (K = 2, two-channel, 1 mm)**
```
python habitat/habitat_feature_extraction.py
python habitat/habitat_model_13features.py
```
`habitat_feature_extraction.py`: two channels per voxel (HU + 3×3×3 local Shannon entropy, binWidth 25 over [−1350, 150]); one global z-score scaler and KMeans(k=2, n_init=10, random_state=0) fitted on pooled TRAIN voxels -> `habitat/models/model_k2_1mm.json` (use `--refit` to redo, `--smoke` for an 8-case dry run). Fixed H1/H2 labels (ascending centroid HU) on intra + pruned 3-mm peri3 (3 voxels), PyRadiomics Original 107 + `voxel_fraction` per sub-region (4 total) -> `RERUN_FULL/02_Habitat/features/habitat_features_k2_1mm.csv` (resumable).

`habitat_model_13features.py`: Train-only median imputation -> variance filter (sd > 1e-6) -> z-score -> Spearman |ρ| < 0.90 -> LASSO 10-fold 1-SE/2-SE -> balanced multinomial LR. Writes `habitat/models/final_13feature_lasso_coefficients.csv`, `k2_1mm_summary.txt`, and 4-cohort predictions/metrics.

**4. Deep learning**
```
python deep_learning/preprocess_64cube.py
```
Builds the tumour-centred 64³ (= 64 mm) cache from `CT_1mm/`, HU clip [−1000, 400] -> [0, 1]. The deployed ensemble uses the five checkpoints in `deep_learning/weights/model_seed{42,123,2024,3407,777}.pth`: load each with `torch.load(pth, weights_only=False)`, restore `state_dict` into `Net('r3d18')` from `deep_learning/train_r3d18.py`, average softmax over the five seeds with 8-flip TTA.

**5. Fusion**
```
python fusion/fusion_model.py
```
Weighted soft voting 0.5 clinical / 0.3 deep learning / 0.2 habitat + post-hoc temperature scaling fitted on Train (criterion RPS, cached in `fusion/models/fusion_temperature.json`).

## Layout

```
resample_1mm.py                       step 0
clinical/
  clinical_model.py
  models/final_hyperparameters.txt
  models/final_features.txt
habitat/
  habitat_feature_extraction.py
  habitat_model_13features.py
  models/model_k2_1mm.json
  models/final_13feature_lasso_coefficients.csv
  models/k2_1mm_summary.txt
deep_learning/
  preprocess_64cube.py
  train_r3d18.py
  weights/model_seed{42,123,2024,3407,777}.pth
fusion/
  fusion_model.py
  _fusion_common.py
  models/fusion_temperature.json
```

The five `.pth` checkpoints total ≈ 650 MB; push via Git LFS or deposit in Zenodo. Patient-level data are available from the corresponding author on reasonable request.
