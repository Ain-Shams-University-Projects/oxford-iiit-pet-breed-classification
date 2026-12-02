# Oxford-IIIT Pet Breed Classification

CSE480 Machine Vision — Ain Shams University, Fall 2026. Milestone 1: feature extraction, feature selection and nearest-neighbour classification of 37 pet breeds.

## Dataset and evaluation protocol

Oxford-IIIT Pet: 7,349 images; TRAIN 2,944, VAL 736, official TEST 3,669. The official trainval split is stratified by breed. Split identities are stored in `splits/`. Fit standardizers, visual vocabularies and mRMR on TRAIN only; select settings on VAL and use TEST for final reporting, not tuning. Download the dataset separately from https://www.robots.ox.ac.uk/~vgg/data/pets/.

## Source layout

```text
src/
  common/                 dataset I/O, frozen splits, metrics and K-NN
  preprocessing/          filters, contrast, resizing and ablations
  method1_handcrafted/    colour, LBP, GLCM and HOG descriptors
  method2_transformer/    frozen ImageNet Swin-Tiny features
  method3_bovw/           SIFT Bag of Visual Words
  milestone1/             concatenation, mRMR, evaluation, tables and figures
```

Generated artefacts remain outside `src`: `features/` contains cached vectors
and vocabularies, `results/` contains metrics and figures, `splits/` contains
frozen sample identities, and `configs/` contains experiment configurations.

## Environment and tests

Use Python 3.12 and the appropriate project environment. Base dependencies are listed in `requirements-s9.txt` (a frozen snapshot is in `requirements-s9-frozen.txt`); Transformer dependencies are in `requirements-method2.txt`. mRMR uses `mrmr-selection==0.2.8`. The notebook also requires pandas and a Jupyter kernel.

```powershell
python -m pip install -r requirements-s9.txt
python -m pip install mrmr-selection==0.2.8 pandas jupyter
```

For the Transformer environment use `python -m pip install -r requirements-method2.txt` with a compatible PyTorch build.

Local verification (reported by the team): 334 general tests and 13 Transformer tests passed in separate environments (347 total). Run the following with the appropriate interpreter:

```powershell
python -m pytest tests -q --ignore=tests/test_transformer_dictionary.py --ignore=tests/test_transformer_features.py
python -m pytest tests/test_transformer_dictionary.py tests/test_transformer_features.py -q
```

The general suite uses the corrected texture-test imports; ensure that local fix is committed.

## Cached data

The final TRAIN/VAL/TEST matrices and labels are prepared for Git LFS. After they are pushed, use `git lfs install` and `git lfs pull` from a clone to obtain the actual arrays. The raw dataset and intermediate SIFT descriptor cache are not intended for version control.

## Reproducible workflow

Run commands from the repository root.

### 1. Preprocessing

```powershell
python -m src.preprocessing.preview_preprocessing
python -m src.preprocessing.preview_pipeline
python -m src.preprocessing.evaluate_preprocessing_ablation --config mean_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config gaussian_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config median_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config equalize_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config stretch_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config normalize_128
python -m src.preprocessing.evaluate_preprocessing_ablation --config baseline_96
python -m src.preprocessing.evaluate_preprocessing_ablation --config baseline_64
python -m src.preprocessing.evaluate_preprocessing_ablation --config final_stretch_64
python -m src.preprocessing.summarize_preprocessing
```

The final configuration is `baseline_64`: 64x64, no filter, no contrast
transform and no per-image intensity normalisation. It was selected by VAL.

### 2. Method 1: handcrafted descriptors

```powershell
python -m src.method1_handcrafted.cache_handcrafted --output-dir features/handcrafted_final_64 --config baseline_64
python -m src.method1_handcrafted.validate_handcrafted_cache --cache-dir features/handcrafted_final_64 --report results/handcrafted_final_64/cache_validation.json
python -m src.method1_handcrafted.evaluate_families
python -m src.method1_handcrafted.evaluate_knn
python -m src.method1_handcrafted.evaluate_test
```

Final selection: all 2,640 handcrafted features with cosine 3-NN.

### 3. Method 2: frozen pretrained Transformer

```powershell
python -m src.method2_transformer.save_transformer_dictionary
python -m src.method2_transformer.cache_transformer --split train
python -m src.method2_transformer.cache_transformer --split val
python -m src.method2_transformer.cache_transformer --split test
python -m src.method2_transformer.validate_transformer_cache --split train
python -m src.method2_transformer.validate_transformer_cache --split val
python -m src.method2_transformer.validate_transformer_cache --split test
python -m src.method2_transformer.evaluate_transformer_1nn
python -m src.method2_transformer.evaluate_transformer_knn
python -m src.method2_transformer.evaluate_transformer_test
```

Backbone: `torchvision.swin_t` with `Swin_T_Weights.IMAGENET1K_V1`, frozen and
used without its classification head. Final selection: 768 features and cosine
3-NN.

### 4. Method 3: Bag of Visual Words

```powershell
python -m src.method3_bovw.cache_sift_train_descriptors
python -m src.method3_bovw.build_bovw_vocabularies
python -m src.method3_bovw.cache_bovw_train_val
python -m src.method3_bovw.evaluate_bovw_vocabularies
python -m src.method3_bovw.evaluate_bovw_knn
python -m src.method3_bovw.cache_bovw_test
python -m src.method3_bovw.evaluate_bovw_test
```

SIFT runs at 224x224. Vocabulary construction uses TRAIN only and at most 200
descriptors per image. Image histograms use nearest-word assignment and L1
normalisation. Vocabulary size is selected from `{100, 200, 500}` on VAL.

### 5. Combined features and mRMR

Run with the required cached matrices available. These commands document the experiment workflow; do not rerun TEST to tune settings.

```powershell
python -m src.milestone1.build_all_features
python -m src.milestone1.build_all_dictionary
python -m src.milestone1.evaluate_all_knn
python -m src.milestone1.evaluate_all_test
python -m src.milestone1.evaluate_missing_1nn_test
python -m src.milestone1.evaluate_mrmr
python -m src.milestone1.evaluate_mrmr_test
python -m src.milestone1.create_tables
python -m src.milestone1.create_result_figures
```

ALL concatenates 2,640 handcrafted, 768 Transformer and 200 BoVW features (3,608 total). K-NN uses uniform voting and nearest-neighbour tie breaking; VAL grid: K = 3, 5, 9, 15 with Euclidean and cosine distances. mRMR uses ANOVA F-statistic relevance divided by mean absolute Pearson redundancy, fitted on TRAIN. The classifier is frozen from the ALL VAL grid (cosine 15-NN).

## Final results (saved Milestone 1 tables)

| Feature set | Dimensions | K-NN setting | VAL accuracy | TEST accuracy | TEST macro-F1 |
|---|---:|---|---:|---:|---:|
| colour | 90 | cosine 3-NN | 12.23% | 5.72% | 5.78% |
| lbp | 170 | euclidean 9-NN | 9.78% | 6.81% | 6.81% |
| glcm | 40 | euclidean 15-NN | 8.02% | 6.16% | 6.12% |
| hog | 1764 | cosine 5-NN | 11.68% | 8.56% | 8.34% |
| pooled_hog | 576 | cosine 3-NN | 12.23% | 7.93% | 7.93% |
| all_handcrafted | 2640 | cosine 3-NN | 13.32% | 9.40% | 9.33% |
| transformer | 768 | cosine 3-NN | 90.49% | 90.13% | 89.93% |
| bovw | 200 | cosine 15-NN | 11.82% | 9.57% | 8.86% |
| ALL | 3608 | cosine 15-NN | 79.89% | 77.81% | 77.20% |

Frozen Swin-Tiny achieved the highest VAL and TEST accuracy among these configurations. The selected BoVW vocabulary has 200 words. Concatenating all features reduced accuracy relative to Swin-Tiny alone.

### mRMR results

| Selected features | VAL accuracy | TEST accuracy | Selection time (s) | Selected method |
|---:|---:|---:|---:|---|
| 20 | 78.26% | 79.12% | 24.44 | Transformer |
| 50 | 87.09% | 86.05% | 30.90 | Transformer |
| 100 | 88.04% | 88.96% | 52.18 | Transformer |

The selected count is 100 based on VAL. The additional TEST results for 20 and 50 were calculated using the saved TRAIN-selected indices and the frozen ALL classifier. All selected features belong to the Transformer. The 100-feature subset reduces dimensionality by 97.23% and improves TEST accuracy by 11.15 percentage points relative to ALL. The TEST results do not change the VAL-based decision.

## Additional handcrafted optimization

The original 64 × 64 pipeline is retained as the reference for the required Milestone 1 tables. Additional experiments investigated preprocessing, resolution, feature-family weighting and nearest-neighbour hyperparameters. The weighted experiments apply each family factor divided by the square root of its dimensionality, after TRAIN-only standardization. Family order: colour, LBP, GLCM, HOG, pooled HOG.

| Configuration | Resolution | Dimensions | Classifier | VAL accuracy | TEST accuracy |
|---|---|---:|---|---:|---:|
| Original | 64 × 64 | 2,640 | cosine 3-NN | 13.32% | 9.40% |
| Stage 1 | 64 × 64 | 2,640 | cosine 3-NN | 18.75% | 9.29% |
| Stage 2 | 96 × 96 | 5,232 | Euclidean 3-NN | 19.16% | 8.86% |

Both optimized configurations use family factors `[2, 2, 2, 1, 1]`, without filtering, contrast enhancement or per-image intensity normalization. Stage 2 screened 21 preprocessing configurations and performed 1,971 classification trials. Stage 1 TEST accuracy was 9.2941% (341/3,669) and macro-F1 was 9.1270%. Stage 2 TEST macro-F1 was 8.83%.

The validation–test accuracy gap increased from approximately 3.91 to 9.46 and 10.30 percentage points. Extensive tuning on the same validation set may have caused validation overfitting; distribution differences may also contribute. This is not proof of overfitting, and the gains were measured on VAL, not TRAIN. No additional neural-network training was performed. These experiments are reported separately rather than using TEST performance to select hyperparameters.

```powershell
python handcrafted_optimization.py --phase weights
python handcrafted_optimization.py --phase all --scope full
python handcrafted_optimization_stage2.py
```

Saved results are under `results/handcrafted_optimization/`, `results/handcrafted_optimization_stage2/`, `results/handcrafted_stage1_test/` and `results/handcrafted_tuned_96/`.

## Results and demonstration

The required CSV tables are in `results/milestone1/tables/`:

| Table | File |
|---|---|
| 1.1 Preprocessing | `table_1_1_preprocessing.csv` |
| 1.2 Feature sets | `table_1_2_feature_sets.csv` |
| 1.3 K-NN grid | `table_1_3_knn_grid.csv` |
| 1.4 mRMR | `table_1_4_mrmr.csv` |
| 1.5 Computational cost | `table_1_5_cost.csv` |

The final demonstration notebook (`notebooks/milestone1_demo_final.ipynb`, once copied into the repository) presents the five tables, preprocessing examples, individual feature methods, single-image prediction, full evaluation, mRMR and optimization analysis. Open it in VS Code with the project Jupyter kernel, or run:

```powershell
python -m jupyter notebook notebooks/milestone1_demo_final.ipynb
```

Use the cached-feature mode for a quick demonstration. Live Transformer extraction requires the Transformer dependencies and pretrained weights. The dataset and actual cached arrays must be present for complete execution. The original notebook is `notebooks/milestone1_demo.ipynb`.

## Submission checklist

- Required Table 1.4 TEST rows have been calculated and the official CSV updated locally.
- Final notebook prepared; verify Run All in the local environment.
- Verify required figures, actual feature caches and final unit tests.
- Complete the milestone PDF in `report/`, including architecture, experimental protocol, results, discussion and individual contributions.
- Commit the final files and create the `m1-final` Git tag after verification.

Milestone 2 is outside the scope of this README.
