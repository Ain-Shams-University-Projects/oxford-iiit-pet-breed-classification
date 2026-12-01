# Oxford-IIIT Pet Breed Classification

CSE480 Machine Vision project for 37-class pet-breed classification.

## Source layout

```text
src/
  common/                 dataset I/O, frozen splits, metrics and K-NN
  preprocessing/          filters, contrast, resizing and ablations
  method1_handcrafted/    colour, LBP, GLCM and HOG descriptors
  method2_transformer/    frozen ImageNet Swin-Tiny features
  method3_bovw/           SIFT Bag of Visual Words
```

Generated artefacts remain outside `src`: `features/` contains cached vectors
and vocabularies, `results/` contains metrics and figures, `splits/` contains
frozen sample identities, and `configs/` contains experiment configurations.

## Environment and tests

Activate the project environment, then run:

```powershell
python -m pytest -q
```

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

## Final results

| Method | VAL accuracy | TEST accuracy | TEST macro-F1 |
|---|---:|---:|---:|
| Handcrafted + cosine 3-NN | 13.32% | 9.40% | 9.33% |
| Frozen Swin-Tiny + cosine 3-NN | **90.49%** | **90.13%** | **89.93%** |
| SIFT BoVW + cosine 3-NN | 11.55% | 6.87% | 6.65% |

TEST is used only after preprocessing, features and classifiers are frozen
using VAL.
