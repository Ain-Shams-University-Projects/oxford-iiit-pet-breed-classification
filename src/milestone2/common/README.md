# Milestone 2 Stage 01: Shared classification pipeline

- `data.py` uses the original Milestone 1 splits and verifies their checksums, image order, and labels. It converts images to RGB, resizes them to 224 × 224, and applies ImageNet normalization. Random augmentation is used only for regular TRAIN runs. VAL and TEST use deterministic transforms and preserve the original sample order.
- `engine.py` provides the PyTorch training and evaluation loops, seed and device settings, and metrics. It reports mean loss, accuracy, and macro-F1 across all classes. An undefined per-class F1 contributes zero to the average. The reported time includes loading batches, running the model, and accumulating metrics.
- `training.py` selects the best checkpoint by VAL macro-F1 and keeps the earliest checkpoint on a tie. Training stops after `patience` consecutive epochs without improvement. Each epoch is logged in CSV and JSON. The `last.pt` checkpoint stores the model, optimizer, and random states so a run can resume between epochs. Use the same run settings when resuming and pass the total desired epoch count as `epochs`.
- `tiny_subset_overfit` trains a fresh model on a small, fixed subset of TRAIN with augmentation disabled. This check measures whether the model can learn those training examples.

To start an experiment, call `seed_everything` before constructing the model. Move the model to the device returned by `resolve_device` before creating the optimizer. Use `make_loader` to build the TRAIN and VAL loaders, then pass them to `fit` with a new run directory. Once model selection is final, load the weights from `best_checkpoint` before calling `evaluate` with the TEST loader.

The frozen split manifest records the original data path for provenance. The reader uses this checkout’s data/ directory by default. Set OXFORD_PET_DATA_ROOT or pass dataset_root= to use an external copy. From the project root, run the Stage 01 tests with `python -m pytest -q tests/milestone2`.
