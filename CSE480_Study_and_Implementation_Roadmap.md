# CSE480 Machine Vision, Fall 2026: Complete Study and Implementation Roadmap

Reviewed on 26 October 2026. Written in English. Dataset download is already complete.

This roadmap covers the five-page Ain Shams University project description: both milestones, every numbered results table, every required figure category, reports, repository structure, demonstration, individual assessment, and reproducibility. The source PDF was read in full and all five rendered pages were inspected. Installation and API guidance were checked against official documentation and maintainer sources linked below. These are documented installation instructions, not a claim that the proposed environment or project experiments have been executed on your computer.

**Status and scope:** The only implementation status established by the conversation is that the dataset is downloaded. Its local contents, your hardware, completed code, measured results, and course deadlines have not been inspected. The PDF contains no Week 10 date, deadline, or separate Week 10 deliverable. The Week 10 section below is therefore a proposed readiness checkpoint, not an official course schedule.

**Reading convention:** “Required” describes the assignment. “Recommended” identifies an implementation decision you can change while preserving the requirements. “Clarify” identifies an unresolved course rule. Recommendations must not be presented in the report as instructions from the instructor.

## 1. What the project requires

| Source | Requirements covered in this roadmap |
|---|---|
| Page 1 | Eight learning outcomes; Oxford-IIIT Pet; 37 breeds; official trainval/test partition; breed-stratified TRAIN/VAL; saved indices; TRAIN-only fitting; no TEST-based decisions. |
| Page 2 | Preprocessing experiments; all handcrafted descriptor families; frozen pretrained transformer; SIFT/BoVW; three methods plus ALL; matrices, labels, dictionary, extraction times. |
| Page 3 | Library mRMR; NumPy 1-NN/K-NN; required grids; Tables 1.1–1.5; seven required figure categories. |
| Page 4 | Three advanced classifiers; controlled training comparison; winner-only random search; semantic segmentation; Mask R-CNN; Tables 2.1–2.4. |
| Page 5 | Five Milestone 2 figure categories; team of five; individual marks; repository directories; tags; two PDF reports and all report sections; demonstration notebook; oral assessment. |

The captions “Table 1.6: Milestone 1 tables” and “Table 2.5: Milestone 2 tables” label the two requirement-summary tables in the handout. Their rows request five results tables, 1.1–1.5, and four results tables, 2.1–2.4. They do not define two additional experimental tables. Preserve the row numbering in your reports and confirm any instructor-specific numbering preference.

The eight learning outcomes are addressed by studying and implementing: preprocessing justification; from-scratch colour/LBP/GLCM/HOG; transformer embeddings and BoVW; interpretable mRMR; from-scratch neighbours and VAL grid search; fair deep classifier training; both segmentation tasks; fixed splits, seeds, and honest cost measurement.

## 2. Study roadmap: what to understand before each implementation stage

Study the foundations before writing the corresponding component. You can start data and repository work while completing later deep-learning study; you do not need to postpone all implementation until every topic is mastered.

| Step and title | What to study and understand | Evidence that you are ready |
|---|---|---|
| S1. Translate the specification into experiments | Classification versus semantic versus instance segmentation; all mandatory outputs; distinction between permitted libraries and required original code. | Explain the complete project and trace every requirement to an experiment or deliverable. |
| S2. Build Python and NumPy fluency | Arrays, broadcasting, vectorization, indexing, floating-point precision, file handling, functions, modules, JSON, plotting, unit tests, Git, notebooks. | Implement vectorized distances and save/reload a matrix without losing row or column identity. |
| S3. Understand image representations | RGB versus OpenCV BGR; grayscale; HSV ranges; uint8 versus floating point; channel order; image size versus tensor shape; resizing and interpolation. | Trace an image through every pipeline with explicit shape, range, and colour convention. |
| S4. Understand the dataset and annotations | Breed labels, species labels, official lists, trimaps, head boxes versus full-pet masks, fixed sample identity across tasks. | Explain why the project has 37 classification labels, three semantic labels, and one foreground detection label. |
| S5. Learn experimental design and leakage prevention | TRAIN fitting, VAL selection, TEST reporting; stratification; ablations; seeds; model selection bias; fair compute budgets. | Identify leakage in a scaler fitted on all data, a vocabulary fitted on VAL, or a model chosen from TEST accuracy. |
| S6. Learn preprocessing mathematics | Mean/Gaussian/median filtering; padding; kernels; histograms and cumulative distributions; equalization; stretching; per-image normalization; resolution effects. | Hand-calculate a tiny example and explain expected changes to colour, texture, and gradients. |
| S7. Learn colour features | Channel moments, standard deviation, skewness, kurtosis, histogram bins, normalization, hue circularity, degenerate channels. | State the formula, units, dimensions, and edge-case policy of each output column. |
| S8. Learn texture features | LBP neighbourhoods and interpolation; uniform patterns and mapping conventions; spatial histograms; GLCM quantization, offsets, normalization and statistics. | Derive a tiny LBP code and GLCM by hand; explain constant-image correlation and zero-probability entropy terms. |
| S9. Learn HOG | Gradients, unsigned/signed orientation, weighted bins, cells, overlapping blocks, block normalization, pooling and dimension formulas. | Predict feature length before execution and explain how pooling changes spatial information. |
| S10. Learn frozen transformer extraction | Patch/window representations, hierarchical features, pooling, classification-head removal, pretrained weight transforms, evaluation mode and disabled gradients. | Identify exactly which tensor becomes the one-vector-per-image embedding. |
| S11. Learn SIFT and BoVW | Keypoints, local 128-dimensional SIFT descriptors, descriptor sampling, k-means, nearest-centre assignment, L1 histograms, empty-descriptor cases. | Explain why vocabulary fitting uses TRAIN only and how vocabulary size differs from neighbour count. |
| S12. Learn mRMR | Relevance versus redundancy; greedy selection; ratio versus difference; implementation-dependent measures; ranked column selection; runtime and memory. | Explain the actual chosen library implementation rather than assuming all mRMR packages use mutual information. |
| S13. Learn nearest-neighbour classification | TRAIN-based standardization, Euclidean/cosine distance, uniform voting, ties, partial sorting, batching, zero vectors and constant columns. | Pass small hand-worked neighbour and voting tests without using a library neighbour classifier. |
| S14. Learn classification evaluation and cost | Accuracy, macro-F1 across 37 labels, confusion matrices, VAL grids, inference versus extraction time, model and feature storage, measurement methodology. | Reconstruct metrics from saved predictions and explain which part of a pipeline each timing includes. |
| S15. Learn PyTorch training and transfer learning | Datasets/loaders, devices, autograd, training/evaluation mode, optimizers, cross-entropy, augmentation, freezing, BatchNorm/dropout, checkpoints, early stopping. | Write and debug a training/evaluation loop and overfit a tiny TRAIN-only subset. |
| S16. Learn the three classifier architectures and search | Convolutions, residual/mobile blocks, attention and shifted windows, ConvNeXt or another third architecture; common training budgets; random-search distributions. | Draw each network and define a bounded, reproducible search over at least five real hyperparameters. |
| S17. Learn semantic segmentation | Dense logits, paired image/mask transforms, categorical masks, pixel cross-entropy, confusion counts, per-class IoU, mean IoU, pixel accuracy. | Confirm that resizing preserves integer mask labels and that perfect predictions score correctly. |
| S18. Learn instance segmentation and AP | ResNet/FPN, region proposals, box/mask heads, foreground/background labels, multi-task loss, confidence ranking, box AP and mask AP, IoU thresholds. | Build a valid target and explain why AP50, AP50:95, pixel accuracy and pet IoU are different metrics. |
| S19. Learn reporting and reproducibility | Configuration files, dependency locking, data manifests, source and weight identification, run logs, plots from CSV, architecture diagrams, contributions and oral explanation. | Another member can reproduce a table and explain any component from the recorded artifacts. |

## 3. Implementation roadmap, starting with software and installation

### I1. Choose the hardware, operating system, and software stack

Required: use PyTorch for Milestone 2, and write the training and evaluation loops yourself. A GPU is a practical recommendation for the full experiment budget, not an explicit requirement in the PDF. CPU operation is useful for development and small tests; establish full-run feasibility with measurements before allocating trials.

Recommended minimal stack:

| Component | Purpose |
|---|---|
| 64-bit CPython 3.12 | A conservative proposed Python version; confirm support for the exact selected wheels. |
| Git; any suitable editor | Version history, team collaboration, milestone tags. |
| NumPy, SciPy, pandas, Pillow | Arrays, permitted numerical primitives, tabular results, image I/O. |
| Matplotlib, seaborn | Histograms, curves, confusion matrices and result plots. |
| scikit-learn | Permitted supporting tasks such as stratification, k-means and metrics; never use its neighbour classifiers for the assessed classifiers. |
| One OpenCV package | SIFT, permitted I/O/colour conversion and visualizations. |
| PyTorch and torchvision | Frozen transformer, three classifiers, semantic model, Mask R-CNN. |
| mrmr-selection | Library mRMR; imported as `mrmr`. |
| TorchMetrics detection extra and pycocotools | Permitted AP evaluator. Using TorchMetrics does not require using a Lightning trainer. |
| pytest, psutil, PyYAML, tqdm | Correctness tests, process memory observations, configurations and progress. |
| JupyterLab and ipykernel | Required demonstration notebook. |

You can complete the architecture choices using torchvision alone. `timm`, `segmentation-models-pytorch`, and Hugging Face are allowed alternatives, not mandatory installations. Do not install them merely because the handout names them.

Official torchvision documentation and releases must be matched to the installed torch version. The pages retrieved during this review were not fully consistent about “latest”: the installation page exposed an older stable selector label, while release/API pages described newer versions. Consequently, this roadmap does not invent one universal current CUDA command or silently mix the versions shown by different pages. Use a mutually supported stable torch/torchvision pair, document its exact versions and wheel source, then validate it locally. [Official installation selector](https://pytorch.org/get-started/locally/), [torchvision compatibility information](https://github.com/pytorch/vision#installation), [release notes](https://github.com/pytorch/vision/releases).

### I2. Create an isolated project environment

Install 64-bit Python using the [official Windows guidance](https://docs.python.org/3/using/windows.html), and verify that Python 3.12 is available. Use a project environment so package changes do not affect other work. Python documents environment creation and direct use of the environment interpreter; activation is optional. [Official venv documentation](https://docs.python.org/3.12/library/venv.html).

Example commands, run from the new project repository in Windows PowerShell:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

If `py` is unavailable, use the full path of the installed Python 3.12 executable for the first two commands. The remaining commands directly use the environment interpreter and do not require a PowerShell execution-policy change.

Install PyTorch **before** the remaining packages. Choose one hardware route:

- NVIDIA GPU: use the official selector for Windows/Pip/Python and a CUDA build supported by your hardware and driver. Run its installation command using `.\.venv\Scripts\python.exe -m pip` in place of a bare `pip`. Record the exact command. Do not guess the CUDA index from an unrelated tutorial.
- CPU: the standard official CPU-wheel installation form is shown below. It is a functional development route, not a promise that full training will finish within the course budget.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The CPU and GPU choices are alternatives; do not install both into the same environment. Other GPU platforms need a separately verified supported route. Install only the image packages the project needs; `torchaudio` is unnecessary. See the [official installation instructions](https://pytorch.org/get-started/locally/) for platform selection.

Then install the support packages:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy scipy pandas pillow matplotlib seaborn scikit-learn opencv-python mrmr-selection pytest psutil pyyaml tqdm jupyterlab ipykernel
.\.venv\Scripts\python.exe -m pip install "torchmetrics[detection]" pycocotools
.\.venv\Scripts\python.exe -m pip check
```

Use only one OpenCV distribution. For a server without GUI windows, substitute `opencv-python-headless` for `opencv-python`; do not install both, or add contrib alongside the main distribution. Modern OpenCV exposes SIFT as `cv2.SIFT_create()`. [Maintainer installation instructions](https://pypi.org/project/opencv-python/), [official SIFT tutorial](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html).

The mRMR distribution name is `mrmr-selection` (`mrmr_selection` is also shown in the maintainer installation instructions); the import is `from mrmr import mrmr_classif`. Installing an unrelated package merely named `mrmr` is not the specified route. [Maintainer README](https://github.com/smazzanti/mrmr), [package metadata](https://pypi.org/project/mrmr-selection/).

TorchMetrics documents its detection extra and the pycocotools backend. Current pycocotools packaging supports Windows and provides Windows wheels, so old advice that it categorically cannot be installed on Windows is incorrect. Wheel availability must still be checked for the selected interpreter/architecture. [TorchMetrics AP documentation](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html), [pycocotools package](https://pypi.org/project/pycocotools/).

### I3. Validate and record the environment before full experiments

Installation acceptance checks:

1. Import every required library; record Python, torch, torchvision, NumPy, OpenCV, mrmr-selection, TorchMetrics and pycocotools versions.
2. Run a torch tensor calculation on the intended device. Confirm `torch.cuda.is_available()` is true when NVIDIA acceleration is intended; record GPU model, VRAM, driver and `torch.version.cuda`.
3. Run a torchvision detection operation such as NMS to catch binary/operator mismatches before training Mask R-CNN.
4. Create a SIFT object and extract descriptors from one real image.
5. Call `mrmr_classif` on a tiny synthetic DataFrame with nonconstant features and categorical labels. Record the installed function signature and version.
6. Run the AP evaluator on synthetic perfect and incorrect predictions. Ensure the mask path and box path both work.
7. Load the chosen pretrained weights, perform one forward pass for every network, and perform one valid backward/optimizer step for each training pipeline.
8. Register/select this environment as the notebook kernel. Confirm the notebook interpreter is the same environment used by the command line.

Freeze exact installed dependencies only after these checks pass:

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding utf8 requirements-lock.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name cse480 --display-name "CSE480"
```

Save the torch installation command and package index separately: `pip freeze` alone does not specify the CPU/CUDA wheel repository or the GPU driver. Recreate the environment on a second team machine before claiming reproducibility. On Windows, start data-loader debugging with `num_workers=0`; put script entry points behind `if __name__ == "__main__":` before enabling worker processes.

### I4. Create the repository, configurations, and requirement ledger

Required top-level directories are `src/`, `tests/`, `features/`, `results/`, `notebooks/`, and `report/`. Add recommended directories for `configs/`, `splits/`, `checkpoints/`, and `logs/`.

```text
src/             Data, preprocessing, descriptors, BoVW, mRMR, neighbours,
                 models, training loops, evaluation, timing and export code
tests/           Hand-worked, synthetic and pipeline correctness tests
features/        Cached matrices, labels, sample IDs and feature dictionary
results/         Tables as CSV, figures, predictions and timing records
notebooks/       Demonstration notebook and optional exploratory notebooks
report/          Milestone 1 PDF and Milestone 2 PDF
configs/         Fixed experiment settings and search spaces
splits/          TRAIN/VAL/TEST indices, manifest and class mapping
checkpoints/     Weights and resume state, or documented retrievable storage
logs/            Per-run and per-trial metadata and learning curves
```

Record an owner, reviewer, expected output, status and evidence path for every requirement. Ignore `.venv/` and temporary files in Git. Large caches/checkpoints may need Git LFS or another instructor-approved retrievable artifact mechanism; the submission must still contain or reliably provide the required `features/` contents. Do not silently omit large required artifacts.

### I5. Audit the already downloaded data and freeze splits

Do not download the dataset again. Verify that images **and annotations** exist. Read `trainval.txt`, `test.txt`, class metadata and the annotation README. Build the experiment manifest from official lists, rather than a glob of every image file.

Check sample existence, decoding, RGB conversion, breed labels, image/mask size alignment, trimap values, duplicate IDs and disjoint partitions. Record anomalies and the policy used to handle them. Do not silently remove difficult or damaged examples or change official TEST membership.

The handout states 7,349 images and 37 breeds. Count the actual official lists and reconcile that total. The conventional official partition is 3,680 trainval and 3,669 test examples; verify these counts locally before reporting them as audited facts. A recommended 80/20 trainval split would produce 2,944 TRAIN and 736 VAL samples if those counts hold. The assignment does not mandate that percentage. Stratify by breed and save the exact indices **and image IDs**, the class mapping, seed and manifest checksum.

Reuse these exact image identities for every feature method and for both milestones. Classification should use one consistent breed encoding, for example 0–36. Do not confuse species labels with breed labels. Torchvision supports the official trainval/test split and category/segmentation targets and converts input images to RGB. Ensure its expected directory layout matches your existing download; otherwise write an adapter. Use `download=False`. [Official dataset implementation](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/oxford_iiit_pet.html).

Oxford's supplied bounding boxes describe heads. The assignment's instance targets instead require **boxes derived from the full-pet trimap mask**. Do not substitute the supplied head boxes. [Official dataset description](https://www.robots.ox.ac.uk/~vgg/data/pets/).

### I6. Freeze the experimental protocol and result schema

Before running searches, specify:

- Main selection metric: recommended VAL accuracy for classification, VAL mean IoU for semantic segmentation, and a predeclared VAL AP metric for Mask R-CNN.
- Deterministic tie rules for equal configuration scores, checkpoint selection and neighbour distances/votes.
- TRAIN-only fitting for feature scaling, k-means vocabulary, mRMR, and model optimization. VAL is for choices and checkpoint selection.
- Fixed TEST reporting plan: freeze settings first; evaluate each required fixed configuration once; do not choose configurations using the resulting TEST scores.
- Image transforms per branch, mask policy, data types, seeds, search spaces, maximum trials and cost definitions.

Avoid training on TRAIN+VAL after selection: the PDF explicitly restricts fitting to TRAIN. Obtain instructor clarification before any such refit. Computing a deterministic fixed feature vector on TEST is not fitting, but TEST labels must not drive preprocessing, architecture, thresholds, feature counts or search choices.

### I7. Implement and test preprocessing from scratch

Implement mean, Gaussian and median filters; histogram equalization; contrast stretching; per-image intensity normalization. Compare handcrafted resolutions 128×128, 96×96 and 64×64. Library resizing and colour conversion are permitted. Implement filter logic/kernels and histogram equalization logic yourself; using convolution as a primitive is allowed. Because preprocessing specifically asks for your own histogram code, use your own counting routine for equalization even though descriptor histogram counting is separately permitted as a library primitive.

Document kernel sizes, Gaussian sigma, padding, operation order, channel treatment, histogram range, stretching endpoints and degenerate-image handling. A recommended colour-preserving design applies intensity contrast changes to a luminance/intensity channel; record and justify the conversion instead of silently equalizing RGB channels independently.

Use tiny, constant, impulse and ramp images to verify behavior. Never divide by zero for constant inputs. Define whether normalization means min–max scaling or zero mean/unit variance; the handout does not specify it. Keep an untouched decoded source image so preprocessing does not accumulate across experiments.

### I8. Implement all handcrafted descriptors as tested functions

Required: separate tested functions for the three families, plus access to their subgroups for Table 1.2. Every function takes an image and returns a deterministic fixed-length vector. Do not call ready-made HOG, LBP, GLCM or descriptor functions in the assessed extraction path.

**Family A: colour statistics.** Compute mean, standard deviation, skewness and kurtosis for all three RGB and all three HSV channels: 24 scalar moments. Add one histogram per RGB channel and one hue histogram. Choose and state the bins. Record pixel range, population/sample convention, raw versus excess kurtosis, histogram normalization and zero-variance policy. Hue is circular: state the chosen direct-statistics convention and discuss its limitation.

**Family B: texture.** Implement uniform LBP histograms for the full image **and** a grid of cells. Choose radius, neighbour count, grid and uniform-code convention; specify neighbour ordering, interpolation, comparison rule and borders. Different uniform mappings have different numbers of bins. Implement GLCMs with chosen grayscale quantization, distances, angles, symmetry and normalization. Include contrast, homogeneity, energy, correlation and entropy to cover all named examples; explicitly define formulas, including whether “energy” is the square root of angular second moment. Handle empty offsets, constant images and `0 log 0` consistently.

**Family C: gradients.** Implement HOG with block normalization and a separate lower-dimensional pooled HOG. State derivative method, orientation range, interpolation, cell/block sizes, stride, normalization epsilon/clipping and pooling rule. Predict and test dimensions at all three resolutions. Pooling must produce an actual lower-dimensional vector, not simply rename full HOG.

Save subgroup column slices for colour, LBP, GLCM, HOG and pooled HOG, then concatenate them into all handcrafted features. These slices enable the required subgroup experiments without redefining the features.

### I9. Run controlled preprocessing ablations

Choose a fixed handcrafted descriptor definition and the required standardized Euclidean 1-NN classifier. For each ablation, fit a fresh scaler on TRAIN only. Change one preprocessing factor while keeping other settings fixed. Resolution can change feature length, so record that rather than forcing incompatible dimensions.

Include the baseline, each of the three filters, each contrast operation, intensity normalization, and all three requested resolutions. Keep histogram bin definitions and descriptor hyperparameters fixed for comparisons. For a composed pipeline, document every incremental change and its baseline; do not compare only a final bundled pipeline with the original and claim isolated effects.

Use Table 1.1 and its required figures to choose the final handcrafted configuration from VAL accuracy, with a predeclared cost tie-break if desired. Explain why a change affects feature values and classification, rather than selecting images that merely look better. Apply neither the handcrafted ablation winner nor its resolution automatically to the transformer/BoVW branches.

### I10. Extract a frozen pretrained transformer representation

Recommended network: torchvision Swin-Tiny with explicit `Swin_T_Weights.IMAGENET1K_V1`. A permitted ViT or DeiT is an alternative. Record the exact architecture, library version, weight identifier and downloaded weight checksum.

Use RGB images with a final 224×224 input and the weight's ImageNet normalization. The Swin weight documentation specifies `[0.485, 0.456, 0.406]` means and `[0.229, 0.224, 0.225]` standard deviations after scaling to [0,1]. Its default transform resizes to 232 then center-crops to 224, while the handout says resize to 224×224: explicitly choose/document the handout-aligned direct resize, or clarify whether the default crop recipe is accepted. [Official Swin weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.swin_t.html).

Remove/replace the classification head to return the final pooled embedding, not the 1,000 ImageNet class scores. With torchvision Swin-Tiny, verify that replacing `head` with an identity yields one 768-dimensional vector per image. Set all parameters nontrainable, use evaluation mode and inference/no-gradient execution, and avoid random augmentation. Cache each split once in a fixed manifest order. Record extraction time and embedding dimensions. The same architecture may later be fine-tuned in Milestone 2, but its Milestone 1 weights and cache remain frozen.

### I11. Build and validate BoVW

Use permitted OpenCV SIFT on original-size or 224×224 images. Fix the choice before comparing vocabulary sizes. Detect keypoints and compute local descriptors; cache descriptors if useful.

Sample **at most 200 descriptors per TRAIN image** for vocabulary fitting using a saved seed. Fit separate k-means vocabularies of size 100, 200 and 500 on this TRAIN-only descriptor pool. Record sample counts, initialization, restarts, convergence settings and fit times. The 200-descriptor restriction applies to vocabulary fitting; the representation should assign every available descriptor of an image to its nearest word as required.

Produce a word-count histogram and L1-normalize it. If SIFT finds no keypoints, use a documented all-zero histogram and log the case rather than dropping the image or dividing by zero. Choose vocabulary size using VAL only, record how the classifier used for that choice was controlled, and save the chosen centres. Standardize these histogram features using TRAIN statistics before the required neighbour comparisons, despite their prior L1 normalization. Include keypoint visualizations.

### I12. Export aligned feature matrices and the feature dictionary

Required for TRAIN, VAL and TEST: `.npy` matrices and labels for handcrafted, backbone, BoVW, and ALL. ALL is their column concatenation in a fixed documented order. Save sample IDs and assert identical row order across methods. Raw caches should preserve original feature values; store scaling statistics separately. Also expose/save the five handcrafted subgroups to support Table 1.2.

Recommended names: `handcrafted_train.npy`, `backbone_train.npy`, `bovw_train.npy`, `all_train.npy`, with analogous VAL/TEST files, label arrays, sample IDs and a manifest describing dimensions/dtypes/configuration checksums. If labels are shared between methods, make that association explicit in the manifest.

The JSON dictionary must contain **one entry for every actual column**, including opaque transformer coordinates and BoVW words. Required fields: index, name, method, how computed, preprocessing and resolution. Recommended additions: subgroup, original/global index, dtype, settings/weights/vocabulary ID and human-readable units. Example schema fragment:

```json
{
  "schema_version": "1.0",
  "feature_set": "ALL",
  "columns": [
    {
      "index": 0,
      "name": "colour.rgb.r.mean",
      "method": "handcrafted",
      "subgroup": "colour",
      "computation": "Mean red-channel value after configured preprocessing",
      "preprocessing": "handcrafted_final_config",
      "resolution": [128, 128]
    }
  ]
}
```

The sample resolution is illustrative; use the VAL-selected actual resolution. Validate consecutive unique indices, feature count, finite values, matching labels and exact row identity. Describe the schema in the report. A selected-feature output must map back to original ALL indices.

### I13. Implement standardized 1-NN and K-NN with NumPy only

Compute per-column means and standard deviations using TRAIN only; transform every split with those same values. Define a safe policy for constant TRAIN columns, for example replacing zero scales with 1. Reuse the correct subset of statistics when selecting columns.

Implement 1-NN using Euclidean distance only. Implement K-NN using uniform majority vote. For a tied vote, choose the class of the closest neighbour among the tied classes; verify the instructor's interpretation if they intend a different tie rule. Stabilize exact-distance ties with a deterministic secondary TRAIN index order.

Vectorize distance calculation. A loop over query images is allowed; a Python loop over all TRAIN/query pairs is not. Batch queries to manage memory. For cosine distance, define zero-vector behavior; for Euclidean matrix identities, clip tiny negative squared distances caused by rounding before square roots. The K grid is 3, 5, 9, 15; distance grid is Euclidean/cosine. Do not add distance weighting or substitute scikit-learn neighbours.

Test exact neighbours, voting/ties, zero vectors, constant columns, TRAIN/query identity, vectorized results against tiny hand calculations, and invariance to query batching. These are meaningful correctness tests for assessed algorithms.

### I14. Compare every required feature set and run the complete K-NN grid

There are nine required unselected feature-set rows:

1. Colour.
2. LBP, including required global and cell histograms.
3. GLCM.
4. HOG.
5. Pooled HOG.
6. All handcrafted.
7. Backbone.
8. BoVW.
9. ALL.

For each, evaluate fixed Euclidean 1-NN and all eight K-NN combinations on VAL. This is 72 K-NN VAL settings for the nine sets at a fixed final feature configuration, before extra vocabulary/preprocessing experiments. Record all values, choose one K/distance per set from VAL, and freeze it. Report accuracy and macro-F1 on both VAL and TEST for the required fixed 1-NN and selected K-NN comparisons, together with confusion matrices.

Choose the best Milestone 1 K-NN pipeline by VAL performance, including the mRMR pipeline if it wins. Save its complete preprocessing, feature, selection, scaling, classifier and label metadata so Milestone 2 can reproduce the baseline. Do not identify “best” from TEST rankings.

### I15. Apply and interpret library mRMR on ALL

Fit on TRAIN features and TRAIN breed labels only. Evaluate selected counts `k ∈ {20, 50, 100}` on VAL. Preserve the difference between lowercase `k` selected features, uppercase `K` neighbours, and BoVW vocabulary size.

For the maintainer implementation reviewed, `mrmr_classif` defaults use F-statistic relevance and correlation redundancy. The selection core takes absolute redundancy, uses the mean denominator by default, and divides relevance by redundancy; it is a ratio formulation, not automatically a mutual-information difference. Verify these facts against the installed version/source and report that actual version and settings. [Pandas implementation](https://raw.githubusercontent.com/smazzanti/mrmr/main/mrmr/pandas.py), [selection core](https://raw.githubusercontent.com/smazzanti/mrmr/main/mrmr/main.py).

Use selected original columns, not relevance scores or transformed embeddings, as the classifier inputs; apply the mandatory TRAIN-derived standardization to those values. Record selected feature names/indices, count per method and preferably subgroup, ranking, selection time and memory. Explain the relative representation of handcrafted/backbone/BoVW features and any limitations in interpreting embedding coordinates.

Recommended conservative Table 1.4 protocol: use the K/distance selected for unselected ALL in Table 1.3 and keep it fixed while varying `k`. This isolates selection effects and follows the table's wording. Clarify whether independently tuning K/distance for each selected subset is expected; if so, add those VAL grids to Table 1.3 and label the additional experiment separately.

Choose the winning `k` on VAL. Table 1.4 explicitly requests TEST accuracy for **each** `k`; freeze all three settings and the VAL winner before computing these once-only reporting results. Do not change the winner after reading TEST. This interpretation is listed for instructor confirmation below.

The milestone introduction also asks for every feature set to be evaluated with both original classifiers. To cover that broader wording, include Euclidean 1-NN results for the three selected subsets in a supplementary extension of Table 1.4, while retaining the specifically required fixed-setting K-NN comparison. Ask whether independently tuned K-NN subset results are additionally expected; do not substitute them for the required controlled comparison.

Do not assume requesting 100 columns always returns 100: implementations may exclude zero-relevance features. Verify returned length and investigate if fewer valid features remain. Probe memory before full ALL selection: the reviewed implementation allocates a square feature-by-feature redundancy table, so high-dimensional HOG can make memory grow sharply. A single maximum-length ranking can provide nested prefixes if the installed implementation guarantees that behavior, but time each requested `k` separately if presenting its independent selection cost. Do not silently prune ALL or replace required methods merely to reduce memory.

### I16. Finish and freeze Milestone 1

Generate every Table 1.1–1.5 and all seven required figure categories listed in Sections 4 and 5 below. Write the complete report, including the frozen backbone architecture documentation. Run the demonstration from cached features, check the submission from a clean checkout and tag the final commit `m1-final`. Preserve matrices, vocabulary, scalers, selected indices, predictions and metadata.

### I17. Build a shared PyTorch training and evaluation framework

Use the same saved splits. Write your own loops for classifier training/evaluation, semantic training/evaluation and detection training/evaluation; permitted model/loss/metric components can be called inside them. Do not delegate the assessed loops to a pretrained trainer framework.

Implement seed control, device handling, train/eval mode, optimizer steps, no-gradient evaluation, logging, checkpoint selection/resume, early stopping and timing. Keep augmentation random only on TRAIN and validation transforms deterministic. Paired image/mask geometric transformations must use the same sampled transformation. Overfit a tiny TRAIN-only subset as a debugging check before launching full experiments.

### I18. Fine-tune three ImageNet-pretrained breed classifiers fairly

Recommended torchvision choices are EfficientNet-B0 (CNN), Swin-Tiny (transformer), and ConvNeXt-Tiny (free choice). They are examples rather than mandatory architectures. All must be ImageNet-pretrained and produce 37 logits from 224×224 inputs. Replace their classification heads and save the exact head definitions. [EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html), [ConvNeXt-Tiny](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html).

For the initial three-model comparison, use the same augmentation, loss, optimizer type, maximum epoch budget and VAL early-stopping rule. Recommended common choices are cross-entropy and AdamW, with specific learning-rate/weight-decay values selected under the documented small-trial protocol. Use the same candidate schedule where feasible and disclose any architecture-specific freezing. Do not use each pretrained weight's different random augmentation recipe and call the comparison controlled.

At most eight hyperparameter trials per model are allowed for this stage. This is a maximum, not a requirement to run eight. Choose the winner using VAL only. Record trainable and total parameters, serialized size, training time, inference time, settings, checkpoints and curves. Table 2.1 must include all three and the best Milestone 1 K-NN. For K-NN, label parameter count as not comparable/N/A and report stored feature/scaler/vocabulary/backbone resources as relevant rather than pretending the stored training matrix costs nothing.

### I19. Run winner-only random hyperparameter search

Select the best of the three initial classifiers on VAL, then tune at least five hyperparameters with **random search** and at most 30 trials. The PDF separates this from the eight-trial initial comparison; confirm whether the instructor applies the caps separately.

Recommended five core search dimensions: learning rate, weight decay, batch size, label smoothing and number/depth of frozen stages. Dropout and augmentation strength are optional extra dimensions if applied correctly. Define distributions before searching, for example log-scale learning rate/weight decay, categorical batch sizes that fit memory, bounded smoothing, and architecture-valid freeze choices. Do not count a parameter that never changes or is ignored by the code as “tuned.”

Keep the remaining search protocol fixed, including data split, seed strategy, maximum epochs and checkpoint-selection rule. Each trial must initialize independently from the intended pretrained state, not inherit the previous trial's trained weights. Log every trial's settings, seed, duration, completed epochs, best VAL accuracy, checkpoint, failure or out-of-memory status, and early stopping. Record actual batch size/gradient accumulation rather than silently reducing it mid-trial.

Choose the final setting from VAL and evaluate its saved checkpoint once on TEST for accuracy and macro-F1. Do not run TEST for each search trial. Add the tuned winner as a distinct Table 2.1 row if helpful while keeping the three-model comparison identifiable. Scatter plots against individual hyperparameters are descriptive projections of a joint random search, not isolated causal effects.

### I20. Train the semantic segmentation model

Choose one encoder–decoder, for example DeepLabV3 with an ImageNet-pretrained ResNet encoder, or U-Net with a pretrained encoder. If using torchvision DeepLabV3, distinguish `weights` for a full segmentation checkpoint from `weights_backbone` for an ImageNet encoder and attach a three-output head. State any auxiliary-head use and how its loss is combined. [Official DeepLabV3 builder](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html).

Resize images and masks to 256×256; use nearest-neighbour interpolation for masks. Preserve the three classes pet/background/border. The usual raw trimap encoding is 1/2/3; verify it from the local annotation README and actual masks, then map consistently to 0/1/2 for cross-entropy targets. Do not normalize masks like RGB images, use bilinear mask resizing, turn trimaps into grayscale intensities, or ignore the border class in this required task.

Use pixel-wise cross-entropy. Select learning rate and epoch/checkpoint on VAL; record every setting tried. Evaluate VAL and TEST mean IoU, pet/background/border IoUs and pixel accuracy. Aggregate pixel confusion counts over the whole split for the main metric and document any additional per-image averaging separately. Record training/inference times and save curves and side-by-side image/ground-truth/prediction panels.

### I21. Construct instance targets and fine-tune COCO-pretrained Mask R-CNN

Required: torchvision COCO-pretrained Mask R-CNN, one pet foreground class plus background. Load explicit COCO weights and replace **both** the box predictor and the mask predictor for two classes; do not merely change the box head or initialize an untrained detector by mistake. The official fine-tuning tutorial documents the target structure and head replacements; implement your own surrounding training loop. [Official detection fine-tuning tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html).

For each image, build one binary pet-instance mask from the trimap. Declare whether border pixels are merged. Disconnected foreground regions belonging to the annotated pet do not automatically become separate labelled pets. Derive the box from that binary mask, not from the supplied head annotation. Check nonempty masks, positive width/height, and box bounds; if using exclusive maxima, include the last mask pixel by setting max coordinates accordingly.

Use `labels=[1]` for pet and reserve 0 for background. Boxes are float tensors shaped `[N,4]` in xyxy coordinates, labels int64 `[N]`, masks uint8/bool `[N,H,W]`, with unique image IDs and evaluator metadata such as area/iscrowd as needed. Keep evaluator class conventions consistent; remap explicitly if required.

Torchvision detection models take a **list** of RGB float image tensors in [0,1] and handle their normalization/resizing internally. Do not apply classification-style ImageNet normalization again. Variable-size targets require an appropriate collate function. Record internal minimum/maximum image sizes; the PDF gives 256×256 for semantic segmentation but does not specify that resolution for Mask R-CNN. [Official Mask R-CNN input/output contract](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html).

Train with the built-in multi-task loss; log its components and total. Select learning rate, epoch and checkpoint from VAL using a predeclared AP criterion. Restore evaluation mode for predictions. Do not obtain AP from training-mode loss or replace multi-task training with an unrelated mask-only loss.

### I22. Evaluate instance segmentation and compare pet masks fairly

Required on both VAL and TEST: box AP50, box AP50:95, mask AP50 and mask AP50:95. AP50:95 averages over IoU thresholds 0.50, 0.55, …, 0.95. Use the permitted evaluator, record its version/backend and detection limits, and distinguish metrics stored on 0–1 scales from percentages. Do not compute AP from just one thresholded mask per image or replace it with IoU. [TorchMetrics evaluation contract](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html).

For the separate semantic-versus-instance pet-IoU comparison, use exactly the same TEST image IDs, a common coordinate system, one declared pet/background reference definition, and a mask aggregation/threshold rule fixed on VAL. Recommended primary comparison: strict pet foreground, excluding trimap border from foreground, with instance training using the same choice. If choosing pet-plus-border, map both the semantic prediction and ground truth consistently; report strict pet IoU additionally so the named pet-class metric is not lost.

Define handling of no detections (empty predicted foreground), extra detections (for example union of qualifying pet masks), confidence threshold and mask threshold. Count misses; never evaluate only correctly detected pets. Resize predictions consistently to the common comparison grid, using appropriate label interpolation. Provide examples and aggregate pet intersection/union for both models. Keep this binary comparison separate from the semantic model's required three-class mean IoU.

### I23. Measure cost across both milestones

Record CPU, RAM, GPU/VRAM, operating system, package versions, numeric precision, batch size, worker count and input size. Benchmark on the same hardware where feasible; disclose differences. Warm up GPU operations and synchronize around timed sections; separate disk I/O, preprocessing, feature extraction, fitting/selection and classifier prediction.

Milestone 1 must cover extraction per method, memory, mRMR time for each `k`, and K-NN prediction per image for each `K`. Include both distances where measured. Distinguish original cache size from selected matrix size and retained TRAIN reference memory. Selection time reductions do not imply that all upstream extraction can be skipped.

Milestone 2 must cover parameters, serialized size, training time and inference time for classifiers; semantic training/inference time; instance inference time, plus recommended instance training time for honest accounting. Report total search compute separately from winning-run compute. Cached inference is useful, but the comparison with deep models should also expose end-to-end classification time, including frozen backbone/SIFT/handcrafted extraction when needed.

For accuracy-versus-cost figures, include every evaluated classification configuration through a readable multi-panel/interactive grouping or companion CSV, not only winners. Show VAL scores for search configurations and TEST only for frozen reported configurations. Segmentation quality uses IoU/AP rather than breed accuracy; use separate labeled quality-versus-cost panels if including segmentation configurations. Do not combine unlike metrics on an unlabeled “accuracy” axis.

### I24. Generate Milestone 2 tables, figures, diagrams and report

Produce Tables 2.1–2.4 and all five figure categories below, with comparisons to Milestone 1. For each used network, include an architecture diagram, input/output sizes, measured total/trainable parameters, pretrained/frozen/fine-tuned/new parts and attached head. This applies to the frozen backbone, each of the three classifiers, the semantic model and Mask R-CNN—even when one architecture is reused in different roles.

Use diagrams that reveal relevant structure: CNN stages and pooling/head; Swin patch embedding, attention stages and pooling/head; encoder–decoder and upsampling; Mask R-CNN backbone/FPN, proposal path, RoI features and box/mask heads. Record actual observed tensor shapes, rather than copying a generic architecture figure with the wrong head or input resolution.

### I25. Reproduce, rehearse, and submit

Regenerate every table and figure from recorded predictions/metrics/configurations. Complete the report checklist in Section 7. Run the demonstration notebook from a clean kernel and time it; it should reproduce one table in a few minutes. A suitable choice is Table 1.2 or a clearly identified table using cached features and saved model settings. It must recompute the relevant metrics, not simply display a prewritten CSV and call that reproduction.

Perform a clean-environment rehearsal with another team member, confirm artifact availability, finalize the contribution section, and rehearse code explanation/modification across all five members. Tag the final Milestone 2 commit `m2-final`. Preserve `m1-final`; do not move tags to hide later changes. Dates, upload platform and packaging limits must come from the course's separate announcements.

## 4. Complete required-results table checklist

### Milestone 1

| Table | Required rows/comparison | Required content and safeguards |
|---|---|---|
| 1.1 Preprocessing | Baseline and one preprocessing change at a time, using handcrafted features and fixed 1-NN. | VAL accuracy, feature count, time per image. Include mean/Gaussian/median, equalization/stretching, normalization and 128/96/64 resolution comparisons. Label preprocessing and extraction time boundaries. |
| 1.2 Feature sets | Colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, backbone, BoVW, ALL. | Feature count; 1-NN and tuned K-NN accuracy and macro-F1 on VAL and TEST; confusion matrix links. State each chosen K/distance and normalization. |
| 1.3 K-NN grid | Every required K/distance combination for every feature set. | VAL accuracy for all settings; chosen setting per set; one fixed TEST accuracy per selected setting. Do not test every grid point to choose the winner. |
| 1.4 Feature selection | ALL with mRMR at k=20,50,100. | VAL and TEST accuracy using the Table 1.3 setting; selection time; selected-feature counts by method. Mark the VAL-chosen k before inspecting TEST. Supply selected names/indices separately. |
| 1.5 Cost | Every method; mRMR at each k; K-NN at each K. | Extraction time, memory, selection time, prediction time per image, hardware. Use explicit units and state batch/precision/timing methodology. |

### Milestone 2

| Table | Required rows/comparison | Required content and safeguards |
|---|---|---|
| 2.1 Classifiers | Three fine-tuned networks and best Milestone 1 K-NN. | Accuracy, macro-F1, parameters, size, training and inference time, confusion matrices. Report VAL/TEST split clearly; annotate K-NN storage and its upstream extraction costs. |
| 2.2 Semantic segmentation | Chosen model and all learning-rate/epoch settings tried on VAL. | Mean IoU, each of the three per-class IoUs, pixel accuracy on VAL and TEST; training and inference time. Mark the selected checkpoint/settings. |
| 2.3 Instance segmentation | Mask R-CNN and settings tried on VAL. | Box and mask AP50 and AP50:95 on VAL and TEST; inference time. Include configuration/checkpoint IDs and the border policy. |
| 2.4 Hyperparameter tuning | Every winner-only random-search trial, at least five tuned parameters. | Complete settings and VAL accuracy per trial; selected setting; its TEST accuracy and macro-F1 once. Include trial status and explain failed trials. |

Export all required tables as CSV as well as including readable versions in the reports. Keep detailed trial/grid CSVs even if a report table needs multiple pages. Every required table must be followed by a paragraph interpreting the result, not only a caption.

## 5. Complete required-figure checklist

### Milestone 1: seven categories

1. **Before/after images and histograms:** cover each preprocessing step, using the same example identities and comparable histogram ranges.
2. **1-NN VAL accuracy for each preprocessing change:** show baseline and the isolated variants, including resolution comparisons.
3. **Colour/LBP histograms and GLCM statistics:** use a few images from different breeds; label the feature settings and units.
4. **VAL accuracy versus K for every feature set:** plot K=3,5,9,15, with clearly distinguished Euclidean/cosine results or separate panels.
5. **VAL accuracy versus mRMR k:** show k=20,50,100 under the stated fixed-classifier protocol.
6. **Confusion matrices:** provide the required feature/classifier comparisons, with stable breed order, readable labels and split identification; use an appendix when necessary.
7. **HOG, LBP and keypoint visualizations:** include recognizable image overlays/maps and explain what they reveal.

### Milestone 2: five categories

1. **Training and validation curves for every trained model:** cover three initial classifiers, tuned winning classifier, semantic model and Mask R-CNN. Log curves for every trial; use appendix/small multiples for complete coverage. Show loss and task-relevant validation metrics. Detection validation loss, if shown, needs a documented procedure; evaluation-mode predictions/AP are not the same as training loss.
2. **VAL accuracy against each tuned hyperparameter:** show all at least five tuned dimensions, including categorical dimensions, with the chosen trial identifiable.
3. **Confusion matrices:** classifier matrices with the same 37-label order; a semantic pixel confusion matrix is useful supplementary evidence.
4. **Predictions next to ground truth:** classifier examples, three-class semantic masks and instance masks/boxes, including successes and failures; include semantic-versus-instance pet-IoU examples.
5. **Accuracy versus cost for every configuration of both milestones:** preserve complete supporting data; make task, split, time definition and cost units explicit. Use separate IoU/AP panels for segmentation if included.

Also include all required architecture diagrams in the reports. Follow **each required figure** with one paragraph of interpretation. Select representative examples by a stated policy rather than presenting only unusually successful cases.

## 6. Reproducibility and correctness gates

| Gate | Evidence required before proceeding |
|---|---|
| Data identity | Saved official-list manifest, split files, class map, sample counts/checksums and disjointness checks; same IDs in both milestones. |
| Algorithm correctness | Tiny hand-worked tests for preprocessing/descriptors/neighbours; finite fixed-length outputs; explicit exceptional-case handling. |
| No leakage | TRAIN-only scaler/vocabulary/selector/model fit records; VAL selection logs; frozen TEST evaluation plan. |
| Cache integrity | Feature matrix shapes/dtypes; matching row IDs; dictionary count equals columns; transform/weights/vocabulary/seed/source-version checksums. |
| Training validity | Tiny-subset overfit check; paired transforms verified; correct model modes; validation without optimization; saved best checkpoints. |
| Metric validity | Fixed class ordering and macro-F1 policy; perfect/wrong segmentation examples; AP synthetic checks; misses and extra predictions included. |
| Search integrity | At most 8 initial trials per classifier and at most 30 winner-only trials under the stated interpretation; complete settings, seeds, failures and selection metric. |
| Cost validity | Same or disclosed hardware; warm-up and GPU synchronization; batch size/precision; per-image and total times; memory/storage definitions. |
| Reproduction | Exact environment and wheel-source instructions; checkpoint/cache availability; table rebuilt from saved evidence; clean notebook run. |
| Submission | All required tables/figures/report sections, interpretation paragraphs, directories, tags, five-member contributions and oral readiness. |

Seed Python, NumPy, torch, device generators, data-loader sampling/workers, descriptor sampling, k-means and random search. Save actual seeds in each run. Record deterministic settings and software/hardware; seeding alone does not guarantee identical results across platforms or releases, and deterministic operations can affect performance. [Official PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.14/notes/randomness.html).

For each run, retain a unique ID, source commit, configuration, split-manifest hash, environment snapshot, seed, pretrained weight ID, selected epoch, predictions, metrics, elapsed time and artifact paths. For neural-network checkpoints, also save optimizer/scheduler state if resuming, and ensure resumed training follows the same protocol.

## 7. Submission and report checklist

Required repository contents:

- `src/`: complete implementation, including original assessed algorithms and training/evaluation loops.
- `tests/`: meaningful correctness tests.
- `features/`: cached `.npy` feature matrices, labels/associations and JSON dictionary.
- `results/`: all tables as CSV and all figures.
- `notebooks/`: demonstration notebook.
- `report/`: one PDF report for each milestone.
- Tags `m1-final` and `m2-final` on the corresponding final commits.

Required sections in **each** milestone report, covering the components actually used by that milestone:

1. **Summary:** one page with the main numerical results and main finding.
2. **Data and splits:** dataset, audited sizes and how saved index files were used.
3. **Methods:** every extractor, selector, classifier and segmentation model used; selected settings and reasons.
4. **Network architectures:** all relevant networks, with block diagrams, input/output sizes, parameter counts, pretrained/frozen/fine-tuned/new layers and attached heads. Milestone 1 still needs its frozen backbone diagram.
5. **Protocol:** what was fitted on which split, seeds, hardware and time budget.
6. **Results:** every required table/figure, each followed by an interpretation paragraph.
7. **Discussion:** what worked, what failed and why; accuracy versus cost; limitations.
8. **Individual contributions:** specific work per member, including reviews and integration.

There must be five team members. Marks are individual and depend on contributions and oral assessment. A recommended allocation is data/protocol and neighbours; colour/preprocessing; texture/HOG; backbone/BoVW/mRMR; and training/segmentation infrastructure, with substantial shared deep-model work and cross-review. Balance actual work and rotate code walkthroughs; every member must be able to explain and modify **any** part, not only their assigned component.

The demonstration should reproduce one table in a few minutes using documented caches/checkpoints, with a clear scope statement. Full retraining is not required to happen within that demonstration time. Obtain clarification on whether a separate demonstration is expected with each milestone; providing one working milestone-specific reproduction notebook per milestone is a conservative recommendation.

## 8. Week 10: verified status and proposed readiness checkpoint

**Verified:** the project description never mentions “Week 10.” It gives no submission calendar, current course week or deadline. The dataset is reported downloaded; no implementation or measured results were supplied. Do not label any of the following completed without evidence.

If Week 10 is intended as the final project checkpoint, use this proposed readiness list:

| Area | Evidence to have ready | Current evidence in this conversation |
|---|---|---|
| Software | Validated environment, correct compute device, locked dependencies and smoke-test record. | Not established. |
| Dataset | Audit, fixed TRAIN/VAL/TEST IDs and sizes, masks/class mapping verified. | Download reported complete; audit not established. |
| Milestone 1 | All extractors, matrices/dictionary, neighbour grids, mRMR, Tables 1.1–1.5, figures, report PDF and `m1-final`. | Not established. |
| Milestone 2 classification | Three controlled classifiers, winner selected on VAL, bounded five-or-more-parameter random search, Tables 2.1/2.4 and plots. | Not established. |
| Semantic segmentation | Three-class model, VAL/TEST metrics, Table 2.2, curves and qualitative results. | Not established. |
| Instance segmentation | COCO-fine-tuned two-class Mask R-CNN, valid trimap targets, four AP measures, Table 2.3 and pet-IoU comparison. | Not established. |
| Reproducibility | Artifacts retrievable; complete logs; clean-environment/table reproduction; timing/memory evidence. | Not established. |
| Submission | Both PDF reports, complete repository, demonstration, contributions, oral rehearsal and `m2-final`. | Not established. |

If Week 10 is instead the Milestone 1 deadline, use only the Milestone 1 completion gate for that date and place Milestone 2 after it. Confirm this from the LMS/instructor; do not infer it from the handout.

Recommended dependency order, without invented calendar dates: environment → data/splits/protocol → tested handcrafted code and NumPy neighbours → preprocessing ablations → frozen backbone/BoVW → full feature comparison/mRMR → Milestone 1 report/tag → shared training infrastructure → three classifiers and segmentation pipelines → winner-only search and final evaluation → Milestone 2 report/demo/oral rehearsal/tag. Start hardware and segmentation feasibility tests early enough to discover resource limits before the final reporting stage.

## 9. Ambiguities, proposed handling, and questions for the instructor

| Issue | What the PDF does or does not specify | Proposed handling pending clarification |
|---|---|---|
| Week 10 and deadlines | No weeks, dates or milestone deadlines appear. | Obtain separate course schedule. Treat Section 8 as recommended readiness, not an official deadline. |
| Split ratio and seed | Requires breed-stratified trainval split but gives no ratio/seed. | Predeclare a ratio, for example 80/20, save actual IDs/counts and reuse throughout. |
| Total dataset versus archive contents | Handout says 7,349; downloaded archive may contain files outside official experiment lists. | Use official lists, audit counts, explain anomalies; do not glob-and-resplit the whole archive. |
| Preprocessing histogram code | General descriptor rules permit histogram counting; preprocessing requests own histogram code. | Implement preprocessing histogram counting yourself; use permitted primitives only where unambiguous. |
| Normalization and contrast conventions | No formula, channel policy, filter parameters or operation order is mandated. | Define them explicitly and select a final configuration using controlled VAL ablations. |
| Uniform LBP, GLCM and HOG conventions | Several mathematically valid variants exist. | Specify mappings, dimensions, quantization, formulas, normalization and boundaries; test them. |
| Backbone resize versus weight recipe | Requires 224×224; default pretrained recipe can include another resize and crop. | Use explicit handout-aligned 224×224 and correct weight normalization; document recipe differences or ask whether the default crop is accepted. |
| BoVW vocabulary selection | Vocabularies {100,200,500} must be selected on VAL; classifier for this choice is unspecified. | Declare a fixed selection classifier or a logged joint VAL search, and freeze the winner before TEST. |
| mRMR classifier settings | Table 1.4 references settings chosen in Table 1.3; subset retuning is not explicit. | Primary analysis uses the unselected ALL winner fixed across k. Ask whether additional subset grids are wanted. |
| mRMR TEST for every k | Table 1.4 asks for TEST at each k, while k must be selected on VAL. | Freeze k winner and all three configurations first; report all three once without using TEST for selection. |
| Neighbour vote ties | Says “break ties by nearest neighbour,” without detailing a multi-class tied-vote case. | Choose the nearest neighbour among tied classes and state it; use deterministic exact-distance ties. |
| Two classifier search caps | Initial stage allows ≤8 trials/model; later winner search allows ≤30. | Treat as two separate stages, log both and confirm whether the instructor imposes a cumulative cap. |
| Fairness versus search dimensions | Initial classifiers share augmentation/loss/optimizer/budget; winner search can tune augmentation or smoothing. | Keep initial comparison controlled; label winner-only expanded tuning separately. |
| Semantic pretraining | Several allowed architectures/initializations; exact pretrained encoder not required by wording for all choices. | Prefer a named ImageNet encoder; document full segmentation weights versus encoder-only weights accurately. |
| Segmentation search budgets | No explicit trial caps, exact metric for selection or early-stopping rule given. | Set a feasible documented VAL-only budget and selection metric; ask if separate course limits apply. |
| Border handling for instances | Explicitly left to the team. | Choose before training, record policy, and align the semantic/instance binary comparison. Strict pet is a simple primary policy. |
| Instance resolution | Only semantic segmentation is mandated at 256×256. | Use/document Mask R-CNN input and internal transform sizes; do not assert a 256×256 detector requirement. |
| Instance masks to one pet-IoU mask | Thresholds, no detections, extra detections and averaging are unspecified. | Predeclare VAL-selected thresholds, aggregation, common grid and full-split IoU; include misses. |
| Accuracy-versus-cost wording | Does not specify costs or how to compare segmentation metrics with classification accuracy. | Use breed-accuracy panels for classification and separate labeled IoU/AP cost panels; retain every configuration's data. |
| Reports and demonstration | One report per milestone is explicit; notebook count, page limits and artifact size limits are not. | Supply milestone-specific reproducible evidence; confirm formatting, submission platform and size restrictions. |

These clarifications can be collected together while software validation, data auditing and unambiguous implementation continue. Do not resolve uncertain course rules by silently changing the specified experiments.

## 10. Final acceptance gate

The project is complete only when both milestone pipelines run on the same saved image splits; every assessed from-scratch component is your own tested implementation; all fitting is TRAIN-only; decisions are recorded from VAL; required fixed TEST evaluations are complete; all nine results tables, twelve figure categories and relevant network diagrams are present; costs and search budgets are honestly documented; both reports include all eight sections; the repository contains the required caches/results and both tags; a notebook reproduces a table in minutes; and all five members are ready to explain and modify any component.

This roadmap covers every requirement visible in the five-page source. Instructor clarifications, local hardware compatibility, audited dataset contents, and actual experimental results remain evidence to obtain rather than facts to invent.
