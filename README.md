# Oxford-IIIT Pet Breed Classification

CSE480 Machine Vision project using the Oxford-IIIT Pet dataset.

## Implemented components

- Dataset auditing and frozen breed-stratified TRAIN/VAL splits.
- Official TEST partition preservation.
- Image preprocessing.
- RGB/HSV colour moments and histograms.
- Uniform LBP and GLCM texture descriptors.
- Original HOG and lower-dimensional pooled HOG.
- Combined handcrafted features, dictionaries, previews and tests.
- Feature-cache extraction and validation tools.

The baseline preprocessing configuration remains provisional.
Classification accuracy and full milestone completion are not claimed.

## Project structure

- src/: implementation and runnable tools.
- tests/: correctness and integration tests.
- configs/: preprocessing configurations.
- splits/: frozen sample identities, indices and labels.
- features/: feature dictionaries and local generated caches.
- results/: figures, CSV evidence and metadata.

## Documentation

See CSE480_Implementation_Manual_Through_Texture.md for the implementation
handoff, and CSE480_Study_and_Implementation_Roadmap.md for project requirements
and future work.

## Local data and environment

The dataset, Python environment and large feature matrices are excluded
from Git. Obtain and configure them using the implementation manual.

The frozen manifest currently records the original Windows dataset path.
Cloning the repository does not automatically relocate that dataset.
