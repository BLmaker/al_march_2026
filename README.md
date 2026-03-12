# Uncertainty-Driven Active Learning for Drug Discovery

This repository contains the implementation of an uncertainty-driven, pool-based active learning (AL) framework using a SMILES-based pre-trained Transformer. Our approach focuses on data-constrained drug discovery environments, specifically targeting regression tasks.

## Key Research Findings
- **Overall Improvement:** Demonstrated consistent improvement in RMSE and R2 across 11 iterations, starting from 100 samples up to 320 samples.
- **Hybrid Embedding Strategy:** Significantly elevated predictive accuracy on the Lipophilicity (Lipo) dataset by concatenating structural embeddings with molecular descriptors.
- **Framework Robustness:** Provides a robust framework for early-stage drug discovery candidate identification.

## Repository Structure
- `active_learning_pipeline.py`: Core modules for MC Dropout-based uncertainty quantification and data management.
- `run_active_learning_main.py`: Main experimental script implementing the warm training strategy.
- `lipo_weighted_bins.json`: Metadata configuration for iterative data splitting.

## Usage
1. Prepare your embeddings in `.pt` format.
2. Configure the initial data split in `lipo_weighted_bins.json`.
3. Run the main script to start the iterative AL process.