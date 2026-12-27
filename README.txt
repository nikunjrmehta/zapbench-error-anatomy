ZAPBench error anatomy
======================

Code, figures and result tables for the paper

  Where and why whole-brain activity forecasting fails: an error anatomy of the ZAPBench trace baselines. (Manuscript in preparation.)

The study re-implements the trace baselines of ZAPBench (Linear, TSMixer, TiDE) in JAX, checks them against the published numbers, and analyzes where and why the forecasting error occurs: by neuron, condition and horizon, at short (C=4) and long (C=256) context, with and without stimulus and position inputs, and with failure tests on saved models. Only the activity traces and stimulus features of the public ZAPBench release were used.

Data (not in this repository)
  ZAPBench traces, stimulus features and reference results: https://github.com/google-research/zapbench (data bucket: zapbench-release). Scripts 01 and 01b download them into data/raw (about 4.4 GB). Set ZB_DATA_DIR to move data/raw elsewhere.
  Per-run outputs (results/runs/*.npz, 50 files, about 3.5 GB; per-neuron test MAE for every run): [Zenodo DOI to be added]. Place them in results/runs/ to rerun scripts 05 to 07, 12 and 17 without retraining.
  Residual files of the failure tests (large .npz files) and model checkpoints are not included; scripts 04 and 13 regenerate them.

Layout
  src/zb/                 constants, splits, data access, metric, official model code (see Attribution), and the training loop (train.py)
  src/01_download_traces.py, 01b_download_covariates.py   data download
  src/02_derive_features.py   training-split neuron statistics, spatial parcels (k-means, K=8), centroids
  src/03_reproduce_naive.py   Mean and Stimulus baselines
  src/04_train_eval.py        training and official test evaluation (queues, resumable)
  src/05_reproduction_table.py   reproduction_table.csv (reported versus reproduced)
  src/06_error_anatomy.py     error by neuron, condition, horizon (figures, results/anatomy)
  src/07_interventions.py     covariate variants (figures, results/interventions)
  src/12_context_vs_covariates.py   context length versus covariates (results/context)
  src/13_failure_tests.py, 13b_failure_figure.py   failure tests on saved models (results/failure)
  src/14, 15, 16_tide_*.py    TiDE equivalence test, smoke test, timing probe
  src/17_model_families.py    three model families at C=4 and C=256 (results/families)
  src/19_task_schematic.py    task schematic (Figure 1)
  src/10_gpu_timing_probe.py, 11_check_gpu_results.py   GPU timing and run bookkeeping
  src/references.py           reference list of the manuscript
  colab/zapbench_gpu_runs.ipynb, slurm/   GPU runs (Colab A100 80 GB; SLURM scripts)
  figures/                    figures of the paper (300 dpi PNG)
  results/                    summary tables behind the figures and text
  logs/                       training logs (validation curves, early stopping)
  reproduction_table*.csv     published versus reproduced results

Run order
  01 -> 01b -> 02 -> 03 -> 04 (queues) -> 05 -> 06 -> 07 -> 12 -> 13 -> 13b -> 17 -> 19.
  Scripts are written as cell-by-cell Python files and also run from a shell, from the repository root.

Environment
  Python 3.11. pip install -r requirements.txt (CPU). For GPU runs use requirements_gpu.txt and a CUDA build of JAX. GPU runs used full float32 matmuls (JAX_DEFAULT_MATMUL_PRECISION=highest).
  Linear at C=4 and TSMixer at C=4 (base, seed 0) ran on a 6-core CPU; the other runs ran on an A100-SXM4-80GB.

What is official and what is new
  Splits, windows, metric, model classes, hyperparameters, optimizer settings and early stopping follow ZAPBench. The data loader and training loop (src/zb/train.py) are a new implementation without grain, clu, orbax or tensorstore, so shuffling differs from the published runs and seeds are not bit-identical. Covariate heads, error decomposition and failure tests are new. Spatial parcels are k-means bins of the released centroids and carry no anatomical meaning.

Attribution
  Files under src/zb/ that are copies of Google Research ZAPBench code (constants, splits, metric, models; two import lines changed or shimmed) are Copyright The Google Research Authors, Apache License 2.0. See https://github.com/google-research/zapbench and https://github.com/google-research/google-research/tree/master/tide.

Use of AI tools
  Claude (Anthropic) was used to assist with writing and running the analysis code and generating figures and tables. The author reviewed the outputs and takes full responsibility for the content.

License 2.0. See https://github.com/google-research/zapbench and https://github.com/google-research/google-research/tree/master/tide.

Use of AI tools
  Claude models (Anthropic), used through the Claude Science app, were used to write and run the analysis code, produce figures and tables, search the literature, and draft the manuscript text. The author set the scope of the study, ran the GPU training jobs, reviewed the analyses, outputs and text, and takes full responsibility for the content of this work.

License
  No license has been chosen yet. Until one is added, all rights are reserved by the author, except for the Apache-2.0 code of Google Research noted under Attribution.
