#!/bin/bash
# Sample SLURM script: ZAPBench trace models on one GPU, one array task per seed.
# Usage (from the project root; see slurm/submit_all.sh for the full list):
#   sbatch --export=ALL,QUEUE=tsmixer_long --array=0-2 slurm/run_queue.sbatch
# QUEUE is any queue name defined in src/04_train_eval.py. The array index is the seed.
# Runs are resumable: if a job hits the time limit, submit the same command again and it continues from
# results/checkpoints/<run>/state.pkl (finished runs are skipped).
# Time: the project limit that requires approval is 6 GPU-hours per job; measure with src/10_gpu_timing_probe.py first.
#SBATCH --job-name=zapbench
#SBATCH --partition=gpu              # EDIT: your GPU partition
#SBATCH --gres=gpu:1                 # EDIT: a GPU with at least 24 GB memory (A100 40 GB recommended for C=256)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G                    # TSMixer long context holds batch x 256 x 71,721 activations
#SBATCH --time=12:00:00              # EDIT: your partition limit
#SBATCH --array=0-2
#SBATCH --output=logs/slurm_%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load python/3.11 cuda/12 2>/dev/null || true     # EDIT: your site's modules
source venv/bin/activate                                  # python -m venv venv && pip install -r requirements_gpu.txt

# one-time data setup on a login or transfer node (about 2.3 GB; the small derived files ship in the package):
#   python src/01_download_traces.py
# optional: ZB_DATA_DIR=/fast/local/scratch/zb_data keeps data/raw on node-local disk (copy stimuli_features.npy and derived/ there too)

# full float32 matmuls, closest to the CPU runs; set PRECISION=default only if you have measured a large speed gain
export JAX_DEFAULT_MATMUL_PRECISION=${PRECISION:-highest}
QUEUE=${QUEUE:-tsmixer_long}
python -u src/04_train_eval.py --queue "$QUEUE" --seeds "$SLURM_ARRAY_TASK_ID"
