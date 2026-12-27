#!/bin/bash
# Submit every approved GPU run (run from the project root, after the timing probe and data download).
# 1. TSMixer long context, 3 seeds (main new result)
sbatch --export=ALL,QUEUE=tsmixer_long --array=0-2 slurm/run_queue.sbatch
# 2. TSMixer short context base, seeds 1 and 2 (seed 0 already exists from the local CPU run)
sbatch --export=ALL,QUEUE=tsmixer_short --array=1-2 slurm/run_queue.sbatch
# 3. TSMixer short context with all covariates, 3 seeds
sbatch --export=ALL,QUEUE=interventions_tsmixer_short --array=0-2 slurm/run_queue.sbatch
# 4. TSMixer short context, one model per spatial parcel, 3 seeds
sbatch --export=ALL,QUEUE=region_tsmixer_short --array=0-2 slurm/run_queue.sbatch
# 5. Optional, cheap on GPU: Linear long context, 3 seeds (completes the official Linear C=256 row)
# sbatch --export=ALL,QUEUE=linear_long --array=0-2 slurm/run_queue.sbatch
# 6. Second batch: TSMixer long context with all covariates (3 seeds) and Linear long context (seed 0)
# sbatch --export=ALL,QUEUE=interventions_tsmixer_long --array=0-2 slurm/run_queue.sbatch
# sbatch --export=ALL,QUEUE=linear_long_s0 --array=0-0 slurm/run_queue.sbatch
