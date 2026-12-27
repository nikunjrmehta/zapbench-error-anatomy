# %% [markdown]
# Check the runs returned from the GPU machine (or Colab): are all expected files present, readable and plausible?
# Usage:  python src/11_check_gpu_results.py
# Writes results/gpu_runs_status.csv. It does not modify any result. Official reference values are printed only as a
# plausibility check (the real comparison is made by 05_reproduction_table.py).

# %% imports
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data

RUNS = os.path.join(data.ROOT, 'results', 'runs')
TR = list(constants.CONDITIONS_TRAIN)

# %% expected files
EXPECTED = (
    [f'tsmixer_c256_base_s{s}.npz' for s in range(3)]                 # main long-context result
    + [f'tsmixer_c4_base_s{s}.npz' for s in range(3)]                 # seed 0 already exists from the local CPU run
    + [f'tsmixer_c4_ALL_s{s}.npz' for s in range(3)]                  # TSMixer + all covariates
    + [f'tsmixer_c4_base_regions_s{s}.npz' for s in range(3)]         # one TSMixer per spatial parcel
    + [f'tsmixer_c256_ALL_s{s}.npz' for s in range(3)]                # long context combined with all covariates
    + [f'linear_c256_base_s{s}.npz' for s in range(3)]
    + [f'tide_c4_base_s{s}.npz' for s in range(3)]                     # third model family: official TiDE, C=4 (future stimulus covariates only)
    + [f'tide_c256_base_s{s}.npz' for s in range(3)])               # official TiDE, C=256 (seed 0 only if seeds 1-2 are not run)
OPTIONAL = []
rows = []
for name in EXPECTED + OPTIONAL:
    path = os.path.join(RUNS, name)
    r = dict(file=name, required=name in EXPECTED, present=os.path.exists(path))
    if r['present']:
        z = np.load(path)
        pn = z['per_neuron']
        r.update(shape=str(pn.shape), finite=bool(np.isfinite(pn).all()), steps=int(z['steps']), best_step=int(z['best_step']),
                 minutes=round(float(z['minutes']), 1), grand_avg_mae=round(float(z['mae'][TR].mean()), 5))
    rows.append(r)
df = pd.DataFrame(rows)
os.makedirs(os.path.join(data.ROOT, 'results'), exist_ok=True)
df.to_csv(os.path.join(data.ROOT, 'results', 'gpu_runs_status.csv'), index=False)
print(df.to_string(index=False))
print('\nmissing required:', df[(df.required) & (~df.present)].file.tolist())
print('Official reference, grand-average MAE: TSMixer C=256 0.02419, Linear C=256 0.02548, TSMixer C=4 0.02811.')
