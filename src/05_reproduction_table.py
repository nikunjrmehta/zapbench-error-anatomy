# %% [markdown]
# Build reproduction_table.csv: official reported MAE vs reproduced MAE.
# Reported: gs://zapbench-release/dataframes/20250131/combined.json (paper's per-run per-condition per-step MAE).
# Reproduced: results/runs/<name>.npz written by 03_reproduce_naive.py / 04_train_eval.py.
# Flag: |reproduced - reported| / reported > 10 % at the grand-average level stops the pipeline (see README).

# %% imports
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import data, refcompare as rc

ROOT = data.ROOT
RUNS = os.path.join(ROOT, 'results', 'runs')
ref = rc.load_reference()

def repro_runs(method, ctx):
    pat = {'mean': f'mean_c{ctx}.npz', 'stimulus': f'stimulus_c{ctx}.npz',
           'linear': f'linear_c{ctx}_base_s*.npz', 'tsmixer': f'tsmixer_c{ctx}_base_s*.npz', 'tide': f'tide_c{ctx}_base_s*.npz'}[method]
    return [np.load(f)['mae'] for f in sorted(glob.glob(os.path.join(RUNS, pat)))]

# %% summary table
rows = []
for method in ('mean', 'stimulus', 'linear', 'tsmixer', 'tide'):
    for ctx in (4, 256):
        R = [rc.summarize(a) for a in rc.ref_runs(ref, method, ctx)]
        M = [rc.summarize(a) for a in repro_runs(method, ctx)]
        for key in R[0]:
            rv = np.array([r[key] for r in R]); mv = np.array([m[key] for m in M]) if M else np.array([])
            row = dict(method=method, context=ctx, metric=key,
                       reported_mean=rv.mean(), reported_sd=rv.std(ddof=1) if len(rv) > 1 else np.nan, n_reported=len(rv),
                       reproduced_mean=mv.mean() if len(mv) else np.nan,
                       reproduced_sd=mv.std(ddof=1) if len(mv) > 1 else np.nan, n_reproduced=len(mv))
            if len(mv):
                row['abs_diff'] = row['reproduced_mean'] - row['reported_mean']
                row['pct_diff'] = 100 * row['abs_diff'] / row['reported_mean']
                row['within_10pct'] = abs(row['pct_diff']) <= 10
            else:
                row['status'] = 'not run in this environment'
            rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(ROOT, 'reproduction_table.csv'), index=False, float_format='%.8f')
show = tab[tab.metric.isin(['grand_step1', 'grand_step32', 'grand_mean32', 'holdout_mean32'])]
print(show.to_string(index=False, float_format=lambda v: f'{v:.5f}'))

# %% per-condition detail
det = []
for method in ('mean', 'stimulus', 'linear', 'tsmixer', 'tide'):
    for ctx in (4, 256):
        Rr = np.stack(rc.ref_runs(ref, method, ctx)); Mr = repro_runs(method, ctx)
        for c, name in enumerate(rc.NAMES):
            row = dict(method=method, context=ctx, condition=name,
                       reported_mean32=Rr[:, c].mean(), reproduced_mean32=np.mean([m[c].mean() for m in Mr]) if Mr else np.nan)
            row['pct_diff'] = 100 * (row['reproduced_mean32'] / row['reported_mean32'] - 1) if Mr else np.nan
            det.append(row)
pd.DataFrame(det).to_csv(os.path.join(ROOT, 'reproduction_table_by_condition.csv'), index=False, float_format='%.8f')
