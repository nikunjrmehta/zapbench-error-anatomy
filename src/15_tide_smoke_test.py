# %% [markdown]
# CPU smoke test of the TiDE training and evaluation path on a random subset of neurons (TiDE is a global univariate model, so a
# neuron subset is a valid test of the code path, not a result). Trains 300 steps (one validation at step 250), then evaluates the
# dark and flash conditions on the subset and compares with the saved Linear C=4 seed-0 errors for the same neurons.
# Writes only to results/smoke_tide (a development folder that can be deleted). Not used for any reported number.
# Usage:  python src/15_tide_smoke_test.py

# %% imports
import os, sys, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, evalutil
import zb.train as zt

ROOT = data.ROOT; OUT = os.path.join(ROOT, 'results', 'smoke_tide')
inp = zt.Inputs(); F = inp.X.shape[1]
cols = np.sort(np.random.default_rng(0).choice(F, 3000, replace=False))
spec = zt.RunSpec(name='smoke_tide_c4', kind='tide', ctx=4, seed=0, max_steps=300)
t0 = time.time(); info = zt.train(spec, inp, OUT, log=print, cols=cols)
print(f'trained {info["steps"]} steps in {time.time()-t0:.0f}s, parameters {info["n_params"]}')
predict, _ = zt.load_predictor(spec, inp, OUT)
conds = [8, 2]; ev = evalutil.evaluate(predict, inp, 4, cols=cols, use_cov=True, conds=conds, log=lambda *a: None)
lin = np.load(os.path.join(ROOT, 'results', 'runs', 'linear_c4_base_s0.npz'))['per_neuron']
for c in conds:
    print(f'condition {constants.CONDITION_NAMES[c]}: TiDE (300 steps, subset) MAE {ev["mae"][c].mean():.5f} | Linear C=4 seed 0, same neurons {lin[c][:, cols].mean():.5f}')
assert np.isfinite(ev['per_neuron'][conds]).all(); print('smoke test finished')
